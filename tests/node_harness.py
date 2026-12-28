"""Harness to exercise Node's Session integration without booting a real Node.

``Node.__init__`` is untestable in CI (NTP sync with interactive fallback,
root-server HTTPS calls, real Go P2P instances), so ``build_agent_node_shell``
builds a *shell*: ``Node.__new__(Node)`` plus the closed set of attributes that
the three integration entry points actually touch —

  * ``node._Node__handle_network_messages()`` (session pump + SessionManager tick)
  * ``node._Node__handle_network_connections()`` (pool diff → transport events)
  * ``node._dispatch_session_event(...)`` / ``node._session_decision_hook(...)``

The SessionManagers are REAL (so is the Session FSM); only the surfaces below
them (conn / hosted / profile / world) are fakes. A remote peer is represented
by a plain SessionManager on a FakeConn wired into the shell's inbox, exactly
like the e2e handshake tests.

``build_node_shell_on_real_conn`` is the variant for what the fakes cannot show:
the same shell over a REAL ``NodeConn`` and a real ``NodeProfile``, with only the
two transports faked (``WireP2P``), so the pools, the perimeter, the pre-admissions
and the profile summaries behave as in production.
"""

import json
import time
import contextlib
from collections import deque

import jwt

from conftest import FakeP2P, FakeConn

from unaiverse.networking.node.connpool import (NodeConn, SessionInbound, HandoffCorrelation,
                                                _WORLD_DIAL_MIN_BUDGET_S, _WORLD_DIAL_MAX_BUDGET_S)
from unaiverse.networking.node.profile import NodeProfile
from unaiverse.networking.p2p.messages import Msg
from unaiverse.networking.p2p.p2p import P2PError
from unaiverse.networking.session import SessionManager
from unaiverse.networking.session.sess_msg import WORLD_HANDOFF_COMPLETE


def full_profile_dict(node_id: str, **dynamic_overrides) -> dict:
    """A remote-profile dict shaped exactly like ``NodeProfile.get_all_profile()``
    output: no top-level ``node_id`` (the Session FSM must dig it out of
    ``static``), and the full static key set ``NodeProfile.from_dict`` requires."""
    static = {
        "node_id": node_id,
        "node_type": "agent",
        "node_name": f"{node_id}-name",
        "node_description": "",
        "created_utc": "2026-01-01T00:00:00+00:00",
        "name": "Test",
        "surname": "Peer",
        "title": "",
        "organization": "",
        "email": f"{node_id}@example.org",
        "max_nr_connections": 8,
    }
    dynamic = {
        "peer_id": f"{node_id}-peer",
        "peer_addresses": [],
        "private_peer_id": f"{node_id}-world-peer",
        "private_peer_addresses": [f"/ip4/10.0.0.9/tcp/4001/p2p/{node_id}-world-peer"],
    }
    dynamic.update(dynamic_overrides)
    return {"static": static, "dynamic": dynamic, "cv": []}


class _FakeBehav:
    """Stands in for the state machines."""


class _FakeRef:
    """Bare object with a rebindable .agent (stands in for im / proc)."""

    def __init__(self):
        self.agent = None


class FakeHosted:
    """Stands in for the hosted Agent: records add/remove calls plus the
    surface Node.leave_world() touches when tearing down a world membership."""

    HUMAN = "human"

    def __init__(self, add_agent_returns: bool = True):
        self.add_agent_returns = add_agent_returns
        self.added = []           # (peer_id, profile)
        self.removed = []         # peer_id
        self.all_agents = {}
        # leave()/world-teardown surface
        self.world_profile = None
        self.policy_filter = None
        self.policy_filter_lone_wolf = None
        self.im = _FakeRef()
        self.proc = _FakeRef()
        self.behav = _FakeBehav()
        self.behav_lone_wolf = _FakeBehav()
        self.is_world = False
        self.accepted_roles = []
        self.world_data_clears = 0
        self.world_class_drops = 0
        # in_world() reads the role bit (bit0) on the real agent; mirror it here so the
        # leave_world / _maybe_leave_world_on_session_end gate is exercisable.
        self._in_world = False

    async def add_agent(self, peer_id, profile):
        self.added.append((peer_id, profile))
        if self.add_agent_returns:
            self.all_agents[peer_id] = profile
        return self.add_agent_returns

    async def remove_agent(self, peer_id):
        self.removed.append(peer_id)
        self.all_agents.pop(peer_id, None)
        return True

    def side(self, public):
        return contextlib.nullcontext()

    def side_of(self, peer_id):
        return contextlib.nullcontext()

    def drop_world_class(self):
        self.world_class_drops += 1
        self.world_profile = None

    async def clear_world_related_data(self, world_peer_id=None):
        self.world_data_clears += 1

    def accept_new_role(self, role):
        self.accepted_roles.append(role)
        self._in_world = bool(role & 1)   # bit0 = "about world" (mirrors in_world())

    def in_world(self):
        return self._in_world

    def set_policy_filter(self, policy_filter, public=False):
        pass


class FakeNodeProfile:
    """Just enough of NodeProfile for the connection-summary updates and the
    grant flow (which binds signatures to ``dynamic.private_peer_id``)."""

    def __init__(self, node_id: str, world_peer_id: str | None = None):
        self._node_id = node_id
        self._world_peer_id = world_peer_id
        self._dynamic = {
            "private_peer_id": world_peer_id,
            "connections": {"public_agents": None, "world_agents": None,
                            "world_masters": None, "world_peer_id": None, "role": None},
            "world_summary": {},
        }
        self.connection_changes = 0

    def get_static_profile(self):
        return {"node_id": self._node_id, "inspector_node_id": None}

    def get_dynamic_profile(self):
        return self._dynamic

    def get_all_profile(self):
        return {"static": {"node_id": self._node_id},
                "dynamic": {"private_peer_id": self._world_peer_id}, "cv": []}

    def mark_change_in_connections(self):
        self.connection_changes += 1


class FakeWorld:
    """The slice of World the world-host decision hook touches."""

    class _Stats:
        def plot(self, *a, **kw):
            return {}

    ROLE_STR_TO_BITS = {"player": 1 << 2}

    def __init__(self):
        self.stats = self._Stats()
        self.packed_agent_files = "packed-files"
        self.role_to_behav = {}
        self.assign_role_returns = "player"
        self.assigned = []
        self.added = []
        self.add_agent_returns = True
        # Read (and cleared) by the world host's rendezvous publish.
        self.role_changed_by_world = False
        self.received_address_update = False

    def assign_role(self, profile, is_world_master):
        self.assigned.append((profile, is_world_master))
        return self.assign_role_returns

    async def add_agent(self, peer_id, profile):
        self.added.append((peer_id, profile))
        return self.add_agent_returns


class NodeFakeConn(FakeConn):
    """FakeConn extended with the surface Node's loop methods consume."""

    P2P_PUBLIC = NodeConn.P2P_PUBLIC
    P2P_WORLD = NodeConn.P2P_WORLD
    PUBLIC = NodeConn.PUBLIC
    WORLD = NodeConn.WORLD
    WORLD_NODE = NodeConn.WORLD_NODE
    WORLD_AGENTS = NodeConn.WORLD_AGENTS
    WORLD_MASTERS = NodeConn.WORLD_MASTERS
    IN_PUBLIC = NodeConn.IN_PUBLIC
    OUT_PUBLIC = NodeConn.OUT_PUBLIC

    # Send queues: off unless a test turns them on; send_events is what the next pop_send_events returns
    sends_are_queued = False

    def pop_send_events(self) -> list[dict]:
        events, self.send_events = self.send_events, []
        return events

    def request_keepalive_probe(self, peer_id: str) -> None:
        self.probe_requests.append(peer_id)

    def __init__(self, p2p_public: FakeP2P, p2p_world: FakeP2P):
        super().__init__(p2p_public=p2p_public, p2p_world=p2p_world)
        self.send_events: list[dict] = []
        self.probe_requests: list[str] = []
        # Inbound session messages per p2p instance, as (sender, protocol, SessMsg)
        # tuples — the same shape the bidirectional FakeConn wiring produces.
        self.inbox_by_p2p = {self.P2P_PUBLIC: deque(), self.P2P_WORLD: deque()}
        # Next update() diff, preset by the test: {pool_name: {peer_id, ...}}.
        self.next_added: dict = {}
        self.next_removed: dict = {}
        self.peer_id_to_pool = {}
        # Call recorders.
        self.removed_calls = []          # peers torn down via drop_peer (voluntary teardown)
        self.evicted_on_disconnect = []  # peers evicted from the pool by on_peer_disconnected
        self._world_node_peer_id = None  # the remote world host (set_world), read by get_world_node_peer_id
        self.set_world_calls = []
        self.world_agents_set = set()
        self.world_masters_set = set()
        self.world_roles = {}
        self.world_preadmissions = {}
        self.addresses_set = []
        # Relay slot on the world host: what reserve() answers, and whom it was asked to.
        self.reserve_returns = None
        self.reserve_calls = []
        # Registered by the harness after the SessionManagers are built, so the pump /
        # on_peer / grace / handoff facades delegate to them exactly like the real NodeConn.
        self._session_managers = []
        self._sm_public = None
        self._sm_world = None
        # World-handoff correlation: the SAME ledger class production uses (no more
        # hand-kept mirror to drift), wired to the harness's own effects.
        self._handoff = HandoffCorrelation(
            is_world_established=lambda wpid: (self._sm_world is not None
                                               and self._sm_world.is_established(wpid)),
            abort_world=self._abort_world_redemption,
            current_world=self.get_world_node_peer_id,
            clear_world=lambda: self.set_world(None),
        )

    @property
    def _pending_world_handoff(self):
        return self._handoff.pending_world_handoff

    @property
    def _world_to_public(self):
        return self._handoff.world_to_public

    async def _abort_world_redemption(self, world_peer_id):
        if self._sm_world is not None:
            await self._sm_world.drop(world_peer_id)

    def set_session_managers(self, *session_managers):
        self._session_managers = [sm for sm in session_managers if sm is not None]
        self._sm_public = session_managers[0] if len(session_managers) > 0 else None
        self._sm_world = session_managers[1] if len(session_managers) > 1 else None

    async def pump_sessions(self, inbound_by_p2p_name, now):
        events = []
        for sm in self._session_managers:
            for inb in inbound_by_p2p_name.get(sm.p2p_name, []):
                events.extend(await sm.deliver(inb.peer_id, inb.protocol_id, inb.sess_msg))
        for sm in self._session_managers:
            events.extend(await sm.tick(now))
        return events

    async def on_peer_disconnected(self, peer_id: str):
        events = []
        for sm in self._session_managers:
            events.extend(await sm.on_peer_disconnected(peer_id))
        # Involuntary pool-sync: the transport is gone, so the pool bookkeeping is
        # evicted here (mirrors NodeConn._evict_from_pools), not by a Node bare-remove.
        self.peer_id_to_pool.pop(peer_id, None)
        self.evicted_on_disconnect.append(peer_id)
        return events

    async def on_peer_reconnected(self, peer_id: str):
        events = []
        for sm in self._session_managers:
            events.extend(await sm.on_peer_reconnected(peer_id))
        return events

    def is_in_grace(self, peer_id: str) -> bool:
        return any(sm.is_in_grace(peer_id) for sm in self._session_managers)

    async def initiate_session(self, p2p_name, peer_id, addresses, is_world_join=False,
                               remote_node_id_hint=None, reject_relay=False):
        sm = next((s for s in self._session_managers if s.p2p_name == p2p_name), None)
        return await sm.initiate(
            peer_id=peer_id, addresses=addresses, is_world_join=is_world_join,
            remote_node_id_hint=remote_node_id_hint, reject_relay=reject_relay)

    async def drop_peer(self, peer_id, reason=None, settled=False):
        """Voluntary per-peer teardown (mirrors NodeConn.drop_peer): with a reason,
        GOAWAY the Session (delegated to the owning SM); then evict the pool
        bookkeeping. A settled reckoning never touches the SMs (mirrors NodeConn).
        Records the peer for assertions."""
        events = []
        if reason is not None and not settled:
            for sm in self._session_managers:
                if sm.get_session(peer_id) is not None:
                    events = await sm.close_session(peer_id, reason)
                    break
        self.removed_calls.append(peer_id)
        self.peer_id_to_pool.pop(peer_id, None)
        return events

    async def close_session(self, peer_id, reason):
        for sm in self._session_managers:
            if sm.get_session(peer_id) is not None:
                return await sm.close_session(peer_id, reason)
        return []

    async def close_all_sessions(self):
        for sm in self._session_managers:
            await sm.close_all()

    async def drain_teardown(self, budget_s: float = 3.0):
        # Mirror of NodeConn.drain_teardown; the in-proc inboxes are pumped by the
        # tests themselves, so the harness drain only sweeps the ticks once.
        for sm in reversed(self._session_managers):
            await sm.tick()

    def close_transports(self):
        # No real transports to close in the in-proc harness.
        return

    async def start_world_handoff(self, public_peer_id, world_peer_id, world_addrs,
                                  grant_blob, reject_relay):
        # Mirror of NodeConn.start_world_handoff, world-join dial policy included.
        self.set_world(world_peer_id)
        self._handoff.start(public_peer_id, world_peer_id)
        if world_peer_id in self._sm_public.attested_peers(public_peer_id):
            self._sm_world.lift_quarantine(world_peer_id)
        remaining_s = int(grant_blob.get("expiry_unix_ms", 0)) / 1000.0 - time.time()
        budget_s = max(_WORLD_DIAL_MIN_BUDGET_S, min(remaining_s, _WORLD_DIAL_MAX_BUDGET_S))
        return await self._sm_world.initiate(
            world_peer_id, world_addrs, grant=grant_blob, reject_relay=reject_relay,
            dial_attempts=1, dial_budget_s=budget_s)

    async def rollback_handoff(self, peer_id):
        # The mechanics live in the shared HandoffCorrelation (no mirror to drift).
        await self._handoff.rollback(peer_id)

    def is_pending_handoff(self, world_peer_id):
        return self._handoff.is_pending(world_peer_id)

    def handoff_carrier_of(self, world_peer_id):
        return self._handoff.carrier_of(world_peer_id)

    async def complete_world_handoff(self, world_peer_id):
        # Retirement effects stay harness-side (GOAWAY record + fake pool evict);
        # the correlation bookkeeping is the shared ledger's.
        public_peer_id = self._handoff.complete(world_peer_id)
        if public_peer_id is None:
            return
        await self._sm_public.close_session(public_peer_id, WORLD_HANDOFF_COMPLETE)
        self.peer_id_to_pool.pop(public_peer_id, None)

    async def get_messages(self, p2p_name: str, allowed_not_connected_peers=None, kind: str = "all"):
        if kind == "streams":
            return [], []  # No split pops in this fake: everything comes with the network pass
        inbox = self.inbox_by_p2p[p2p_name]
        session_inbound = []
        while inbox:
            peer_id, protocol_id, sess_msg = inbox.popleft()
            session_inbound.append(SessionInbound(peer_id, protocol_id, sess_msg))
        return [], session_inbound

    async def update(self):
        added, removed = self.next_added, self.next_removed
        self.next_added, self.next_removed = {}, {}
        return added, removed

    async def remove(self, peer_id: str) -> bool:
        self.removed_calls.append(peer_id)
        self.peer_id_to_pool.pop(peer_id, None)
        return True

    async def set_world_agents_and_world_masters_lists_from_rendezvous(self):
        return None

    def get_pool_of(self, peer_id: str):
        return self.peer_id_to_pool.get(peer_id)

    def get_all_connected_peer_infos(self, pool_name):
        return []

    def is_public(self, peer_id: str) -> bool:
        return False

    def set_world(self, world_peer_id):
        self._world_node_peer_id = world_peer_id
        self.set_world_calls.append(world_peer_id)

    def get_world_node_peer_id(self):
        return self._world_node_peer_id

    def get_role(self, peer_id):
        return self.world_roles.get(peer_id, 0)

    def add_to_world_agents_list(self, peer_id, addrs, role=-1, provisional_ttl_s=None):
        self.world_agents_set.add(peer_id)
        self.world_roles[peer_id] = role
        if provisional_ttl_s is not None:
            self.world_preadmissions[peer_id] = time.monotonic() + provisional_ttl_s
        else:
            self.world_preadmissions.pop(peer_id, None)

    def add_to_world_masters_list(self, peer_id, addrs, role=-1, provisional_ttl_s=None):
        self.world_masters_set.add(peer_id)
        self.world_roles[peer_id] = role
        if provisional_ttl_s is not None:
            self.world_preadmissions[peer_id] = time.monotonic() + provisional_ttl_s
        else:
            self.world_preadmissions.pop(peer_id, None)

    def remove_from_world_lists(self, peer_id):
        self.world_agents_set.discard(peer_id)
        self.world_masters_set.discard(peer_id)
        self.world_roles.pop(peer_id, None)
        self.world_preadmissions.pop(peer_id, None)

    def set_world_agents_list(self, peer_ids):
        self.world_agents_set = set(peer_ids) if peer_ids else set()

    def set_world_masters_list(self, peer_ids):
        self.world_masters_set = set(peer_ids) if peer_ids else set()

    async def remove_all_world_agents(self):
        self.removed_all_world_agents = getattr(self, "removed_all_world_agents", 0) + 1

    def reset_rendezvous_tag(self):
        pass

    def set_addresses_in_peer_info(self, peer_id, addresses):
        self.addresses_set.append((peer_id, addresses))

    async def reserve(self, peer_id, p2p_name):
        self.reserve_calls.append((peer_id, p2p_name))
        return self.reserve_returns


def build_agent_node_shell(node_peer_id: str, node_id: str = "shell-node",
                           hosted: FakeHosted | None = None,
                           world: FakeWorld | None = None):
    """Build a Node shell wired to real SessionManagers over a NodeFakeConn.

    Returns (node, conn). When `world` is given the shell behaves as a world
    host (node_type WORLD) for decision-hook tests; otherwise it is an AGENT.
    """
    from unaiverse.networking.node.node import Node
    from unaiverse.networking.node.inspector import Inspector

    node = Node.__new__(Node)
    conn = NodeFakeConn(p2p_public=FakeP2P(peer_id=node_peer_id, log_sub="shell-pub"),
                        p2p_world=FakeP2P(peer_id=node_peer_id + "-w", log_sub="shell-prv"))

    node.node_id = node_id
    node.node_type = Node.WORLD if world is not None else Node.AGENT
    node.hosted = hosted if hosted is not None else FakeHosted()
    node.agent = node.hosted if world is None else None
    node.world = world
    node.conn = conn
    node.profile = FakeNodeProfile(node_id, world_peer_id=node_peer_id + "-w")
    node.allowed_node_ids = None
    node.world_masters_node_ids = None
    node.only_certified_agents = False
    node.talk_to_relay_based_nodes = True
    node.inspector = Inspector(node)
    node.inspector_session_peers = set()
    node.reconnected = set()
    node.joining_world_info = None
    node.memory_finder = None
    node._interact_mode_opts = None
    # Rejoin state (Node.__init__ sets these; the shell bypasses __init__). Off by default so
    # a world-link terminal event does not arm a rejoin unless a test opts in.
    node.keep_rejoining = False
    node.rejoining_time = -1.
    node.rejoining_kwargs = {}
    node.keep_in_touch = False
    node.in_touch_kwargs = {}
    node.in_touch_peer_id = None
    node.in_touch_time = -1.
    node.relay_reservation_expiry = None
    node.relay_reservation_peer_id = None
    node._world_member_node_ids = {}
    node._dial_refusals = {}

    # Node holds no SM handle (S18): the managers live on the Coordinator. Build them
    # locally and register them on the fake conn, mirroring NodeConn.attach_session_policy.
    # The decision hook is the same node._decide_offer the real Node injects (it re-reads
    # node._decision_policy on each call), so a runtime set_decision_policy()
    # propagates to these Sessions too.
    node._decision_policy = node._session_decision_hook
    sm_public = SessionManager(
        p2p=conn.as_p2p(NodeConn.P2P_PUBLIC),
        p2p_name=NodeConn.P2P_PUBLIC,
        local_peer_id=node_peer_id,
        local_node_id=node_id,
        local_profile_factory=lambda peer_id: node.profile.get_all_profile(),
        decision_hook=node._decide_offer,
    )
    sm_world = SessionManager(
        p2p=conn.as_p2p(NodeConn.P2P_WORLD),
        p2p_name=NodeConn.P2P_WORLD,
        local_peer_id=node_peer_id + "-w",
        local_node_id=node_id,
        local_profile_factory=lambda peer_id: node.profile.get_all_profile(),
        decision_hook=node._decide_offer,
    )
    # Register the managers on the fake conn so its pump_sessions / on_peer_* / is_in_grace
    # facades delegate to them, mirroring NodeConn.attach_session_policy.
    conn.set_session_managers(sm_public, sm_world)
    return node, conn


class WireP2P:
    """One fake transport instance under a REAL ``NodeConn``, which hands it to a real
    SessionManager. It serves the planted transport links to ``update()`` and the
    inbound Session frames to ``get_messages()``, routes the outbound frames into the
    remote peers' inboxes, and records what is broadcast and who gets disconnected."""

    def __init__(self, peer_id: str, log_sub: str):
        self.peer_id = peer_id
        self.log_sub = log_sub
        self.addresses = [f"/ip4/10.0.0.1/tcp/4001/p2p/{peer_id}"]
        self.is_public = True
        self.relay_is_enabled = False
        self._fake = FakeP2P(peer_id=peer_id, log_sub=log_sub)
        self.links = {}          # peer_id -> connected-peer info, as the Go side reports it
        self.inbox = deque()     # (sender, protocol, SessMsg), the shape FakeConn forwards
        self.chat_inbox = []     # decoded chat Msg objects, handed over as the codec would
        self.routes = {}         # remote peer_id -> that remote's inbox
        self.broadcasts = []     # (channel, Msg) after a codec round-trip
        self.sent = []           # (channel, Msg) of the direct messages, after a codec round-trip
        self.failing_broadcasts = 0   # how many of the next broadcasts raise P2PError
        self.disconnected = []

    def link(self, peer_id: str, direction: str = "inbound") -> None:
        """Plant a transport connection with ``peer_id`` (what a real dial produces)."""
        self.links[peer_id] = {"id": peer_id, "direction": direction, "addrs": [],
                               "connected_at": 0}

    def unlink(self, peer_id: str) -> None:
        self.links.pop(peer_id, None)

    def get_connected_peers_info(self):
        # Fresh dicts on every call, like the FFI: the pool keeps the one it admitted.
        return [dict(c) for c in self.links.values()]

    def get_topic_peers(self):
        return []

    def get_rendezvous_peers_info(self):
        return None

    def get_messages(self):
        chat = list(self.chat_inbox)
        self.chat_inbox.clear()
        session_inbound = [SessionInbound(*item) for item in self.inbox]
        self.inbox.clear()
        return chat, session_inbound

    async def connect(self, addresses):
        return None, False

    async def disconnect(self, peer_id: str) -> bool:
        self.disconnected.append(peer_id)
        self.links.pop(peer_id, None)
        return True

    async def send_session(self, peer_id: str, protocol_id: str, sess_msg) -> bool:
        inbox = self.routes.get(peer_id)
        if inbox is None:
            return False
        inbox.append((self.peer_id, protocol_id, sess_msg))
        return True

    async def send(self, channel: str, msg) -> None:
        # None: written at once, as a transport without send queues answers
        self.sent.append((channel, Msg.from_bytes(msg.to_bytes())))
        return None

    async def broadcast(self, channel: str, msg) -> None:
        if self.failing_broadcasts > 0:
            self.failing_broadcasts -= 1
            raise P2PError("broadcast failed (planted by the test)")
        self.broadcasts.append((channel, Msg.from_bytes(msg.to_bytes())))

    async def sign_with_host_key(self, data: bytes):
        return await self._fake.sign_with_host_key(data)

    async def verify_peer_signature(self, peer_id: str, data: bytes, signature: bytes) -> bool:
        return await self._fake.verify_peer_signature(peer_id, data, signature)


class SteppedClock:
    """Stand-in for the global clock in tests that drive a Node cycle by cycle: the
    cycles advance one by one while the time stands still unless the test moves it,
    so nothing time-driven (the periodic rendezvous slot) fires behind its back."""

    def __init__(self):
        self.cycle = -1
        self._time = 1000.0

    def get_cycle(self) -> int:
        return self.cycle

    def get_cycle_time(self) -> float:
        return float(self.cycle)

    def get_time(self, passed: bool = False) -> float:
        return self._time

    def get_time_ms(self, monotonic: bool = False) -> int:
        return int(self._time * 1000)

    def next_cycle(self) -> bool:
        self.cycle += 1
        return True

    def advance(self, seconds: float) -> None:
        self._time += seconds


def make_root_keys() -> tuple[bytes, bytes]:
    """A key pair standing in for the root server's: (private PEM, public PEM)."""
    from cryptography.hazmat.primitives import serialization
    from cryptography.hazmat.primitives.asymmetric import rsa
    key = rsa.generate_private_key(public_exponent=65537, key_size=2048)
    private_pem = key.private_bytes(serialization.Encoding.PEM,
                                    serialization.PrivateFormat.PKCS8,
                                    serialization.NoEncryption())
    public_pem = key.public_key().public_bytes(serialization.Encoding.PEM,
                                               serialization.PublicFormat.SubjectPublicKeyInfo)
    return private_pem, public_pem


def mint_node_token(root_private_pem: bytes, profile: dict, peer_ids: list[str]) -> str:
    """The token the root would mint for the node of ``profile`` (shaped like
    ``full_profile_dict``): it attests the node-id, the hash of the profile's CV and
    the peer-ids the node speaks from, which is what the handshake checks."""
    _, (_, cv_hash) = NodeProfile.from_dict(profile).verify_cv_hash("")
    return jwt.encode({"node_id": profile["static"]["node_id"], "cv_hash": cv_hash,
                       "p2p_peers": json.dumps(peer_ids), "exp": int(time.time()) + 3600},
                      root_private_pem, algorithm="RS256")


def build_node_shell_on_real_conn(node_peer_id: str, world: FakeWorld | None = None,
                                  node_id: str = "shell-node", public_key=None,
                                  max_connections: int = 32, token_factory=None):
    """Node shell over a REAL ``NodeConn`` on two ``WireP2P`` transports, with a real
    ``NodeProfile``: a world host when ``world`` is given, an agent otherwise. Unlike
    ``build_agent_node_shell`` this keeps the real pools, perimeter, pre-admissions and
    profile summaries in the loop, which is what a test about what a node reports of
    its peers needs (``NodeFakeConn`` has no pools).

    A real ``NodeConn`` always verifies the tokens of the handshake: pass the root
    ``public_key`` and wire the remote peers with ``wire_remote_peer``.
    Returns (node, conn, p2p_public, p2p_world).
    """
    node, _ = build_agent_node_shell(node_peer_id, node_id=node_id, world=world)
    p2p_public = WireP2P(node_peer_id, "pub")
    p2p_world = WireP2P(node_peer_id + "-w", "prv")
    conn = NodeConn(max_connections=max_connections, is_world_node=world is not None,
                    public_key=public_key, token="shell-token", local_node_id=node_id)
    conn.attach_session_policy(p2p_u=p2p_public, p2p_w=p2p_world,
                               local_profile_factory=lambda peer_id: node.profile.get_all_profile(),
                               decision_hook=node._decide_offer,
                               token_factory=token_factory)
    node.conn = conn
    node.profile = NodeProfile.from_dict(full_profile_dict(
        node_id, peer_id=node_peer_id, private_peer_id=node_peer_id + "-w",
        private_peer_addresses=list(p2p_world.addresses)))
    # Rendezvous state (Node.__init__ sets these; the shell bypasses __init__).
    node.last_rendezvous_time = 0.
    node.rendezvous_pending = False
    node.rendezvous_repeat_at = None
    return node, conn, p2p_public, p2p_world


def wire_remote_peer(p2p: WireP2P, remote_peer_id: str, profile: dict, token: str,
                     p2p_name: str = NodeConn.P2P_PUBLIC):
    """A remote peer of a shell built on a real conn, on the instance served by ``p2p``:
    a bare SessionManager presenting ``profile`` and ``token``, whose frames reach the
    shell and which receives what the shell sends to ``remote_peer_id``. The transport
    link is planted apart (``p2p.link``), when the test wants the peer connected.
    Returns (sm, remote_inbox); pump the remote with apump(remote_inbox, sm)."""
    sm, remote_conn, remote_inbox = make_remote_peer(
        remote_peer_id, profile["static"]["node_id"], p2p.inbox, p2p_name=p2p_name,
        profile_factory=lambda peer_id: profile, token_factory=lambda: token)
    remote_conn.connect_returns = (p2p.peer_id, False)
    p2p.routes[remote_peer_id] = remote_inbox
    return sm, remote_inbox


def make_remote_peer(remote_peer_id: str, node_id: str, node_inbox: deque,
                     p2p_name: str = NodeConn.P2P_PUBLIC, profile_factory=None,
                     token_factory=None):
    """A remote peer talking to the shell: a bare SessionManager on a FakeConn
    whose sends land in `node_inbox` (one of conn.inbox_by_p2p). Returns
    (sm, conn, remote_inbox); pump the remote with apump(remote_inbox, sm)."""
    remote_conn = FakeConn(p2p_public=FakeP2P(peer_id=remote_peer_id, log_sub="remote"))
    remote_conn.send_inbox = node_inbox
    remote_inbox = deque()
    # The remote lives on a single network: its FakeConn doubles as the injected
    # P2P (its own peer-id is the on-wire sender). p2p_name is just the label.
    sm = SessionManager(
        p2p=remote_conn,
        p2p_name=p2p_name,
        local_peer_id=remote_peer_id,
        local_node_id=node_id,
        local_profile_factory=profile_factory or (lambda peer_id: full_profile_dict(node_id)),
        token_factory=token_factory,
    )
    return sm, remote_conn, remote_inbox
