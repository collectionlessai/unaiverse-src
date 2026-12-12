"""Teardown verbs of the Coordinator (NodeConn).

The Coordinator exposes a single VOLUNTARY per-peer teardown, ``drop_peer``, and
reacts to an INVOLUNTARY transport drop via ``on_peer_disconnected``. Both are the
consequence of a Session transition, never a bare "close a connection":

  * ``drop_peer(peer, reason)`` on a live established Session — GOAWAY-close only
    (the transport must outlive the farewell; the settlement cut severs it once
    the CLOSED lands) + pool evict.
  * ``drop_peer(peer, None)`` on a live Session — silent coercive teardown: abort,
    forget, disconnect inline + pool evict.
  * ``on_peer_disconnected(peer)`` — the link is already gone: sync the pool
    bookkeeping (``_evict_from_pools``) and signal the SessionManagers, WITHOUT a
    transport disconnect (there is nothing to disconnect).

``SM.drop`` (the per-state teardown dispatch) and ``_evict_from_pools`` are the
primitives drop_peer composes; the only external teardown surface is ``drop_peer``
(voluntary), ``on_peer_disconnected`` (involuntary) and the handoff facades
(``complete_world_handoff`` / ``rollback_handoff``). The NodeConn constructor
never calls P2P methods, so a bare fake transport is enough.
"""

import time
import asyncio

import pytest

from unaiverse.networking.node.connpool import NodeConn
from unaiverse.networking.session.sess_msg import WORLD_DISENGAGEMENT, SessionInbound
from unaiverse.networking.session.session import SessionState

pytestmark = pytest.mark.unit

ROLE_WORLD_AGENT = 1


class _FakeP2P:
    """Minimal transport: no connected peers, records disconnect calls."""

    def __init__(self, log_sub):
        self.log_sub = log_sub
        self.peer_id = log_sub + "-self"
        self.disconnected = []

    def get_connected_peers_info(self):
        return []

    async def disconnect(self, peer_id):
        self.disconnected.append(peer_id)
        return True


class _StubSession:
    """A live-enough Session that records close()/abort_silently(); planted directly
    into an SM's registry so drop's state dispatch has something to act on without
    driving a full handshake. Defaults to ESTABLISHED (the cooperative-close branch)."""

    def __init__(self, state=SessionState.ESTABLISHED):
        self.closed_with = None
        self.aborted_with = None
        self.state = state

    async def close(self, reason_code):
        self.closed_with = reason_code

    def abort_silently(self, reason):
        self.aborted_with = reason


def _run(coro):
    return asyncio.run(coro)


def _conn():
    pub, world = _FakeP2P("pub"), _FakeP2P("world")
    conn = NodeConn(max_connections=16, is_world_node=False, public_key=None, token=None,
                    local_node_id="n")
    conn.attach_session_policy(p2p_u=pub, p2p_w=world,
                              local_profile_factory=lambda peer_id: {}, decision_hook=None)
    return conn, pub, world


def _plant_pool_member(conn, peer_id, pool_name):
    """Put a connected peer into a pool by hand (bypasses update())."""
    pool, _, _ = conn.pool_name_to_pool_triple[pool_name]
    pool.add(peer_id)
    conn.peer_id_to_pool_name[peer_id] = pool_name
    conn.pool_name_to_peer_infos[pool_name][peer_id] = {"id": peer_id}
    conn.peer_id_to_token[peer_id] = "tok"


# drop_peer: voluntary teardown

def test_drop_peer_with_reason_goaways_and_defers_transport_cut():
    """drop_peer(peer, reason) GOAWAYs the Session (close with that exact reason on
    the owning instance) and evicts the pool, but does NOT disconnect the transport:
    P2P.disconnect is abortive (it resets the stream under the just-written GOAWAY),
    so the cut is deferred to the settlement of the CLOSED terminal (ACK or the
    CLOSING timeout). The transport outliving the Session by a beat is what makes
    the farewell actually reach the peer on a real network."""
    conn, pub, world = _conn()
    peer = "w1"
    _plant_pool_member(conn, peer, NodeConn.IN_WORLD_AGENTS)
    stub = _StubSession()
    conn._sm_world._sessions[peer] = stub   # a live Session on the world instance

    events = _run(conn.drop_peer(peer, WORLD_DISENGAGEMENT))

    # (a) GOAWAY: the Session was closed with the reason.
    assert stub.closed_with == WORLD_DISENGAGEMENT
    # (b) the transport is NOT cut in the same stack as the GOAWAY write...
    assert peer not in world.disconnected
    # (c) ...but the pool bookkeeping is evicted right away.
    assert peer not in conn.peer_id_to_pool_name
    assert peer not in conn.pool_name_to_peer_infos[NodeConn.IN_WORLD_AGENTS]
    assert peer not in conn.peer_id_to_token
    # close returns [] (the CLOSED event arrives later via tick/goaway-ack).
    assert events == []


def test_drop_peer_without_reason_aborts_live_session_and_drops():
    """drop_peer(peer, None) on a live Session is the silent coercive teardown: the
    Session is aborted (no GOAWAY, no terminal event), forgotten, and the transport
    disconnected inline — the observable semantics of the old reasonless drop,
    without leaving a zombie Session in the registry that could later RESUME a
    relation the node already dismantled."""
    conn, pub, world = _conn()
    peer = "w1"
    _plant_pool_member(conn, peer, NodeConn.IN_WORLD_AGENTS)
    stub = _StubSession()
    conn._sm_world._sessions[peer] = stub

    _run(conn.drop_peer(peer))   # reason defaults to None

    assert stub.closed_with is None          # no GOAWAY
    assert stub.aborted_with is not None     # silently aborted, no event
    assert conn._sm_world.get_session(peer) is None   # forgotten
    assert peer in world.disconnected        # transport dropped inline
    assert peer not in conn.peer_id_to_pool_name


def test_drop_peer_keeps_role_taxonomy():
    """drop_peer evicts the pool/connection indices but KEEPS peer_id_to_misc (the
    role), so a role survives a disconnect/re-add (I-2)."""
    conn, pub, world = _conn()
    peer = "w1"
    conn.add_to_world_agents_list(peer, ["/ip4/1.1.1.1/tcp/1"], role=ROLE_WORLD_AGENT)
    _plant_pool_member(conn, peer, NodeConn.IN_WORLD_AGENTS)

    _run(conn.drop_peer(peer))

    assert peer not in conn.peer_id_to_pool_name
    assert conn.get_role(peer) == ROLE_WORLD_AGENT


def test_remove_all_world_agents_goaways_ex_companions():
    """Leaving a world GOAWAY-closes every in-world agent (WORLD_DISENGAGEMENT) so its
    Session reaches CLOSED and never re-dials us back into the abandoned world — not a
    bare transport drop that leaves the Session ESTABLISHED to reconnect and re-enrol.
    The transport is NOT severed in the same stack (that would abort the GOAWAY on
    the wire): the settlement cut of the CLOSED terminal severs it a beat later."""
    conn, pub, world = _conn()
    peer = "wa1"
    _plant_pool_member(conn, peer, NodeConn.IN_WORLD_AGENTS)
    stub = _StubSession()
    conn._sm_world._sessions[peer] = stub

    _run(conn.remove_all_world_agents())

    assert stub.closed_with == WORLD_DISENGAGEMENT   # GOAWAY, not a bare drop
    assert peer not in world.disconnected            # cut deferred to settlement
    assert peer not in conn.peer_id_to_pool_name     # pool evicted


# initiate_session: spent-carrier detection (B8 × B12)

def test_initiate_session_flags_spent_carrier_but_protects_pending_handoff():
    """A world-join dial to a peer holding an ESTABLISHED world-join carrier is flagged
    replace_stale ONLY when there is no pending handoff. A spent carrier (handoff failed and
    rolled back) is replaced so the join restarts (B8); an in-flight handoff is protected
    (no replace), so B12's watchdog cannot tear down a live join."""
    conn, pub, world = _conn()
    peer = "host-pub"
    carrier = _StubSession()
    carrier.is_world_join = True
    carrier.state = SessionState.ESTABLISHED
    conn._sm_public._sessions[peer] = carrier

    # Capture the flag the Coordinator passes down, without driving a real dial.
    captured = {}

    async def _spy_initiate(**kwargs):
        captured.clear()
        captured.update(kwargs)
        return []
    conn._sm_public.initiate = _spy_initiate

    # No pending handoff → spent carrier → replace.
    _run(conn.initiate_session(NodeConn.P2P_PUBLIC, peer, ["/ip4/1.1.1.1/tcp/1"], is_world_join=True))
    assert captured["replace_stale"] is True

    # A pending handoff for the same peer → live join → protected (no replace).
    conn._pending_world_handoff[peer] = peer + "-w"
    _run(conn.initiate_session(NodeConn.P2P_PUBLIC, peer, ["/ip4/1.1.1.1/tcp/1"], is_world_join=True))
    assert captured["replace_stale"] is False


# on_peer_disconnected: involuntary pool-sync

def test_on_peer_disconnected_evicts_pool_without_transport_disconnect():
    """on_peer_disconnected reacts to a link that is ALREADY gone: it evicts the
    pool bookkeeping (so the projection reflects reality) but does NOT call
    disconnect_from (there is nothing to disconnect). This is the involuntary
    pool-sync that used to be a Node bare-remove in the grace branch."""
    conn, pub, world = _conn()
    peer = "w1"
    _plant_pool_member(conn, peer, NodeConn.IN_WORLD_AGENTS)

    # No Session for the peer: on_peer_disconnected still syncs the pool.
    events = _run(conn.on_peer_disconnected(peer))

    assert peer not in conn.peer_id_to_pool_name
    assert peer not in conn.pool_name_to_peer_infos[NodeConn.IN_WORLD_AGENTS]
    # The transport is NOT disconnected (the link is already gone).
    assert peer not in world.disconnected
    assert peer not in pub.disconnected
    # No Session → no events (the SM signalling is covered by the SM/integration tests).
    assert events == []


# World-handoff carrier retirement

def test_complete_world_handoff_retires_carrier_without_touching_transport():
    """complete_world_handoff GOAWAYs the correlated public carrier on its still-live
    transport and evicts its pool entry itself (the dispatch early-returns on
    WORLD_HANDOFF_COMPLETE, so no purge will do it), leaving the transport to the
    settlement cut. Disconnecting the carrier before/inside the retirement used to
    destroy the very GOAWAY the host was parked in AWAITING_HANDOFF waiting for."""
    conn, pub, world = _conn()
    pub_peer, world_peer = "host-pub", "host-world"
    _plant_pool_member(conn, pub_peer, NodeConn.OUT_PUBLIC)
    carrier = _StubSession(state=SessionState.AWAITING_HANDOFF)
    conn._sm_public._sessions[pub_peer] = carrier
    conn._pending_world_handoff[pub_peer] = world_peer
    conn._world_to_public[world_peer] = pub_peer

    ret = _run(conn.complete_world_handoff(world_peer))

    assert ret is None                                   # contract: nothing to dispatch
    from unaiverse.networking.session.sess_msg import WORLD_HANDOFF_COMPLETE
    assert carrier.closed_with == WORLD_HANDOFF_COMPLETE  # GOAWAY out...
    assert pub_peer not in pub.disconnected               # ...transport untouched
    assert pub_peer not in conn.peer_id_to_pool_name      # pool evicted here
    assert not conn.is_pending_handoff(world_peer)        # correlation dropped


def test_rollback_handoff_unpoints_world_routing():
    """rollback_handoff on a failed handoff also resets set_world when the rolled-back
    world peer is the current world host: start_world_handoff pointed routing at it
    optimistically, and a world never joined must not stay classified as ours."""
    conn, pub, world = _conn()
    pub_peer, world_peer = "host-pub", "host-world"
    conn.set_world(world_peer)
    conn._pending_world_handoff[pub_peer] = world_peer
    conn._world_to_public[world_peer] = pub_peer

    _run(conn.rollback_handoff(pub_peer))   # the public carrier FAILED

    assert conn.get_world_node_peer_id() is None
    assert not conn.is_pending_handoff(world_peer)


def test_rollback_handoff_aborts_inflight_world_session():
    """A public carrier dying mid-handoff takes the still-in-flight world redemption
    down with it: left running, the dial/handshake would complete into a headless
    join (correlation gone, set_world None) that ends in the node coercively cutting
    its own world host with no event — a permanent wedge."""
    conn, pub, world = _conn()
    pub_peer, world_peer = "host-pub", "host-world"
    conn.set_world(world_peer)
    conn._pending_world_handoff[pub_peer] = world_peer
    conn._world_to_public[world_peer] = pub_peer
    redemption = _StubSession(state=SessionState.HELLO_SENT)   # world dial in flight
    conn._sm_world._sessions[world_peer] = redemption

    _run(conn.rollback_handoff(pub_peer))

    assert redemption.aborted_with is not None            # redemption aborted...
    assert conn._sm_world.get_session(world_peer) is None  # ...and forgotten
    assert world_peer in world.disconnected               # transport of the dial severed
    assert not conn.is_pending_handoff(world_peer)
    assert conn.get_world_node_peer_id() is None


def test_world_handoff_dial_rides_single_grant_bounded_attempt():
    """start_world_handoff opens the redeemer with the world-join dial policy: ONE
    attempt (multi-attempt retries belong to the rejoin watchdog, with a fresh
    grant) and a CONNECTING budget clamped to the grant window — ceiling for a far
    expiry, floor for a nearly-spent grant, the remaining window in between."""
    async def _case(expiry_offset_s):
        conn, pub, world = _conn()
        blob = {"expiry_unix_ms": int((time.time() + expiry_offset_s) * 1000)}
        await conn.start_world_handoff("host-pub", "host-world",
                                       ["/ip4/1.2.3.4/tcp/1"], blob, reject_relay=False)
        sess = conn._sm_world.get_session("host-world")
        assert sess is not None
        if sess._dial_task is not None:      # don't leak the dial task at loop close
            sess._dial_task.cancel()
        return sess

    sess = _run(_case(60.0))                 # far expiry → ceiling
    assert sess._max_dial_attempts == 1
    assert sess._dial_budget_s == 35.0
    assert sess._timeout_s == 35.0           # CONNECTING armed with the budget

    sess = _run(_case(1.0))                  # nearly spent → floor still dials
    assert sess._dial_budget_s == 15.0

    sess = _run(_case(25.0))                 # inside the window → ~remaining
    assert 20.0 <= sess._dial_budget_s <= 25.5


# Pre-admission TTL (world host)

def test_preadmission_ttl_sweeps_unredeemed_grant():
    """A grant-time pre-admission whose deadline expires without a world-side
    registration is swept out of the whole roster bookkeeping: without the TTL a
    joiner that dies after the grant ghosts the world lists forever (the public
    carrier's FAILED carries the public peer-id, not this private one)."""
    conn, pub, world = _conn()
    conn.add_to_world_agents_list("ghost", ["/ip4/1.1.1.1/tcp/1"], role=1,
                                  provisional_ttl_s=90.0)
    assert "ghost" in conn._sm_world.world_agents_set
    assert conn.sweep_world_preadmissions() == []          # not due yet
    conn.world_preadmissions["ghost"] -= 1000.0            # expire it
    assert conn.sweep_world_preadmissions() == ["ghost"]
    assert "ghost" not in conn._sm_world.world_agents_set
    assert "ghost" not in conn.peer_id_to_addrs
    assert "ghost" not in conn.peer_id_to_misc
    assert "ghost" not in conn.world_preadmissions


def test_preadmission_confirmed_by_registration_survives_sweep():
    """The world-side registration re-adds the member WITHOUT a TTL: that drops the
    provisional deadline, and no later sweep may touch a registered member."""
    conn, pub, world = _conn()
    conn.add_to_world_masters_list("m", ["/ip4/1.1.1.1/tcp/1"], role=3,
                                   provisional_ttl_s=90.0)
    assert "m" in conn.world_preadmissions
    conn.add_to_world_masters_list("m", ["/ip4/1.1.1.1/tcp/1"], role=3)   # registration
    assert "m" not in conn.world_preadmissions
    assert conn.sweep_world_preadmissions() == []
    assert "m" in conn._sm_world.world_masters_set


def test_remove_from_world_lists_clears_preadmission_deadline():
    """The normal unlist path also drops the provisional deadline, so a member
    removed and later re-admitted does not inherit a stale expiry."""
    conn, pub, world = _conn()
    conn.add_to_world_agents_list("g", ["/ip4/1.1.1.1/tcp/1"], role=1,
                                  provisional_ttl_s=90.0)
    conn.remove_from_world_lists("g")
    assert "g" not in conn.world_preadmissions


def test_rollback_handoff_noop_when_world_session_established():
    """If the correlated world Session already ESTABLISHED, the carrier's death no
    longer matters: the join is completing and complete_world_handoff owns the
    cleanup. Rolling back here would strand the completing join half-rolled-back
    (in-world with no world host = the perimeter cuts our own host, wedge)."""
    conn, pub, world = _conn()
    pub_peer, world_peer = "host-pub", "host-world"
    conn.set_world(world_peer)
    conn._pending_world_handoff[pub_peer] = world_peer
    conn._world_to_public[world_peer] = pub_peer
    redemption = _StubSession(state=SessionState.ESTABLISHED)
    conn._sm_world._sessions[world_peer] = redemption

    _run(conn.rollback_handoff(pub_peer))

    assert redemption.aborted_with is None                 # untouched
    assert conn.is_pending_handoff(world_peer)             # correlation kept
    assert conn.get_world_node_peer_id() == world_peer     # routing kept


# Shutdown drain

def _fp2p_with_inbox(fp2p):
    """Give a _FakeP2P the session surface the drain pumps: send_session records,
    get_messages pops a preloadable inbox of SessionInbound-shaped items."""
    fp2p.sent = []
    fp2p.inbox = []

    async def send_session(peer_id, protocol_id, sess_msg):
        fp2p.sent.append((peer_id, protocol_id, sess_msg))
        return True

    def get_messages():
        batch, fp2p.inbox = fp2p.inbox, []
        return [], batch

    fp2p.send_session = send_session
    fp2p.get_messages = get_messages
    return fp2p


def _real_established(conn, sm_attr, fp2p, peer_id):
    from unaiverse.networking.session import Session, SessionRole
    sm = getattr(conn, sm_attr)
    sess = Session(peer_id=peer_id, role=SessionRole.INITIATOR, p2p=fp2p,
                   p2p_name=sm.p2p_name, local_peer_id=sm.local_peer_id,
                   local_node_id="n", local_profile_factory=lambda peer_id: {})
    sess._set_state(SessionState.ESTABLISHED, None)
    sm._set_active(peer_id, sess)
    return sess


def test_drain_teardown_settles_ack_then_cut(monkeypatch):
    """The drain pumps until the farewell settles end-to-end: GOAWAY out (close_all),
    the ACK delivered by the pump completes CLOSING -> CLOSED, the settlement cut
    executes after its linger, and only then the drain returns — well within budget."""
    import unaiverse.networking.session.session_manager as sm_module
    from unaiverse.networking.session import SessMsg, SESSION_CONTROL_PROTOCOL
    monkeypatch.setattr(sm_module, "_CUT_LINGER_S", 0.05)   # keep the test fast

    conn, pub, world = _conn()
    _fp2p_with_inbox(world)
    peer = "w1"
    sess = _real_established(conn, "_sm_world", world, peer)

    _run(conn.close_all_sessions())
    assert sess.state == SessionState.CLOSING
    # The peer's GOAWAY_ACK arrives while draining.
    world.inbox.append(SessionInbound(peer_id=peer, protocol_id=SESSION_CONTROL_PROTOCOL,
                                      sess_msg=SessMsg(SessMsg.KIND_GOAWAY_ACK, {"received": True})))

    import time as _t
    t0 = _t.monotonic()
    _run(conn.drain_teardown(budget_s=3.0))
    elapsed = _t.monotonic() - t0

    assert conn._sm_world.get_session(peer) is None       # CLOSED + settled
    assert peer in world.disconnected                     # settlement cut executed
    assert not conn._sm_world.has_pending_teardown()
    assert elapsed < 1.0                                  # settled, did not eat the budget


def test_drain_exits_with_inflight_handshake_aborted():
    """A handshake still in flight at shutdown is aborted by close_all (no farewell
    owed), so the drain has nothing to wait on and returns immediately instead of
    burning its whole budget on an FSM nobody will ever answer."""
    conn, pub, world = _conn()
    _fp2p_with_inbox(world)
    peer = "w1"
    sess = _real_established(conn, "_sm_world", world, peer)
    sess._set_state(SessionState.HELLO_SENT, 5.0)         # in-flight, not closable

    _run(conn.close_all_sessions())
    assert conn._sm_world.get_session(peer) is None       # aborted + forgotten

    import time as _t
    t0 = _t.monotonic()
    _run(conn.drain_teardown(budget_s=3.0))
    assert _t.monotonic() - t0 < 0.5


def test_drain_gives_up_at_budget_when_ack_never_comes():
    """No ACK and no timeout within the budget: the drain is bounded — it returns at
    the deadline with the Session still CLOSING (the GOAWAY had its chance on the
    wire; the transport teardown that follows is the best we can do)."""
    conn, pub, world = _conn()
    _fp2p_with_inbox(world)
    peer = "w1"
    sess = _real_established(conn, "_sm_world", world, peer)

    _run(conn.close_all_sessions())
    import time as _t
    t0 = _t.monotonic()
    _run(conn.drain_teardown(budget_s=0.3))
    elapsed = _t.monotonic() - t0
    assert 0.25 <= elapsed < 1.5
    assert sess.state == SessionState.CLOSING


def test_settled_drop_peer_never_touches_the_session():
    """The reckoning purge of an already-settled end (terminal dispatch, polled
    transport drop) evicts pools only: a SUCCESSOR Session born in the same pump
    batch — live where the settled one is gone — must survive it untouched. This is
    what keeps the old relation's consuntivo from coercively killing the fresh
    relation that replaced it (and from destroying its just-queued HELLO_RESP)."""
    conn, pub, world = _conn()
    peer = "w1"
    _plant_pool_member(conn, peer, NodeConn.IN_WORLD_AGENTS)
    successor = _StubSession(state=SessionState.HELLO_ACK_SENT)   # fresh, mid-handshake
    conn._sm_world._sessions[peer] = successor

    _run(conn.drop_peer(peer, settled=True))

    assert successor.aborted_with is None            # untouched...
    assert successor.closed_with is None
    assert conn._sm_world.get_session(peer) is successor   # ...and still registered
    assert peer not in world.disconnected            # transport untouched
    assert peer not in conn.peer_id_to_pool_name     # pools evicted (the reckoning's job)


# The send queue of a peer whose relation ended

class _QueuingP2P(_FakeP2P):
    """A transport with a send queue per peer, as unailib keeps one: what is queued stays until it is dropped."""

    def __init__(self, log_sub):
        super().__init__(log_sub)
        self.queued = {}

    async def connect(self, addresses):
        return None, False

    async def send_session(self, peer_id, protocol_id, sess_msg):
        return False

    def drop_send_queue(self, peer_id):
        return len(self.queued.pop(peer_id, []))


def _queuing_conn():
    pub, world = _QueuingP2P("pub"), _QueuingP2P("world")
    conn = NodeConn(max_connections=16, is_world_node=False, public_key=None, token=None,
                    local_node_id="n")
    conn.attach_session_policy(p2p_u=pub, p2p_w=world,
                               local_profile_factory=lambda peer_id: {}, decision_hook=None)
    return conn, world


def test_the_queue_of_a_world_host_left_after_its_lost_goes_with_the_settlement_cut():
    """T6.4-holly of 2026-11-22: a stats update queued for the world host while the world Session was reconnecting,
    the Session LOST, the world left. The purge of the leave fell inside the settlement window and kept the queue,
    no settled purge followed the LOST, and the cut only disconnected: the writer dialled the host again and delivered
    the frame 23 s after the leave. The cut takes the queue with the transport."""
    async def _scenario():
        conn, world = _queuing_conn()
        host = "12D3KooWhost0world"
        sess = _real_established(conn, "_sm_world", world, host)
        sess.addresses = ["/ip4/10.0.0.1/tcp/4002/p2p/" + host]
        world.queued[host] = ["stats update"]

        await conn.on_peer_disconnected(host)            # the world Session reconnects
        sess._state_entered_at -= 3600.                  # and its window runs out
        events = await conn.pump_sessions({}, now=time.monotonic())
        assert [e.type.value for e in events] == ["lost"]
        await conn.drop_peer(host, reason=WORLD_DISENGAGEMENT)   # the purge of leave_world
        assert world.queued == {host: ["stats update"]}          # inside the settlement window

        await conn.pump_sessions({}, now=time.monotonic() + 5.)  # the settlement cut
        assert host in world.disconnected
        assert world.queued == {}

    _run(_scenario())


def test_a_goaway_in_flight_on_a_live_link_keeps_the_queue():
    """What was sent just before the GOAWAY still leaves on the live link: neither the purge nor the cycles of the
    CLOSING drop it, and no settlement cut is pending while the Session is CLOSING."""
    async def _scenario():
        conn, world = _queuing_conn()
        peer = "12D3KooWmember0world"
        _real_established(conn, "_sm_world", world, peer)
        world.queued[peer] = ["chat message"]

        async def _sent(peer_id, protocol_id, sess_msg):
            return True                                  # the link is live, the GOAWAY leaves
        world.send_session = _sent

        await conn.drop_peer(peer, reason=WORLD_DISENGAGEMENT)
        await conn.pump_sessions({}, now=time.monotonic() + 5.)
        assert conn._sm_world.get_session(peer).state == SessionState.CLOSING
        assert world.queued == {peer: ["chat message"]}
        assert world.disconnected == []

    _run(_scenario())


def test_a_peer_dialled_again_before_the_cut_keeps_its_queue():
    """A new Session for the peer cancels the pending cut: the relation is back, and its queue stays for it."""
    async def _scenario():
        conn, world = _queuing_conn()
        host = "12D3KooWhost0world"
        sess = _real_established(conn, "_sm_world", world, host)
        sess.addresses = ["/ip4/10.0.0.1/tcp/4002/p2p/" + host]
        world.queued[host] = ["stats update"]

        await conn.on_peer_disconnected(host)
        sess._state_entered_at -= 3600.
        await conn.pump_sessions({}, now=time.monotonic())                       # LOST, a cut pending
        conn._sm_world._quarantine.pop(host, None)
        await conn.initiate_session(NodeConn.P2P_WORLD, host, ["/ip4/10.0.0.1/tcp/4002/p2p/" + host])
        await conn.pump_sessions({}, now=time.monotonic() + 5.)
        assert world.queued == {host: ["stats update"]}

    _run(_scenario())


# A grant and the quarantine of the world peer it names

HOST_PUBLIC, HOST_WORLD, OTHER_WORLD = "12D3KooWhost0public", "12D3KooWhost0world", "12D3KooWother0world"


@pytest.mark.parametrize("attested", [True, False])
def test_a_grant_lifts_the_quarantine_of_the_world_peer_its_host_attests(attested, monkeypatch):
    """T6.4-holly of 2026-11-22: cuts of the member's perimeter had banned the host's world peer, and the redemption
    of the grant was refused at once. The grant comes over a Session whose verified token attests the host's peers: the
    world peer it names, when attested, is let through its ban at once. One that is not attested keeps its ban, and the
    ban of any other peer is untouched."""
    from unaiverse.networking.node import connpool as connpool_mod
    lines = []
    monkeypatch.setattr(connpool_mod.log, "misc", lambda msg, *a, **k: lines.append(msg))

    async def _scenario():
        pub, world = _QueuingP2P("pub"), _QueuingP2P("world")
        conn = NodeConn(max_connections=16, is_world_node=False, public_key=None, token=None, local_node_id="n")
        conn.attach_session_policy(p2p_u=pub, p2p_w=world, local_profile_factory=lambda peer_id: {}, decision_hook=None)
        carrier = _real_established(conn, "_sm_public", pub, HOST_PUBLIC)
        carrier.remote_p2p_peers = (HOST_PUBLIC, HOST_WORLD) if attested else (HOST_PUBLIC,)
        await conn._sm_world._coercive_cut(HOST_WORLD)
        await conn._sm_world._coercive_cut(OTHER_WORLD)

        grant = {"grant_id": "aa", "rendezvous_tag": 1, "expiry_unix_ms": int(time.time() * 1000) + 30000}
        events = await conn.start_world_handoff(HOST_PUBLIC, HOST_WORLD, ["/ip4/10.0.0.1/tcp/4002/p2p/" + HOST_WORLD],
                                                grant, False)
        return conn, events
    conn, events = _run(_scenario())
    if attested:
        assert events == []
        assert conn._sm_world.get_session(HOST_WORLD).state == SessionState.CONNECTING
        assert HOST_WORLD not in conn._sm_world._quarantine
    else:
        assert [e.data["reason"].split(":")[0] for e in events] == ["quarantined"]
        assert HOST_WORLD in conn._sm_world._quarantine
        assert any("does not attest" in line for line in lines), lines
    assert OTHER_WORLD in conn._sm_world._quarantine
