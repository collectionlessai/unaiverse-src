"""The inspector attached to a node, and how the node notices that it left.

The owner's inspector connects on the public instance and announces itself with an
INSPECT_ON chat message. From then on the node feeds it at every cycle and obeys its
commands, a pause included. The node must notice when the inspector goes away
whatever the way: a peer whose Session ends cleanly is evicted on the Session event,
while its transport is still up, so the pool diff of ``update()`` never reports it.

The inspector may also open a control session, with tmp_inspector in its offer: the node
then does not take it as an agent and reads only its INSPECT_* messages.

Like the other suites built on ``build_node_shell_on_real_conn``, the scenarios run
the REAL ``Node`` methods over a REAL ``NodeConn``, with fake transports only.
"""

import asyncio

import pytest

from unaiverse.clock import clock
from unaiverse.networking.node.profile import NodeProfile
from unaiverse.networking.p2p.messages import Msg
from unaiverse.networking.session import SessionEventType, ProfileDecisionResult
from unaiverse.networking.session.sess_msg import GRACEFUL_SHUTDOWN

from conftest import apump
from node_harness import (
    build_node_shell_on_real_conn, wire_remote_peer, mint_node_token, full_profile_dict,
)

pytestmark = pytest.mark.e2e

NODE_PEER = "12D3KooWaaa1nodeshelllllllllllllllllllllllllllllllll"
INSPECTOR_PEER = "12D3KooWiii5inspectorrrrrrrrrrrrrrrrrrrrrrrrrrrrrrrr"
INSPECTOR_NODE_ID = "owner-human-node"


@pytest.fixture(autouse=True)
def _offline_node_profile(monkeypatch):
    """NodeProfile fills missing dynamic specs on construction, which includes a
    public-IP lookup over HTTP: keep the suite offline."""
    monkeypatch.setattr(NodeProfile, "_get_public_ip_address",
                        staticmethod(lambda: "203.0.113.1"))


async def _cycle(node) -> None:
    """One cycle in the order of the main loop."""
    clock.next_cycle()
    await node._Node__handle_network_connections()
    await node._Node__handle_network_messages()


class _Inspector:
    """The owner's inspector: a remote peer that completes the public handshake and
    then talks to the node with chat messages carrying the inspector-mode bit."""

    def __init__(self, p2p_public, root_private_key, control: bool = False):
        self.p2p = p2p_public
        profile = full_profile_dict(INSPECTOR_NODE_ID, peer_id=INSPECTOR_PEER,
                                    private_peer_id=INSPECTOR_PEER)

        # A control session is asked in the offer, as the human node of the browser does
        if control:
            profile["dynamic"]["tmp_inspector"] = True
        self.token = mint_node_token(root_private_key, profile, [INSPECTOR_PEER])
        self.sm, self.inbox = wire_remote_peer(p2p_public, INSPECTOR_PEER, profile, self.token)

    def say(self, content_type: str, content=None) -> None:
        """Queue a chat message for the node (it reads it at its next poll)."""
        self.p2p.chat_inbox.append(Msg(sender=INSPECTOR_PEER, content_type=content_type,
                                       content=content, channel=f"{INSPECTOR_PEER}::dm:me-{content_type}",
                                       piggyback=self.token + "1"))

    async def attach(self, node) -> None:
        self.p2p.link(INSPECTOR_PEER)
        await self.sm.initiate(self.p2p.peer_id, ["/ip4/10.0.0.1/tcp/4001"])
        await asyncio.sleep(0)                 # let the dial task run...
        await self.sm.tick()                   # ...and reap it: HELLO on the wire
        await _cycle(node)                     # HELLO -> HELLO_ACK
        await apump(self.inbox, self.sm)       # HELLO_ACK -> PROFILE_OFFER
        await _cycle(node)                     # OFFER -> ESTABLISHED
        events = await apump(self.inbox, self.sm)
        assert any(e.type == SessionEventType.ESTABLISHED for e in events)
        self.say(Msg.INSPECT_ON)
        await _cycle(node)
        assert node.inspector.activated and node.inspector.peer_id == INSPECTOR_PEER

    async def leave(self) -> None:
        """Leave cleanly: a GOAWAY, with the transport still up for the farewell."""
        await self.sm.close_session(self.p2p.peer_id, GRACEFUL_SHUTDOWN)


def _inspected_node(root_keys, control: bool = False):
    """An agent node that names INSPECTOR_NODE_ID as its inspector, and that inspector."""
    private_pem, public_pem = root_keys
    node, conn, p2p_public, _ = build_node_shell_on_real_conn(NODE_PEER, public_key=public_pem)
    node.profile.get_static_profile()["inspector_node_id"] = INSPECTOR_NODE_ID
    return node, conn, _Inspector(p2p_public, private_pem, control)


def test_inspector_that_leaves_with_a_goaway_is_deactivated(stepped_clock, root_keys):
    """The inspector closes its Session cleanly. The node evicts it on the CLOSED, with
    the transport still up, and must stop treating it as attached."""
    async def _scenario():
        node, conn, inspector = _inspected_node(root_keys)
        await inspector.attach(node)

        await inspector.leave()
        await _cycle(node)                            # GOAWAY -> CLOSED, purged
        assert conn.get_pool_of(INSPECTOR_PEER) is None
        assert INSPECTOR_PEER in inspector.p2p.links  # the transport did not drop
        await _cycle(node)

        assert not node.inspector.activated
        assert node.inspector.peer_id is None

    asyncio.run(_scenario())


def test_inspector_whose_transport_drops_is_deactivated(stepped_clock, root_keys):
    """The abrupt way out, which the pool diff does report, keeps working."""
    async def _scenario():
        node, conn, inspector = _inspected_node(root_keys)
        await inspector.attach(node)

        inspector.p2p.unlink(INSPECTOR_PEER)
        await _cycle(node)

        assert not node.inspector.activated
        assert node.inspector.peer_id is None

    asyncio.run(_scenario())


def test_control_session_is_active_again_after_a_drop_that_only_the_node_saw(stepped_clock, root_keys):
    """The node resumes the Session on its own probe. The inspector never left ESTABLISHED and says nothing new."""
    async def _scenario():
        node, conn, inspector = _inspected_node(root_keys, control=True)
        await inspector.attach(node)

        inspector.p2p.unlink(INSPECTOR_PEER)
        await _cycle(node)
        assert not node.inspector.activated

        inspector.p2p.link(INSPECTOR_PEER)
        for _ in range(5):
            await _cycle(node)
            await asyncio.sleep(0)                 # the probe of the node leaves in a task of its own
            await apump(inspector.inbox, inspector.sm)

        assert node.inspector.activated
        assert node.inspector.peer_id == INSPECTOR_PEER

    asyncio.run(_scenario())


def test_paused_node_resumes_when_the_inspector_leaves(stepped_clock, root_keys):
    """A node paused by its inspector serves only the network. If the inspector leaves
    without saying "play", the node must notice from there and resume by itself."""
    async def _scenario():
        node, conn, inspector = _inspected_node(root_keys)
        await inspector.attach(node)
        inspector.say(Msg.INSPECT_CMD, {"cmd": "pause", "arg": None})
        await _cycle(node)
        assert node.inspector.told_to_pause

        await inspector.leave()
        await asyncio.wait_for(node._wait_while_paused_by_inspector(), timeout=5.)

        assert not node.inspector.told_to_pause
        assert not node.inspector.activated

    asyncio.run(_scenario())


def test_paused_node_waits_for_the_play_of_an_attached_inspector(stepped_clock, root_keys):
    """While the inspector is attached the pause holds, and its "play" ends it: the
    presence check must not drop an inspector that is still there."""
    async def _scenario():
        node, conn, inspector = _inspected_node(root_keys)
        await inspector.attach(node)
        inspector.say(Msg.INSPECT_CMD, {"cmd": "pause", "arg": None})
        await _cycle(node)

        paused = asyncio.ensure_future(node._wait_while_paused_by_inspector())
        await asyncio.sleep(0.35)                     # a few rounds of the pause loop
        assert not paused.done()

        inspector.say(Msg.INSPECT_CMD, {"cmd": "play", "arg": None})
        await asyncio.wait_for(paused, timeout=5.)
        assert node.inspector.activated and node.inspector.peer_id == INSPECTOR_PEER

    asyncio.run(_scenario())


def test_control_session_runs_on_status_pause_play_and_leave(stepped_clock, root_keys):
    """The whole control session: the inspector is not enrolled, gets the status, pauses
    and resumes the agent, and leaves; the agent is then running and free again."""
    async def _scenario():
        node, conn, inspector = _inspected_node(root_keys, control=True)
        await inspector.attach(node)
        assert INSPECTOR_PEER not in node.hosted.all_agents
        assert node.hosted.added == []

        # The status (the shell has no HSM and no streams): the profiles go first in a status of their own
        node.hosted.behav = None
        node.hosted.behav_lone_wolf = None
        node.hosted.proc = None
        node.hosted.known_streams = {}
        await node.inspector.send_status()
        sent = [msg for _, msg in inspector.p2p.sent if msg.content_type == Msg.CONSOLE_AND_BEHAV_STATUS]
        assert len(sent) == 2
        assert INSPECTOR_PEER not in (sent[0].content["all_agents_profiles"] or {})

        # The connections come from the real NodeConn, with no ping answered yet
        connections = sent[1].content["resources"]["connections"]
        assert {"peer": INSPECTOR_PEER, "pool": conn.get_pool_of(INSPECTOR_PEER), "rtt_ms": None,
                "relayed": False} in connections

        inspector.say(Msg.INSPECT_CMD, {"cmd": "pause", "arg": None})
        await _cycle(node)
        assert node.inspector.told_to_pause
        inspector.say(Msg.INSPECT_CMD, {"cmd": "play", "arg": None})
        await _cycle(node)
        assert not node.inspector.told_to_pause

        await inspector.leave()
        await _cycle(node)
        await _cycle(node)
        assert not node.inspector.activated
        assert INSPECTOR_PEER not in node.inspector_session_peers
        await asyncio.wait_for(node._wait_while_paused_by_inspector(), timeout=5.)

    asyncio.run(_scenario())


def test_control_session_drops_what_is_not_an_inspector_command(stepped_clock, root_keys):
    """An interaction on the control session never reaches the hosted agent."""
    async def _scenario():
        node, conn, inspector = _inspected_node(root_keys, control=True)
        await inspector.attach(node)
        injected = []
        node.hosted.inject_received_interaction = lambda *args: injected.append(args)

        inspector.say(Msg.INTERACTION, {"action": "hello"})
        await _cycle(node)

        assert injected == []
        assert node.inspector.activated

    asyncio.run(_scenario())


def test_plain_session_of_the_inspector_node_is_a_normal_peer(stepped_clock, root_keys):
    """Without tmp_inspector in the offer the same human node is enrolled as any peer."""
    async def _scenario():
        node, conn, inspector = _inspected_node(root_keys)
        await inspector.attach(node)

        assert INSPECTOR_PEER in node.hosted.all_agents
        assert INSPECTOR_PEER not in node.inspector_session_peers

    asyncio.run(_scenario())


def test_messages_to_an_inspected_peer_carry_the_inspector_bit(stepped_clock, root_keys):
    """The human node marks the peer it inspects: only that peer gets the bit "1"."""
    async def _scenario():
        node, conn, inspector = _inspected_node(root_keys)
        await inspector.attach(node)

        conn.set_inspected_peer(INSPECTOR_PEER, True)
        await conn.send(INSPECTOR_PEER, None, Msg.INSPECT_ON)
        conn.set_inspected_peer(INSPECTOR_PEER, False)
        await conn.send(INSPECTOR_PEER, None, Msg.INSPECT_ON)

        bits = [msg.piggyback[-1] for _, msg in inspector.p2p.sent]
        assert bits == ["1", "0"]

    asyncio.run(_scenario())


def test_a_replaced_decision_policy_keeps_the_control_session(stepped_clock, root_keys):
    """set_decision_policy replaces the policy only: the control session is still recognised."""
    async def _scenario():
        node, conn, inspector = _inspected_node(root_keys, control=True)

        async def accept_everyone(*args):
            return ProfileDecisionResult(accepted=True)
        node.set_decision_policy(accept_everyone)
        await inspector.attach(node)

        assert INSPECTOR_PEER in node.inspector_session_peers
        assert node.hosted.added == []

    asyncio.run(_scenario())


def test_control_session_after_a_plain_link_takes_the_peer_out_of_the_agents(stepped_clock, root_keys):
    """The inspector leaves a plain link and opens a control session at once: its HELLO
    with a new session id arrives before the GOAWAY of the plain link. The new Session
    supersedes the old one silently, so no CLOSED purges what the plain link enrolled,
    and the old GOAWAY reaches the new Session late."""
    async def _scenario():
        node, conn, plain = _inspected_node(root_keys)
        await plain.attach(node)
        assert INSPECTOR_PEER in node.hosted.all_agents

        # The GOAWAY of the plain link is written but the node reads it only at the end
        await plain.leave()
        old_goaway = list(plain.p2p.inbox)
        plain.p2p.inbox.clear()
        assert old_goaway

        # The same node comes back with a new session id and asks for a control session
        control = _Inspector(plain.p2p, root_keys[0], control=True)
        await control.attach(node)
        plain.p2p.inbox.extend(old_goaway)
        await _cycle(node)
        await _cycle(node)

        assert INSPECTOR_PEER not in node.hosted.all_agents
        assert INSPECTOR_PEER in node.inspector_session_peers
        assert conn.get_pool_of(INSPECTOR_PEER) is not None
        assert node.inspector.activated

    asyncio.run(_scenario())
