"""End-to-end reconnection and keep-alive tests — two SessionManagers wired
through the fake bidirectional transport, driven through transport drops,
re-dials, RESUME exchanges and session-level PING/PONG.

These cover the recovery paths that the unit FSM tests only exercise one side
at a time: RESUME round-trips, the RESUME-NACK → full re-handshake fallback,
grace expiry → LOST + quarantine, and the manager-level SESSION_UNKNOWN
replies a restarted peer sends on behalf of sessions it no longer holds.

Every test runs as a single coroutine under one asyncio.run, mirroring how the
node's main loop drives the SessionManagers (re-dial and PING run inline within
the tick).
"""

import time
import asyncio

import pytest

from unaiverse.networking.session import (
    SessionManager, SessionState, SessionEventType,
)
from unaiverse.networking.session import session as session_mod
from unaiverse.networking.session.sess_msg import WORLD_DISENGAGEMENT
from unaiverse.networking.node.connpool import NodeConn

from conftest import apump, establish_pair

pytestmark = pytest.mark.e2e


def _make_sm(p2p, local_peer_id, node_id):
    return SessionManager(
        p2p=p2p,
        p2p_name=NodeConn.P2P_PUBLIC,
        local_peer_id=local_peer_id,
        local_node_id=node_id,
        local_profile_factory=lambda peer_id: {"node_id": node_id, "ver": "test"},
    )


def test_transport_drop_then_resume(bidirectional_fakeconns, alice_peer_id, bob_peer_id):
    """After a transport drop on both sides, the initiator re-dials, sends
    RESUME, the responder (still holding the session) ACKs, and both sides are
    back to ESTABLISHED with the same session_id."""
    alice_conn, bob_conn, alice_inbox, bob_inbox = bidirectional_fakeconns
    alice_conn.connect_returns = (bob_peer_id, False)

    async def _scenario():
        sm_alice = _make_sm(alice_conn, alice_peer_id, "alice")
        sm_bob = _make_sm(bob_conn, bob_peer_id, "bob")
        await establish_pair(sm_alice, sm_bob, alice_inbox, bob_inbox, bob_peer_id)
        old_sid = sm_alice.get_session(bob_peer_id).session_id

        ev_a = await sm_alice.on_peer_disconnected(bob_peer_id)
        ev_b = await sm_bob.on_peer_disconnected(alice_peer_id)
        assert [e.type for e in ev_a] == [SessionEventType.RECONNECTING]
        assert [e.type for e in ev_b] == [SessionEventType.RECONNECTING]

        # Alice's tick launches the re-dial; a second tick (after the dial task runs)
        # reaps it and sends RESUME.
        await sm_alice.tick()
        await asyncio.sleep(0.05)
        await sm_alice.tick()
        assert sm_alice.get_session(bob_peer_id)._reconnect_substep == "resume_sent"

        # Bob holds the session (RECONNECTING) → ACK + RESUMED on his side.
        bob_events = await apump(bob_inbox, sm_bob)
        assert [e.type for e in bob_events] == [SessionEventType.RESUMED]
        # Alice processes the ACK → RESUMED on her side.
        alice_events = await apump(alice_inbox, sm_alice)
        assert [e.type for e in alice_events] == [SessionEventType.RESUMED]

        a_sess = sm_alice.get_session(bob_peer_id)
        b_sess = sm_bob.get_session(alice_peer_id)
        assert a_sess.state == SessionState.ESTABLISHED
        assert b_sess.state == SessionState.ESTABLISHED
        assert a_sess.session_id == old_sid == b_sess.session_id

    asyncio.run(_scenario())


def test_resume_nack_triggers_full_rehandshake(bidirectional_fakeconns,
                                               alice_peer_id, bob_peer_id):
    """If the peer restarted (fresh SessionManager, no session), the RESUME is
    NACKed with SESSION_UNKNOWN and the initiator re-runs the full handshake
    with a rotated session_id, ending ESTABLISHED on both sides."""
    alice_conn, bob_conn, alice_inbox, bob_inbox = bidirectional_fakeconns
    alice_conn.connect_returns = (bob_peer_id, False)

    async def _scenario():
        sm_alice = _make_sm(alice_conn, alice_peer_id, "alice")
        sm_bob = _make_sm(bob_conn, bob_peer_id, "bob")
        await establish_pair(sm_alice, sm_bob, alice_inbox, bob_inbox, bob_peer_id)
        old_sid = sm_alice.get_session(bob_peer_id).session_id

        # Bob "restarts": a fresh manager on the same conn, empty registry.
        sm_bob = _make_sm(bob_conn, bob_peer_id, "bob")

        await sm_alice.on_peer_disconnected(bob_peer_id)
        await sm_alice.tick()          # launch the re-dial
        await asyncio.sleep(0.05)
        await sm_alice.tick()          # reap → RESUME sent

        # Bob's manager holds no session → RESUME_ACK(SESSION_UNKNOWN).
        assert await apump(bob_inbox, sm_bob) == []
        # Alice falls back to a fresh handshake (re-HELLO, rotated session_id).
        assert await apump(alice_inbox, sm_alice) == []
        a_sess = sm_alice.get_session(bob_peer_id)
        assert a_sess.state == SessionState.HELLO_SENT
        assert a_sess.session_id != old_sid

        # Complete the new handshake.
        await apump(bob_inbox, sm_bob)
        await apump(alice_inbox, sm_alice)
        bob_events = await apump(bob_inbox, sm_bob)
        alice_events = await apump(alice_inbox, sm_alice)
        assert [e.type for e in bob_events] == [SessionEventType.ESTABLISHED]
        assert [e.type for e in alice_events] == [SessionEventType.ESTABLISHED]
        assert sm_alice.get_session(bob_peer_id).session_id == \
               sm_bob.get_session(alice_peer_id).session_id
        assert sm_alice.get_session(bob_peer_id).remote_profile == {"node_id": "bob", "ver": "test"}

    asyncio.run(_scenario())


def test_redial_failure_backoff_then_grace_expiry_lost_and_quarantine(
        bidirectional_fakeconns, alice_peer_id, bob_peer_id):
    """While the peer stays unreachable, re-dials back off behind the
    _next_redial_at gate; when the grace window expires the session is LOST,
    evicted from the registry, and the peer is quarantined so an immediate
    re-initiate fails without dialing."""
    alice_conn, bob_conn, alice_inbox, bob_inbox = bidirectional_fakeconns
    alice_conn.connect_returns = (bob_peer_id, False)

    async def _scenario():
        sm_alice = _make_sm(alice_conn, alice_peer_id, "alice")
        sm_bob = _make_sm(bob_conn, bob_peer_id, "bob")
        await establish_pair(sm_alice, sm_bob, alice_inbox, bob_inbox, bob_peer_id)
        dials_after_handshake = len(alice_conn.connect_calls)

        alice_conn.connect_returns = (None, False)
        await sm_alice.on_peer_disconnected(bob_peer_id)
        sess = sm_alice.get_session(bob_peer_id)

        # First tick launches the re-dial; a second tick (after the dial task runs and
        # fails) reaps it and arms the backoff gate.
        await sm_alice.tick()
        await asyncio.sleep(0.05)
        await sm_alice.tick()
        assert len(alice_conn.connect_calls) == dials_after_handshake + 1
        assert sess._reconnect_attempts == 1
        assert sess._next_redial_at > time.monotonic()

        # Another tick right away: gated by _next_redial_at, no new dial.
        await sm_alice.tick()
        await asyncio.sleep(0.05)
        assert len(alice_conn.connect_calls) == dials_after_handshake + 1

        # Grace expiry: check_timeout fires LOST before a re-dial can run,
        # the session is evicted and the peer is quarantined.
        events = await sm_alice.tick(time.monotonic() + session_mod._TIMEOUT_RECONNECT_S + 1.0)
        assert [e.type for e in events] == [SessionEventType.LOST]
        assert sm_alice.get_session(bob_peer_id) is None
        assert bob_peer_id in sm_alice._quarantine

        # A re-initiate during quarantine fails immediately, without dialing.
        events = await sm_alice.initiate(bob_peer_id, ["/ip4/127.0.0.1/tcp/0"])
        assert [e.type for e in events] == [SessionEventType.FAILED]
        assert events[0].data["reason"].startswith("quarantined")
        assert len(alice_conn.connect_calls) == dials_after_handshake + 1

    asyncio.run(_scenario())


def test_keepalive_ping_pong_roundtrip(bidirectional_fakeconns, alice_peer_id, bob_peer_id):
    """A due keep-alive PING reaches the peer, the peer PONGs ok=true, and the
    initiator clears its in-flight state without leaving ESTABLISHED."""
    alice_conn, bob_conn, alice_inbox, bob_inbox = bidirectional_fakeconns
    alice_conn.connect_returns = (bob_peer_id, False)

    async def _scenario():
        sm_alice = _make_sm(alice_conn, alice_peer_id, "alice")
        sm_bob = _make_sm(bob_conn, bob_peer_id, "bob")
        await establish_pair(sm_alice, sm_bob, alice_inbox, bob_inbox, bob_peer_id)

        a_sess = sm_alice.get_session(bob_peer_id)
        a_sess._last_ping_at -= 16.0   # past the 15s keep-alive period
        await sm_alice.tick()
        await asyncio.sleep(0.05)      # let the fire-and-forget PING send run
        assert a_sess._ping_in_flight is True

        assert await apump(bob_inbox, sm_bob) == []     # PING → PONG ok=true
        assert await apump(alice_inbox, sm_alice) == []  # PONG absorbed
        assert a_sess._ping_in_flight is False
        assert a_sess._consecutive_ping_failures == 0
        assert a_sess.state == SessionState.ESTABLISHED

    asyncio.run(_scenario())


def test_keepalive_pong_not_ok_from_restarted_peer(bidirectional_fakeconns,
                                                   alice_peer_id, bob_peer_id):
    """A restarted peer answers our PING with the manager-level PONG ok=false
    (it holds no session) — that is a hard liveness failure → RECONNECTING."""
    alice_conn, bob_conn, alice_inbox, bob_inbox = bidirectional_fakeconns
    alice_conn.connect_returns = (bob_peer_id, False)

    async def _scenario():
        sm_alice = _make_sm(alice_conn, alice_peer_id, "alice")
        sm_bob = _make_sm(bob_conn, bob_peer_id, "bob")
        await establish_pair(sm_alice, sm_bob, alice_inbox, bob_inbox, bob_peer_id)

        sm_bob = _make_sm(bob_conn, bob_peer_id, "bob")  # Bob restarts

        a_sess = sm_alice.get_session(bob_peer_id)
        a_sess._last_ping_at -= 16.0
        await sm_alice.tick()
        await asyncio.sleep(0.05)

        assert await apump(bob_inbox, sm_bob) == []      # manager replies ok=false
        alice_events = await apump(alice_inbox, sm_alice)
        assert [e.type for e in alice_events] == [SessionEventType.RECONNECTING]
        assert a_sess.state == SessionState.RECONNECTING

    asyncio.run(_scenario())


def test_probe_of_a_reconnecting_responder_meets_a_peer_without_the_session(
        bidirectional_fakeconns, alice_peer_id, bob_peer_id):
    """The initiator lost the Session and stays silent (it restarted, or it gave the
    Session up while the responder was frozen), and the responder sees a transport loss
    and nothing else. It cannot dial and no RESUME will come: its probe is what reaches
    the peer, whose manager answers PONG ok=false for a Session it does not hold. The
    responder is then LOST after the short window with the reason of a peer that lost the
    Session, where it used to wait the whole reconnect window."""
    alice_conn, bob_conn, alice_inbox, bob_inbox = bidirectional_fakeconns
    alice_conn.connect_returns = (bob_peer_id, False)

    async def _scenario():
        sm_alice = _make_sm(alice_conn, alice_peer_id, "alice")
        sm_bob = _make_sm(bob_conn, bob_peer_id, "bob")
        await establish_pair(sm_alice, sm_bob, alice_inbox, bob_inbox, bob_peer_id)

        sm_alice = _make_sm(alice_conn, alice_peer_id, "alice")   # Alice restarts, does not dial

        ev_b = await sm_bob.on_peer_disconnected(alice_peer_id)
        assert [e.type for e in ev_b] == [SessionEventType.RECONNECTING]
        b_sess = sm_bob.get_session(alice_peer_id)
        assert b_sess._timeout_s == session_mod._TIMEOUT_RECONNECT_S

        assert await sm_bob.tick() == []
        await asyncio.sleep(0)                               # the probe send is a task
        assert await apump(alice_inbox, sm_alice) == []      # manager replies ok=false
        assert await apump(bob_inbox, sm_bob) == []          # no second RECONNECTING
        window = session_mod._TIMEOUT_PEER_LOST_SESSION_S
        assert b_sess.state == SessionState.RECONNECTING and b_sess._timeout_s == window

        events = await sm_bob.tick(b_sess._state_entered_at + window + 0.1)
        assert [e.type for e in events] == [SessionEventType.LOST]
        assert events[0].data["reason"] == "peer_lost_session"
        assert sm_bob.get_session(alice_peer_id) is None

    asyncio.run(_scenario())


def test_loss_seen_by_the_responder_alone_is_healed_by_its_probe(
        bidirectional_fakeconns, alice_peer_id, bob_peer_id):
    """Only the responder is told of a transport loss; the initiator saw nothing and its
    Session is ESTABLISHED, so it will send no RESUME. The transport works. The probe of
    the responder is answered ok=true by the Session of the initiator, and the responder
    is back at once with RESUMED: the initiator has no event at all, and nobody has a
    terminal one. The responder used to ride its whole window to LOST, and the initiator
    then had to make a new handshake."""
    alice_conn, bob_conn, alice_inbox, bob_inbox = bidirectional_fakeconns
    alice_conn.connect_returns = (bob_peer_id, False)

    async def _scenario():
        sm_alice = _make_sm(alice_conn, alice_peer_id, "alice")
        sm_bob = _make_sm(bob_conn, bob_peer_id, "bob")
        await establish_pair(sm_alice, sm_bob, alice_inbox, bob_inbox, bob_peer_id)
        sid = sm_bob.get_session(alice_peer_id).session_id

        ev_b = await sm_bob.on_peer_disconnected(alice_peer_id)
        assert [e.type for e in ev_b] == [SessionEventType.RECONNECTING]

        assert await sm_bob.tick() == []
        await asyncio.sleep(0)                               # the probe send is a task
        assert await apump(alice_inbox, sm_alice) == []      # ESTABLISHED: PONG ok=true, no event
        bob_events = await apump(bob_inbox, sm_bob)
        assert [e.type for e in bob_events] == [SessionEventType.RESUMED]
        assert bob_events[0].data["profile"] == {"node_id": "alice", "ver": "test"}

        a_sess, b_sess = sm_alice.get_session(bob_peer_id), sm_bob.get_session(alice_peer_id)
        assert a_sess.state == SessionState.ESTABLISHED and b_sess.state == SessionState.ESTABLISHED
        assert a_sess.session_id == sid == b_sess.session_id
        # The reconnect window is gone with the state: nothing expires later.
        assert await sm_bob.tick(time.monotonic() + session_mod._TIMEOUT_RECONNECT_S + 1.0) == []
        assert sm_bob.get_session(alice_peer_id) is b_sess

    asyncio.run(_scenario())


def test_loss_seen_by_both_sides_resumes_each_of_them_once(
        bidirectional_fakeconns, alice_peer_id, bob_peer_id):
    """Both sides are told of the loss. The probe of the responder gets there first: the
    initiator, which is reconnecting, answers ok=true and the responder is back. The
    RESUME of the initiator then finds it ESTABLISHED and is acked with no event, and the
    ack brings the initiator back. One RESUMED on each side, same session."""
    alice_conn, bob_conn, alice_inbox, bob_inbox = bidirectional_fakeconns
    alice_conn.connect_returns = (bob_peer_id, False)

    async def _scenario():
        sm_alice = _make_sm(alice_conn, alice_peer_id, "alice")
        sm_bob = _make_sm(bob_conn, bob_peer_id, "bob")
        await establish_pair(sm_alice, sm_bob, alice_inbox, bob_inbox, bob_peer_id)
        sid = sm_bob.get_session(alice_peer_id).session_id
        await sm_alice.on_peer_disconnected(bob_peer_id)
        await sm_bob.on_peer_disconnected(alice_peer_id)

        await sm_bob.tick()                                  # the probe leaves
        await asyncio.sleep(0)
        assert await apump(alice_inbox, sm_alice) == []      # RECONNECTING: PONG ok=true
        bob_events = await apump(bob_inbox, sm_bob)
        assert [e.type for e in bob_events] == [SessionEventType.RESUMED]

        await sm_alice.tick()                                # the probe was the sign: RESUME sent
        assert await apump(bob_inbox, sm_bob) == []          # acked, no second RESUMED
        alice_events = await apump(alice_inbox, sm_alice)
        assert [e.type for e in alice_events] == [SessionEventType.RESUMED]

        a_sess, b_sess = sm_alice.get_session(bob_peer_id), sm_bob.get_session(alice_peer_id)
        assert a_sess.state == SessionState.ESTABLISHED and b_sess.state == SessionState.ESTABLISHED
        assert a_sess.session_id == sid == b_sess.session_id

    asyncio.run(_scenario())


def test_initiator_whose_dials_fail_resumes_on_the_connection_the_responder_opened(
        bidirectional_fakeconns, alice_peer_id, bob_peer_id):
    """The responder was stopped for a while and noticed nothing: its Session is
    ESTABLISHED. It moved meanwhile (another relay), so every dial of the initiator, which
    goes to the addresses it started with, fails. The link comes back from the other side:
    the keep-alive PING of the responder opens a connection toward the initiator. On that
    PING the initiator sends RESUME and is back, with no dial that succeeded. It used to
    answer the PING, go on dialling and lose the Session at the end of its window, with
    the responder still holding it."""
    alice_conn, bob_conn, alice_inbox, bob_inbox = bidirectional_fakeconns
    alice_conn.connect_returns = (bob_peer_id, False)

    async def _scenario():
        sm_alice = _make_sm(alice_conn, alice_peer_id, "alice")
        sm_bob = _make_sm(bob_conn, bob_peer_id, "bob")
        await establish_pair(sm_alice, sm_bob, alice_inbox, bob_inbox, bob_peer_id)
        a_sess, b_sess = sm_alice.get_session(bob_peer_id), sm_bob.get_session(alice_peer_id)
        sid = a_sess.session_id

        alice_conn.connect_returns = (None, False)           # the responder moved
        dials = len(alice_conn.connect_calls)
        ev_a = await sm_alice.on_peer_disconnected(bob_peer_id)
        assert [e.type for e in ev_a] == [SessionEventType.RECONNECTING]
        await sm_alice.tick()
        await asyncio.sleep(0.05)
        await sm_alice.tick()                                # a redial, failed
        assert len(alice_conn.connect_calls) == dials + 1
        assert a_sess.state == SessionState.RECONNECTING and not bob_inbox

        b_sess._last_ping_at -= session_mod._KEEPALIVE_PERIOD_S + 1.0
        await sm_bob.tick()                                  # the keep-alive of the responder
        assert await apump(alice_inbox, sm_alice) == []      # PONG ok=true, and the sign
        await sm_alice.tick()                                # RESUME on that connection
        assert len(alice_conn.connect_calls) == dials + 1    # no dial was made for it
        assert await apump(bob_inbox, sm_bob) == []          # PONG taken, RESUME acked: no event
        alice_events = await apump(alice_inbox, sm_alice)
        assert [e.type for e in alice_events] == [SessionEventType.RESUMED]

        assert a_sess.state == SessionState.ESTABLISHED and b_sess.state == SessionState.ESTABLISHED
        assert a_sess.session_id == sid == b_sess.session_id
        assert b_sess._consecutive_ping_failures == 0 and b_sess._ping_in_flight is False

    asyncio.run(_scenario())


def test_terminal_session_is_evicted_and_inbound_rehandshake_works(
        bidirectional_fakeconns, alice_peer_id, bob_peer_id):
    """After an intentional close, the responder side must evict the CLOSED
    session so a later inbound HELLO from the same peer can re-handshake."""
    alice_conn, bob_conn, alice_inbox, bob_inbox = bidirectional_fakeconns
    alice_conn.connect_returns = (bob_peer_id, False)

    async def _scenario():
        sm_alice = _make_sm(alice_conn, alice_peer_id, "alice")
        sm_bob = _make_sm(bob_conn, bob_peer_id, "bob")
        await establish_pair(sm_alice, sm_bob, alice_inbox, bob_inbox, bob_peer_id)

        # Alice closes intentionally; Bob sees CLOSED via deliver.
        await sm_alice.close_session(bob_peer_id, WORLD_DISENGAGEMENT)
        bob_events = await apump(bob_inbox, sm_bob)
        assert [e.type for e in bob_events] == [SessionEventType.CLOSED]
        alice_events = await apump(alice_inbox, sm_alice)   # GOAWAY_ACK → CLOSED
        assert [e.type for e in alice_events] == [SessionEventType.CLOSED]

        # The terminal session must not linger in Bob's registry.
        assert sm_bob.get_session(alice_peer_id) is None

        # Alice re-initiates: Bob must answer the fresh HELLO and the pair must
        # reach ESTABLISHED again.
        init_events, resp_events = await establish_pair(
            sm_alice, sm_bob, alice_inbox, bob_inbox, bob_peer_id)
        assert [e.type for e in init_events] == [SessionEventType.ESTABLISHED]
        assert [e.type for e in resp_events] == [SessionEventType.ESTABLISHED]

    asyncio.run(_scenario())


def test_has_active_sessions_tracks_lifecycle(bidirectional_fakeconns,
                                              alice_peer_id, bob_peer_id):
    """has_active_sessions is the Node's "am I idle?" probe (it gates the clock
    slowdown): True from ESTABLISHED through RECONNECTING, False once closed."""
    alice_conn, bob_conn, alice_inbox, bob_inbox = bidirectional_fakeconns
    alice_conn.connect_returns = (bob_peer_id, False)

    async def _scenario():
        sm_alice = _make_sm(alice_conn, alice_peer_id, "alice")
        sm_bob = _make_sm(bob_conn, bob_peer_id, "bob")
        assert sm_alice.has_active_sessions() is False

        await establish_pair(sm_alice, sm_bob, alice_inbox, bob_inbox, bob_peer_id)
        assert sm_alice.has_active_sessions() is True
        assert sm_bob.has_active_sessions() is True

        # A reconnect grace window still counts as active (keep-alive must keep
        # running at full pump speed to drive the RESUME).
        await sm_alice.on_peer_disconnected(bob_peer_id)
        assert sm_alice.get_session(bob_peer_id).state == SessionState.RECONNECTING
        assert sm_alice.has_active_sessions() is True

        # An intentional close on the other pair member drops it to inactive.
        await sm_bob.close_session(alice_peer_id, WORLD_DISENGAGEMENT)
        assert sm_bob.has_active_sessions() is False

    asyncio.run(_scenario())


def test_requires_fast_clock_covers_handshake_in_flight(bidirectional_fakeconns,
                                                        alice_peer_id, bob_peer_id):
    """A handshake in flight (HELLO_SENT, not yet ESTABLISHED) must keep the main loop
    at full speed: requires_fast_clock is True while has_active_sessions is still False.
    This is the bug S7 fixes — the old idle check counted only ESTABLISHED/RECONNECTING
    and so let a slowed clock starve the handshake into a timeout."""
    alice_conn, bob_conn, alice_inbox, bob_inbox = bidirectional_fakeconns
    alice_conn.connect_returns = (bob_peer_id, False)

    async def _scenario():
        sm_alice = _make_sm(alice_conn, alice_peer_id, "alice")
        # Idle: no Sessions yet.
        assert sm_alice.requires_fast_clock() is False
        assert sm_alice.has_active_sessions() is False

        # Start the handshake but do not pump the peer: Alice sits in HELLO_SENT. Design A:
        # initiate() launches the dial task; let it run and tick to reap it into the HELLO.
        await sm_alice.initiate(bob_peer_id, ["/ip4/127.0.0.1/tcp/0"])
        await asyncio.sleep(0)
        await sm_alice.tick()
        assert sm_alice.get_session(bob_peer_id).state == SessionState.HELLO_SENT

        # The handshake in flight keeps the clock fast, even though has_active_sessions
        # (which counts only ESTABLISHED/RECONNECTING) still reports idle.
        assert sm_alice.requires_fast_clock() is True
        assert sm_alice.has_active_sessions() is False

    asyncio.run(_scenario())
