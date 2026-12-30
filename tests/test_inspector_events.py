"""The timeline of the inspector (InspectorEvents) and the entries that the hooks add to it.

The first tests use the class alone. The others run REAL agents of ``inproc_harness`` so that the hooks of the
machine, of the interaction manager, of the agent and of the node add their entries as in a running node.
"""

import asyncio
import json

import pytest

from unaiverse.clock import clock
from unaiverse.networking.p2p.messages import Msg
from unaiverse.utils.logger import log, _Logger, Ch
from unaiverse.networking.node.inspector import Inspector
from unaiverse.utils.inspector_events import InspectorEvents, inspector_events

from inproc_harness import InProcSwitchboard, InProcNodeConn, HarnessClock, build_real_agent_node, tick, ROLE_PUBLIC

pytestmark = pytest.mark.e2e


@pytest.fixture
def harness_clock():
    saved = getattr(clock, "_Clock__instance", None)
    fc = HarnessClock()
    clock.set(fc)
    fc.next_cycle()
    yield fc
    setattr(clock, "_Clock__instance", saved)


@pytest.fixture(autouse=True)
def _timeline_off():
    """The timeline is one object for the process: every test leaves it off and empty."""
    yield
    inspector_events.stop()


def _echo(x):
    return x


def _agent(pub_id: str, node_id: str, world_id: str, sb: InProcSwitchboard):
    conn = InProcNodeConn(node_id, pub_id, world_id, sb)
    node, agent = build_real_agent_node(pub_id, proc=_echo, proc_inputs=["text"], proc_outputs=["text"],
                                        conn=conn, node_id=node_id, world_peer_id=world_id, role="public_agent")
    return node, agent, conn


def test_the_timeline_records_only_while_started_and_counts_what_it_drops(harness_clock):
    events = InspectorEvents()
    events.add("log", msg="before")
    assert len(events.entries) == 0

    events.start()
    for i in range(InspectorEvents.MAX_KEPT + 5):
        events.add("log", msg=str(i))
    assert events.dropped == 5
    assert events.entries[0]["id"] == 5

    taken = events.take()
    assert len(taken) == InspectorEvents.MAX_PER_STATUS
    assert [e["id"] for e in taken[:2]] == [5, 6]
    assert taken[0]["t"] == clock.get_time() and taken[0]["kind"] == "log"


def test_log_lines_of_the_console_channels_become_entries(harness_clock, monkeypatch):
    # The lines are written on the logger itself: a test of the HSM leaves log.user patched on the proxy
    logger = _Logger(name="test", log_dir="/tmp", active={Ch.USER, Ch.MISC}, screen=set(), no_color=True,
                     file_enabled=False)
    monkeypatch.setattr(log, "_Logger__instance", logger)
    inspector_events.start()
    logger.user("hello <b>owner</b>")
    logger.misc("not for the console")
    assert [(e["kind"], e["ch"], e["msg"]) for e in inspector_events.entries] == [("log", "USER", "hello <b>owner</b>")]

    inspector_events.stop()
    logger.user("after the inspector left")
    assert list(inspector_events.entries) == []


def test_the_owner_asks_for_more_channels_and_the_node_logs_as_before_when_the_inspector_leaves(harness_clock,
                                                                                                 monkeypatch):
    # MISC is on in the node and NETWORK is off. When the inspector leaves only NETWORK goes off again
    logger = _Logger(name="test", log_dir="/tmp", active={Ch.USER, Ch.MISC}, screen=set(), no_color=True,
                     file_enabled=False)
    monkeypatch.setattr(log, "_Logger__instance", logger)

    class GoneNode:
        class conn:
            @staticmethod
            def get_pool_of(peer_id):
                return None  # The inspector is in no pool: drop_if_gone() deactivates it

    inspector = Inspector(GoneNode())
    inspector.activate("inspector-peer")
    asyncio.run(inspector.handle_command("log", "NETWORK, MISC", "c1"))
    logger.network("peer connected")
    logger.misc("startup done")
    logger.session("not asked")
    lines = [(e["ch"], e["msg"]) for e in inspector_events.entries if e["kind"] == "log"]
    assert ("NETWORK", "peer connected") in lines and ("MISC", "startup done") in lines
    assert "SESSION" not in [ch for ch, msg in lines]
    assert inspector.acks[-1]["ok"] is True

    # A name that is not a channel changes nothing and says why
    asyncio.run(inspector.handle_command("log", "NETWORK,LOUD", "c2"))
    assert inspector.acks[-1]["error"] == "Unknown log channel: LOUD"
    assert inspector_events.extra_channels == {Ch.NETWORK, Ch.MISC}

    inspector.drop_if_gone()
    assert logger.is_active(Ch.MISC) and not logger.is_active(Ch.NETWORK)


def test_a_new_start_empties_the_timeline(harness_clock):
    inspector_events.start()
    inspector_events.add("log", msg="old")
    inspector_events.start()
    assert list(inspector_events.entries) == []


def test_an_idle_lone_wolf_records_its_attempts_and_the_status_carries_them(harness_clock):
    """The lone-wolf machine tries "process" at every tick and fails without input."""
    async def _scenario():
        node, agent, conn = _agent("A-pub", "node-A", "A-world", InProcSwitchboard())
        conn.public_peer_id = "A-pub"
        conn.world_peer_id = "A-world"
        conn.get_rtt_ms = lambda peer_id: 12.5
        conn.get_relayed_peers = lambda: {"inspector-peer"}
        conn.peer_id_to_pool_name["inspector-peer"] = conn.IN_PUBLIC
        node.inspector = Inspector(node)
        node.inspector.activate("inspector-peer")
        sent = []

        async def record(peer_id, channel_trail, content_type, content=None, **kwargs):
            if content_type == Msg.CONSOLE_AND_BEHAV_STATUS:
                sent.append(content)
            return True
        conn.send = record

        await tick(node)
        await node.inspector.send_status()

        status = sent[-1]
        kinds = [(e["kind"], e.get("outcome")) for e in status["events"]]
        assert kinds == [("action_start", None), ("action_end", "failed")]
        start = status["events"][0]
        assert start["machine"] == "lone_wolf" and start["name"] == "process"
        assert start["state"] == "ready" and start["to"] == "self_generated" and start["requester"] == "system"
        assert status["events_dropped"] == 0

        resources = status["resources"]
        assert resources["t"] == status["t"]
        assert resources["processor"] == {"kind": "chat", "name": "function", "model": None}
        assert resources["connections"] == [{"peer": "inspector-peer", "pool": conn.IN_PUBLIC, "rtt_ms": 12.5,
                                             "relayed": True}]
        assert resources["rss_mb"] > 0 and resources["sys_mem_used_gb"] > 0
        print("\nstatus v2:", json.dumps(status))

        # Each entry travels once
        await node.inspector.send_status()
        assert sent[-1]["events"] == []

    asyncio.run(_scenario())


def test_a_request_and_its_answer_leave_every_kind_of_entry(harness_clock):
    """A asks "process" to B: the messages both ways, the action of B with its transition and the end of the
    interaction on both sides. The two agents share the timeline of the process."""
    async def _scenario():
        sb = InProcSwitchboard()
        node_a, agent_a, conn_a = _agent("A-pub", "node-A", "A-world", sb)
        node_b, agent_b, conn_b = _agent("B-pub", "node-B", "B-world", sb)
        conn_a.register_peer("B-pub", node_id="node-B", role=ROLE_PUBLIC, pool=conn_a.IN_PUBLIC)
        await agent_a.add_agent("B-pub", agent_b.node_profile)
        conn_b.register_peer("A-pub", node_id="node-A", role=ROLE_PUBLIC, pool=conn_b.IN_PUBLIC)
        await agent_b.add_agent("A-pub", agent_a.node_profile)
        agent_a.behav.enable(False)
        agent_b.behav.enable(False)

        inspector_events.start()
        assert await agent_a.send(action_name="process", target="B-pub", data_samples={"proc_output_0": "hi"})
        uuid = agent_a.last_sent_interaction.uuid
        for _ in range(8):
            await tick(node_a)
            await tick(node_b)
        return uuid

    uuid = asyncio.run(_scenario())
    entries = [e for e in inspector_events.entries if e.get("uuid") == uuid or e.get("requester") == "A-pub"]
    seen = {(e["kind"], e.get("content_type"), e.get("peer"), e.get("outcome"), e.get("reason")) for e in entries}

    assert ("msg_out", Msg.INTERACTION, "B-pub", None, None) in seen
    assert ("msg_in", Msg.INTERACTION, "A-pub", None, None) in seen
    assert ("msg_out", Msg.INTERACTION_STATUS, "A-pub", None, "ok") in seen
    assert ("msg_in", Msg.INTERACTION_STATUS, "B-pub", None, "ok") in seen
    assert ("action_start", None, None, None, None) in seen
    assert ("interaction_end", None, None, None, "ok") in seen

    # B served the request: its "process" ended done and moved the machine from ready to generated
    done = [e for e in inspector_events.entries if e["kind"] == "action_end" and e["outcome"] == "done"]
    assert any(e["name"] == "process" for e in done)
    moves = [(e["state"], e["to"]) for e in inspector_events.entries if e["kind"] == "transition"]
    assert ("ready", "generated") in moves


def _attempt(events, machine, action, outcome="failed", reason=None):
    """One attempt of an action, as act_transitions() reports it."""
    events.add_action("action_start", machine, action, state="ready", to="next", requester="system")
    if reason is not None:
        events.note_failure(reason)
    events.add_action("action_end", machine, action, outcome=outcome)


def test_repeated_failures_make_one_entry_with_a_count_per_machine(harness_clock):
    """An agent in a world ticks both machines: each keeps its own run, and a log line ends both runs."""
    from types import SimpleNamespace
    agent = SimpleNamespace()
    lone_wolf = SimpleNamespace(agent=agent)
    world = SimpleNamespace(agent=agent)
    agent.behav_lone_wolf = lone_wolf
    process = SimpleNamespace(id=1, name="process")
    connect = SimpleNamespace(id=7, name="connect")
    events = InspectorEvents()
    events.start()

    for _ in range(3):
        _attempt(events, world, connect)
        _attempt(events, lone_wolf, process)
        harness_clock.next_cycle()
    rows = [(e["kind"], e["machine"], e.get("count")) for e in events.entries]
    assert rows == [("action_start", "world", None), ("action_end", "world", 3),
                    ("action_start", "lone_wolf", None), ("action_end", "lone_wolf", 3)]
    assert events.entries[1]["t"] == 1001.0 and events.entries[1]["t_last"] == 1003.0

    # A log line stays in its place and ends the runs: the next failures start new rows
    events.add("log", ch="USER", msg="hello")
    _attempt(events, lone_wolf, process)
    _attempt(events, lone_wolf, process)
    assert [(e["kind"], e.get("count")) for e in list(events.entries)[4:]] == [
        ("log", None), ("action_start", None), ("action_end", 2)]

    # A done attempt is never merged
    _attempt(events, lone_wolf, process, outcome="done")
    assert [e["kind"] for e in list(events.entries)[-2:]] == ["action_start", "action_end"]
    assert events.entries[-1]["outcome"] == "done"


def test_an_idle_machine_that_tries_two_actions_in_turn_keeps_one_run_for_each(harness_clock):
    """Without a run per action, an idle world fills the timeline in half a minute and the messages fall off."""
    from types import SimpleNamespace
    machine = SimpleNamespace(agent=SimpleNamespace())
    disconnected = SimpleNamespace(id=2, name="disconnected")
    generate = SimpleNamespace(id=3, name="generate")
    events = InspectorEvents()
    events.start()

    for _ in range(5):
        _attempt(events, machine, disconnected)
        _attempt(events, machine, generate)
    assert [(e["kind"], e["name"], e.get("count")) for e in events.entries] == [
        ("action_start", "disconnected", None), ("action_end", "disconnected", 5),
        ("action_start", "generate", None), ("action_end", "generate", 5)]

    # An action that succeeds ends the runs of both
    _attempt(events, machine, generate, outcome="done")
    _attempt(events, machine, disconnected)
    assert events.entries[-1].get("count") is None
    assert len(events.entries) == 8


def test_a_counted_entry_already_sent_travels_again_with_its_id(harness_clock):
    from types import SimpleNamespace
    agent = SimpleNamespace()
    machine = SimpleNamespace(agent=agent)
    agent.behav_lone_wolf = machine
    process = SimpleNamespace(id=1, name="process")
    events = InspectorEvents()
    events.start()

    _attempt(events, machine, process)
    first = events.take()
    assert [e["kind"] for e in first] == ["action_start", "action_end"]

    _attempt(events, machine, process)
    _attempt(events, machine, process)
    second = events.take()
    assert [(e["id"], e["kind"], e["count"]) for e in second] == [(first[1]["id"], "action_end", 3)]
    assert events.take() == []


def test_an_idle_agent_makes_one_row_over_many_ticks(harness_clock):
    async def _scenario():
        node, agent, conn = _agent("A-pub", "node-A", "A-world", InProcSwitchboard())
        inspector_events.start()
        for _ in range(20):
            await tick(node)
        return list(inspector_events.entries)

    entries = asyncio.run(_scenario())
    assert [(e["kind"], e.get("outcome"), e.get("count")) for e in entries] == [
        ("action_start", None, None), ("action_end", "failed", 20)]


def test_a_failed_action_carries_the_cause_that_was_noted_for_it(harness_clock):
    from types import SimpleNamespace
    agent = SimpleNamespace()
    machine = SimpleNamespace(agent=agent)
    agent.behav_lone_wolf = machine
    send = SimpleNamespace(id=3, name="send")
    events = InspectorEvents()
    events.start()

    events.add_action("action_start", machine, send, state="ready", to="asked", requester="system")
    events.note_failure("x" * 300)
    events.add_action("action_end", machine, send, outcome="failed")
    assert events.entries[-1]["reason"] == "x" * InspectorEvents.MAX_REASON_CHARS

    # A cause belongs to its attempt only: the next failure without one carries none
    events.add("log", ch="USER", msg="next")
    _attempt(events, machine, send)
    assert "reason" not in events.entries[-1]


def test_a_different_cause_starts_a_new_run_of_failures(harness_clock):
    """One failure without a cause and two timeouts are two rows: each count holds the failures with that cause."""
    from types import SimpleNamespace
    machine = SimpleNamespace(agent=SimpleNamespace())
    send = SimpleNamespace(id=3, name="send")
    events = InspectorEvents()
    events.start()

    _attempt(events, machine, send)
    _attempt(events, machine, send, reason="timeout")
    _attempt(events, machine, send, reason="timeout")
    assert [(e["kind"], e.get("reason"), e.get("count")) for e in events.entries] == [
        ("action_start", None, None), ("action_end", None, None),
        ("action_start", None, None), ("action_end", "timeout", 2)]


def test_a_run_of_failures_with_ever_new_causes_stays_short(harness_clock):
    """An error whose text changes at every attempt (a request id in it) does not push the older entries out."""
    from types import SimpleNamespace
    machine = SimpleNamespace(agent=SimpleNamespace())
    send = SimpleNamespace(id=3, name="send")
    events = InspectorEvents()
    events.start()

    events.add("msg_in", peer="B-pub")
    for i in range(550):
        _attempt(events, machine, send, reason=f"HTTP 500, request {i}")
    ends = [e for e in events.entries if e["kind"] == "action_end"]
    assert events.entries[0]["kind"] == "msg_in" and events.dropped == 0
    assert len(ends) == InspectorEvents.MAX_CAUSES
    assert [e.get("count", 1) for e in ends] == [1, 1, 1, 1, 546]
    assert ends[-1]["reason"] == "HTTP 500, request 549"

    # A failure without a cause has its own entry and leaves the count of the errors as it is
    _attempt(events, machine, send)
    assert "reason" not in events.entries[-1] and "count" not in events.entries[-1]
    assert ends[-1]["count"] == 546 and ends[-1]["reason"] == "HTTP 500, request 549"

    # Something else ends the run: the next causes have their rows again
    events.add("log", ch="USER", msg="next")
    _attempt(events, machine, send, reason="timeout")
    assert events.entries[-1]["reason"] == "timeout" and "count" not in events.entries[-1]


def test_the_idle_attempts_of_an_action_do_not_hide_its_errors(harness_clock):
    """The web app hides the failures without a cause: the errors between them keep their own count."""
    from types import SimpleNamespace
    machine = SimpleNamespace(agent=SimpleNamespace())
    send = SimpleNamespace(id=3, name="send")
    events = InspectorEvents()
    events.start()

    for i in range(300):
        _attempt(events, machine, send, reason="HTTP 500" if i % 10 == 9 else None)
    ends = [e for e in events.entries if e["kind"] == "action_end"]
    assert [(e.get("reason"), e["count"]) for e in ends] == [(None, 270), ("HTTP 500", 30)]


def test_an_action_that_raises_makes_one_row_although_it_writes_its_error_at_every_attempt(harness_clock, monkeypatch):
    """With the logger on, as in a running node: the error lines of a real @action do not end the run."""
    from types import SimpleNamespace
    from unaiverse.agent import action
    monkeypatch.delitem(vars(log), "error", raising=False)  # Another test may have left its own there
    monkeypatch.setattr(log, "_Logger__instance", _Logger(name="test", log_dir="/tmp", active=set(), screen=set(),
                                                         no_color=True, file_enabled=False))
    machine = SimpleNamespace(agent=SimpleNamespace())
    call = SimpleNamespace(id=3, name="call")
    broken = True

    @action
    async def _call(self):
        if broken:
            raise RuntimeError("HTTP 500")
        log.error("a warning of an attempt that worked")
        return True

    async def _tick():
        inspector_events.add_action("action_start", machine, call, state="ready", to="asked", requester="system")
        done = await _call(None)
        inspector_events.add_action("action_end", machine, call, outcome="done" if done else "failed")
        harness_clock.next_cycle()

    inspector_events.start()
    for _ in range(4):
        asyncio.run(_tick())
    assert [(e["kind"], e.get("count")) for e in inspector_events.entries] == [
        ("action_start", None), ("log", None), ("log", None), ("action_end", 4)]

    # The error lines of an attempt that did not fail again stay
    broken = False
    asyncio.run(_tick())
    assert [e["kind"] for e in list(inspector_events.entries)[4:]] == ["action_start", "log", "action_end"]
    assert inspector_events.entries[5]["msg"] == "a warning of an attempt that worked"


def test_the_end_of_an_interaction_says_why_in_short(harness_clock):
    from types import SimpleNamespace
    from unaiverse.interaction import CompletionReason
    events = InspectorEvents()
    events.start()
    interaction = SimpleNamespace(is_system=lambda: False, uuid="u", action_name="process", requester="B",
                                  destination_state=None, volatile=False)
    for reason in (CompletionReason.TIMEOUT, CompletionReason.REJECTED, CompletionReason.DISCONNECTED,
                   CompletionReason.OK):
        events.add_interaction_end(interaction, reason)
    assert [e["reason"] for e in events.entries] == ["timeout", "refused", "peer_gone", "ok"]

    # A message that only carries data asks nothing: the manager closes it as a timeout and nothing failed
    interaction.action_name = None
    events.add_interaction_end(interaction, CompletionReason.TIMEOUT)
    assert len(events.entries) == 4


def test_a_processor_that_raises_gives_its_message_as_the_reason(harness_clock):
    """A asks "process" to B, whose processor raises: B's failed attempt carries the text of the exception."""
    def _broken(x):
        raise RuntimeError("HTTP 429")

    async def _scenario():
        sb = InProcSwitchboard()
        node_a, agent_a, conn_a = _agent("A-pub", "node-A", "A-world", sb)
        conn_b = InProcNodeConn("node-B", "B-pub", "B-world", sb)
        node_b, agent_b = build_real_agent_node("B-pub", proc=_broken, proc_inputs=["text"], proc_outputs=["text"],
                                                conn=conn_b, node_id="node-B", world_peer_id="B-world",
                                                role="public_agent")
        conn_a.register_peer("B-pub", node_id="node-B", role=ROLE_PUBLIC, pool=conn_a.IN_PUBLIC)
        await agent_a.add_agent("B-pub", agent_b.node_profile)
        conn_b.register_peer("A-pub", node_id="node-A", role=ROLE_PUBLIC, pool=conn_b.IN_PUBLIC)
        await agent_b.add_agent("A-pub", agent_a.node_profile)
        agent_a.behav.enable(False)
        agent_b.behav.enable(False)

        inspector_events.start()
        assert await agent_a.send(action_name="process", target="B-pub", data_samples={"proc_output_0": "hi"})
        for _ in range(8):
            await tick(node_a)
            await tick(node_b)

    asyncio.run(_scenario())
    reasons = [e.get("reason") for e in inspector_events.entries if e["kind"] == "action_end"]
    assert "HTTP 429" in reasons


def test_log_lines_from_another_thread_keep_ids_unique_while_statuses_take_them(harness_clock):
    """A ModuleWrapper logs from its worker thread while the event loop takes the entries for a status."""
    import threading
    events = InspectorEvents()
    events.start()

    def worker():
        for i in range(2000):
            events.on_log_record("USER", {"msg": str(i)})

    thread = threading.Thread(target=worker)
    thread.start()
    taken = []
    while thread.is_alive():
        taken.extend(events.take())
    thread.join()
    taken.extend(events.take())
    events.stop()

    ids = [e["id"] for e in taken]
    assert len(ids) > 0 and len(ids) == len(set(ids))
    assert len(ids) + events.dropped <= 2000


def test_the_errors_of_a_request_are_not_counted_on_the_one_of_another_peer(harness_clock):
    """Also when an idle attempt for the second peer comes before its first error."""
    from types import SimpleNamespace
    machine = SimpleNamespace(agent=SimpleNamespace())
    send = SimpleNamespace(id=3, name="send")
    events = InspectorEvents()
    events.start()

    for peer, reason in (("anna", "HTTP 500"), ("bob", None), ("bob", "HTTP 500")):
        events.add_action("action_start", machine, send, state="ready", to="next", requester=peer)
        if reason is not None:
            events.note_failure(reason)
        events.add_action("action_end", machine, send, outcome="failed")
    rows = [e.get("requester", e.get("reason")) for e in events.entries if e["kind"].startswith("action_")]
    assert rows == ["anna", "HTTP 500", "bob", None, "bob", "HTTP 500"]


def test_an_error_of_the_network_stays_while_an_action_fails_again(harness_clock):
    """The network runs in a task of its own: only the error lines of the action are left out."""
    from types import SimpleNamespace
    machine = SimpleNamespace(agent=SimpleNamespace())
    send = SimpleNamespace(id=3, name="send")
    events = InspectorEvents()
    events.start()

    async def _network():
        events.on_log_record("ERROR", {"msg": "a write to a peer failed"})

    async def _tick():
        network = asyncio.create_task(_network())
        events.add_action("action_start", machine, send, state="ready", to="next", requester="system")
        events.on_log_record("ERROR", {"msg": "the action failed"})
        await network  # The network task runs here, in the middle of the action
        events.note_failure("HTTP 500")
        events.add_action("action_end", machine, send, outcome="failed")

    for _ in range(3):
        asyncio.run(_tick())
    messages = [e["msg"] for e in events.entries if e["kind"] == "log"]
    assert messages.count("a write to a peer failed") == 3
    assert messages.count("the action failed") == 1
    assert [e["count"] for e in events.entries if e["kind"] == "action_end"] == [3]
