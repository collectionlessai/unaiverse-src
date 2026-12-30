"""The status that a real agent sends to its inspector ("v": 2).

The agent is a REAL Agent with the lone-wolf machine of public.json, wrapped in a Node shell by
``build_real_agent_node``. The conn records what the Inspector sends instead of delivering it.
"""

import asyncio
import json

import pytest

from unaiverse.clock import clock
from unaiverse.networking.p2p.messages import Msg
from unaiverse.networking.node.inspector import Inspector
from unaiverse.streams.dataprops import DataProps
from unaiverse.streams.streams import Stream, BufferedStream

from inproc_harness import InProcSwitchboard, InProcNodeConn, HarnessClock, build_real_agent_node, tick, ROLE_PUBLIC

pytestmark = pytest.mark.e2e

INSPECTOR_PEER = "inspector-peer"


@pytest.fixture
def harness_clock():
    saved = getattr(clock, "_Clock__instance", None)
    fc = HarnessClock()
    clock.set(fc)
    fc.next_cycle()
    yield fc
    setattr(clock, "_Clock__instance", saved)


def _echo(x):
    return x


def _inspected_agent(role: str = "public_agent"):
    """A real agent whose Inspector is active and whose conn records the statuses it sends."""
    conn = InProcNodeConn(node_id="node-A", public_peer_id="A-pub", world_peer_id="A-world",
                          switchboard=InProcSwitchboard())
    conn.public_peer_id = "A-pub"
    conn.world_peer_id = "A-world"
    node, agent = build_real_agent_node("A-pub", proc=_echo, proc_inputs=["text"], proc_outputs=["text"],
                                        conn=conn, node_id="node-A", world_peer_id="A-world", role=role)
    node.inspector = Inspector(node)
    node.inspector.activate(INSPECTOR_PEER)

    sent = []

    async def record(peer_id, channel_trail, content_type, content=None, **kwargs):
        if content_type == Msg.CONSOLE_AND_BEHAV_STATUS:
            sent.append(content)
        return True
    conn.send = record
    return node, agent, sent


def test_first_status_sends_the_lone_wolf_machine_with_ids_in_a_status_of_its_own(harness_clock):
    async def _scenario():
        node, agent, sent = _inspected_agent()
        await node.inspector.send_status()

        assert len(sent) == 3
        own, profiles, status = sent
        assert profiles["behav"] is None and profiles["all_agents_profiles"] == {}
        assert own["v"] == 2 and own["machine"] == "lone_wolf"
        assert own["t"] == clock.get_time()

        # The two "process" edges that leave "ready" carry two different ids
        behav = json.loads(own["behav"])
        ids = [edge["on"]["id"] for edge in behav["transitions"]["ready"]]
        assert len(ids) == 2 and ids[0] != ids[1]

        assert status["v"] == 2 and status["t"] == clock.get_time()
        assert status["paused"] is False and status["acks"] == []
        assert status["behav"] is None and status["all_agents_profiles"] is None
        assert "console" not in status  # The log entries of the timeline replace the old 20-line window
        assert status["behav_status"] == [{"machine": "lone_wolf", "state": "ready", "action": None, "name": None,
                                           "to": None, "step": -1}]
        print("\nown status:", json.dumps({**own, "behav": own["behav"][:80] + "..."}))
        print("status:", json.dumps(status))

        # Nothing changed: the next round sends the normal status only
        await node.inspector.send_status()
        assert len(sent) == 4 and sent[3]["behav"] is None

    asyncio.run(_scenario())


def test_an_agent_in_a_world_shows_both_machines(harness_clock):
    async def _scenario():
        node, agent, sent = _inspected_agent(role="world_agent")
        await node.inspector.send_status()

        # It serves the public network and its world at the same time, so both machines travel
        assert [own["machine"] for own in sent[:2]] == ["lone_wolf", "world"]
        assert json.loads(sent[1]["behav"])["states"] == {"empty": agent.behav.states["empty"].to_dict()}
        assert [(m["machine"], m["state"]) for m in sent[-1]["behav_status"]] == [("lone_wolf", "ready"),
                                                                                ("world", "empty")]

        # Its own streams exist in both contexts under the same names, and each one says its machine
        props = sent[-1]["known_streams_props"]
        assert props["A-pub::dm:processor-proc_output_0"]["machine"] == "lone_wolf"
        assert props["A-world::dm:processor-proc_output_0"]["machine"] == "world"
        assert props["A-pub::dm:processor-proc_output_0"]["processed"] is False

        # The props travel again when the processor reads a stream for the first time, and the answer stays true
        stream = agent.known_streams["A-pub::dm:processor_in"]["proc_input_0"]
        stream.set("hi")
        stream.get(requested_by="process")
        await node.inspector.send_status()
        assert sent[-1]["known_streams_props"]["A-pub::dm:processor_in-proc_input_0"]["processed"] is True
        stream.clear_all_data()
        await node.inspector.send_status()
        assert sent[-1]["known_streams_props"] is None

    asyncio.run(_scenario())


def test_the_status_names_the_edge_of_the_action_that_runs(harness_clock):
    """An action over several ticks: the machine sits in limbo and the status names the edge and its target."""
    async def _scenario():
        node, agent, sent = _inspected_agent()
        machine = agent.behav_lone_wolf
        action = machine.transitions["ready"]["self_generated"][0]

        # What act_transitions() leaves behind while an action waits for its next step
        machine.limbo_state = "ready"
        machine.state = None
        machine._HybridStateMachine__action = action
        machine._HybridStateMachine__cur_feasible_actions_status = {"selected_interaction": action.system_interaction}

        status = machine.get_status()
        assert status == {"state": "ready", "action": action.id, "name": "process", "to": "self_generated",
                          "step": action.system_interaction.get_step_idx()}

        # The other "process" that leaves "ready" has the same name and another id
        assert machine.transitions["ready"]["generated"][0].name == "process"
        assert machine.transitions["ready"]["generated"][0].id != status["action"]

    asyncio.run(_scenario())


def test_samples_carry_the_time_they_were_set(harness_clock):
    async def _scenario():
        node, agent, sent = _inspected_agent()
        samples = []

        async def record(peer_id, channel_trail, content_type, content=None, **kwargs):
            if content_type == Msg.STREAM_SAMPLE:
                samples.append(Msg.from_bytes(Msg(sender="A-pub", content=content, content_type=content_type,
                                                  channel="x").to_bytes()).content)
            return True
        node.conn.send = record

        name, stream = next(iter(agent.known_streams["A-pub::dm:processor"].items()))
        stream.set("hello")
        await node.inspector.send_samples()

        key = "A-pub::dm:processor-" + name
        assert samples[0][key]["data"] == "hello"
        assert samples[0][key]["t"] == stream.get_timestamp() == clock.get_cycle_time()

    asyncio.run(_scenario())


def _record_samples(conn) -> list:
    """Makes the conn record the samples sent to the inspector and deliver any other message as before."""
    samples = []
    deliver = conn.send

    async def record(peer_id, channel_trail, content_type, content=None, **kwargs):
        if peer_id != INSPECTOR_PEER:
            return await deliver(peer_id, channel_trail=channel_trail, content_type=content_type, content=content,
                                 **kwargs)
        samples.append({key: sample["data"] for key, sample in content.items()})
        return True
    conn.send = record
    return samples


def test_the_question_and_the_answer_of_a_chat_reach_the_inspector(harness_clock):
    """The data of a chat are stored under the uuid of their interaction. Those of the chat that ended before the
    inspector arrived stay out."""
    async def _scenario():
        sb = InProcSwitchboard()
        nodes, agents, conns = {}, {}, {}
        for peer in ("A", "B"):
            conns[peer] = InProcNodeConn(node_id="node-" + peer, public_peer_id=peer + "-pub",
                                         world_peer_id=peer + "-world", switchboard=sb)
            nodes[peer], agents[peer] = build_real_agent_node(
                peer + "-pub", proc=lambda x: "echo: " + x, proc_inputs=["text"], proc_outputs=["text"],
                conn=conns[peer], node_id="node-" + peer, world_peer_id=peer + "-world", role="public_agent")
            agents[peer].behav.enable(False)
        for peer, other in (("A", "B"), ("B", "A")):
            conns[peer].register_peer(other + "-pub", node_id="node-" + other, role=ROLE_PUBLIC,
                                      pool=conns[peer].IN_PUBLIC)
            await agents[peer].add_agent(other + "-pub", agents[other].node_profile)

        async def chat(text):
            assert await agents["A"].send(action_name="process", target="B-pub", data_samples={"proc_output_0": text})
            for _ in range(8):
                await tick(nodes["A"])
                await tick(nodes["B"])
                harness_clock.next_cycle()

        await chat("before")
        inspector = Inspector(nodes["B"])
        inspector.activate(INSPECTOR_PEER)
        samples = _record_samples(conns["B"])
        await chat("hi")
        await inspector.send_samples()

        assert samples == [{"B-pub::dm:processor-proc_output_0": "echo: hi"},
                           {"A-pub::dm:processor-proc_output_0": "hi"}]

        # Each sample travels once
        await inspector.send_samples()
        assert len(samples) == 2

        # The processor read the question. A temperature that arrives and that nobody processes is told apart
        question = agents["B"].known_streams["A-pub::dm:processor"]["proc_output_0"]
        temperature = Stream(props=DataProps(name="temperature", data_type="text", group="sensors"))
        temperature.enable()
        temperature.set("21.4")
        assert Inspector.read_by_processor(question) is True
        assert Inspector.read_by_processor(temperature) is False

    asyncio.run(_scenario())


def test_the_inspector_does_not_move_a_buffered_stream(harness_clock):
    async def _scenario():
        node, agent, sent = _inspected_agent()
        samples = _record_samples(node.conn)
        stream = BufferedStream(props=DataProps(name="queue", data_type="text"), is_queue=True)
        stream.enable()
        agent.known_streams = {"A-pub::dm:queue": {"queue": stream}}
        stream.set("first")
        harness_clock.next_cycle()
        stream.set("second")

        # The inspector shows the newest sample, and the agent still reads the queue from the first one
        await node.inspector.send_samples()
        assert samples == [{"A-pub::dm:queue-queue": "second"}]
        assert stream.get(requested_by="process") == "first"
        harness_clock.next_cycle()
        assert stream.get(requested_by="process") == "second"

    asyncio.run(_scenario())


def test_the_owner_sends_the_options_of_a_join(harness_clock):
    """The options go to the world with the offer of the agent, as the ones of run(join_world=...)."""
    async def _scenario():
        node, agent, sent = _inspected_agent()
        joins = []

        async def _join(**options):
            joins.append(options)
            return "W-pub"
        node.ask_to_join_world = _join

        arg = {"world": "gnekt/Company", "options": {"role_preference": "team_member"}}
        await node.inspector.handle_command("ask_to_join_world", arg, "c1")
        await node.inspector.handle_command("ask_to_join_world", {"world": "gnekt/Company"}, "c2")
        await node.inspector.handle_command("ask_to_join_world", "gnekt/Company", "c3")
        assert joins == [{"node_name": "gnekt/Company", "role_preference": "team_member"},
                         {"node_name": "gnekt/Company"}, {"node_name": "gnekt/Company"}]
        assert [ack["ok"] for ack in node.inspector.acks] == [True, True, True]

        # A wrong argument is refused and asks nothing
        for arg in ({"options": {}}, {"world": 3}, {"world": "gnekt/Company", "options": "team_member"}):
            await node.inspector.handle_command("ask_to_join_world", arg, "c4")
            assert node.inspector.acks[-1]["ok"] is False
        assert len(joins) == 3

    asyncio.run(_scenario())


def test_commands_are_answered_in_the_next_status(harness_clock):
    async def _scenario():
        node, agent, sent = _inspected_agent()
        await node.inspector.handle_command("pause", None, "c1")
        await node.inspector.handle_command("save", None, "c2")
        await node.inspector.handle_command("jump", None, "c3")
        await node.inspector.send_status()

        status = sent[-1]
        assert status["paused"] is True
        t = clock.get_time()
        assert status["acks"] == [
            {"id": "c1", "cmd": "pause", "ok": True, "error": None, "t": t},
            {"id": "c2", "cmd": "save", "ok": False, "error": "Missing inspector arguments!", "t": t},
            {"id": "c3", "cmd": "jump", "ok": False, "error": "Unknown inspector command: jump", "t": t},
        ]

        # An answer travels once
        await node.inspector.send_status()
        assert sent[-1]["acks"] == []

        # The processor is a plain function: save() does nothing and the answer says it
        await node.inspector.handle_command("save", "", "c4")
        await node.inspector.send_status()
        assert sent[-1]["acks"][0]["ok"] is False and "Nothing to save" in sent[-1]["acks"][0]["error"]

        # A path that cannot be written: the answer carries the error and the command does not raise
        def _save_fails(where):
            raise OSError("Read-only file system")
        agent.save = _save_fails
        await node.inspector.handle_command("save", "/read-only", "c5")
        await node.inspector.send_status()
        assert sent[-1]["acks"][0]["ok"] is False
        assert sent[-1]["acks"][0]["error"] == "Could not save: Read-only file system"

    asyncio.run(_scenario())


def test_a_new_inspect_on_sends_the_machine_again(harness_clock):
    async def _scenario():
        node, agent, sent = _inspected_agent()
        await node.inspector.send_status()
        node.inspector.activate(INSPECTOR_PEER)
        await node.inspector.send_status()

        assert [s.get("machine") for s in sent] == ["lone_wolf", None, None] * 2
        assert sent[3]["behav"] is not None

    asyncio.run(_scenario())


def test_the_kind_of_the_processor_comes_from_the_views_of_its_streams():
    """The kind says what the agent does ("risponde a", "classifica"): a declared view wins over the data type."""
    from unaiverse.streams.dataprops import StreamType
    text, img, file = StreamType(data_type="text"), StreamType(data_type="img"), StreamType(data_type="file")
    audio = StreamType(data_type="file", view="audio")
    classes = StreamType(data_type="tensor", tensor_shape=(1, 2), tensor_dtype="torch.float32",
                         tensor_labels=["no", "yes"])
    assert Inspector.processor_kind([text], [text]) == "chat"
    assert Inspector.processor_kind([text], [classes]) == "classifier"
    assert Inspector.processor_kind([text, img], [img]) == "image"
    assert Inspector.processor_kind([img, text], [text, img]) == "vision"
    assert Inspector.processor_kind([text], [audio]) == "speech"
    assert Inspector.processor_kind([StreamType(data_type="file", view="audio")], [text]) == "transcribe"
    scores = StreamType(data_type="tensor", tensor_shape=(1, 3), tensor_dtype="torch.float32")
    assert Inspector.processor_kind([file], [scores]) == "tensor"

    # A file that declares nothing can be anything: a text out of it stays a chat
    assert Inspector.processor_kind([file], [text]) == "chat"


def test_in_the_browser_psutil_is_empty_and_the_status_has_no_cpu_nor_memory(harness_clock, monkeypatch):
    """Pyodide.js of the SDK puts an empty module in place of psutil: the inspector must work without it."""
    import types
    from unaiverse.networking.node import inspector as inspector_module
    monkeypatch.setattr(inspector_module, "psutil", types.ModuleType("psutil"))

    async def _scenario():
        node, agent, sent = _inspected_agent()
        assert node.inspector.process is None
        await node.inspector.send_status()
        resources = sent[-1]["resources"]
        assert resources["cpu_percent"] is None and resources["rss_mb"] is None
        assert resources["sys_mem_used_gb"] is None

    asyncio.run(_scenario())
