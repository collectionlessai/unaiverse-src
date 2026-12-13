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

from inproc_harness import InProcSwitchboard, InProcNodeConn, HarnessClock, build_real_agent_node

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

        assert len(sent) == 2
        own, status = sent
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
        assert status["behav_status"] == {"machine": "lone_wolf", "state": "ready", "action": None, "to": None,
                                          "step": -1}
        print("\nown status:", json.dumps({**own, "behav": own["behav"][:80] + "..."}))
        print("status:", json.dumps(status))

        # Nothing changed: the next round sends the normal status only
        await node.inspector.send_status()
        assert len(sent) == 3 and sent[2]["behav"] is None

    asyncio.run(_scenario())


def test_an_agent_in_a_world_shows_the_world_machine(harness_clock):
    async def _scenario():
        node, agent, sent = _inspected_agent(role="world_agent")
        await node.inspector.send_status()

        assert sent[0]["machine"] == "world"
        assert json.loads(sent[0]["behav"])["states"] == {"empty": agent.behav.states["empty"].to_dict()}
        assert sent[1]["behav_status"]["machine"] == "world"
        assert sent[1]["behav_status"]["state"] == "empty"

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

        status = Inspector.machine_status("lone_wolf", machine)
        assert status == {"machine": "lone_wolf", "state": "ready", "action": action.id, "to": "self_generated",
                          "step": action.system_interaction.get_step_idx()}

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

        assert samples[0][name]["data"] == "hello"
        assert samples[0][name]["t"] == stream.get_timestamp() == clock.get_cycle_time()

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

    asyncio.run(_scenario())


def test_a_new_inspect_on_sends_the_machine_again(harness_clock):
    async def _scenario():
        node, agent, sent = _inspected_agent()
        await node.inspector.send_status()
        node.inspector.activate(INSPECTOR_PEER)
        await node.inspector.send_status()

        assert [s.get("machine") for s in sent] == ["lone_wolf", None, "lone_wolf", None]
        assert sent[2]["behav"] is not None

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
