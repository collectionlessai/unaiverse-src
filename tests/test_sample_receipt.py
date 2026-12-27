"""The receipt of a stream sample, and the two hooks that tell what happens to a sample before it leaves.

A node created with ask_receipts=True asks for a receipt in each direct sample, except those of the streams that opted
out. The other node then answers each message with samples it accepted with one STREAM_SAMPLE_RECEIPT, which names the streams with the UUID and the tag of their
samples: on_sample_receipt runs on the sender. On its side, on_input_read tells that the processor took a sample, and
on_sample_copied that it got the UUID it leaves with, so that who wrote it can follow it from the input to the receipt.
"""
import pytest
import asyncio
import inproc_harness as harness
from PIL import Image
from unaiverse.agent import Agent
from unaiverse.clock import clock
from unaiverse.custom import Custom
from unaiverse.streams.streams import Stream
from unaiverse.modules.utils import HumanModule
from unaiverse.networking.p2p.messages import Msg
from unaiverse.networking.node.connpool import NodeConn


@pytest.fixture(autouse=True)
def _stepped_clock():
    """A clock past its first cycle, as in a running node; the clock of before comes back at the end."""
    saved = getattr(clock, "_Clock__instance", None)
    harness.install_clock().next_cycle()
    yield
    setattr(clock, "_Clock__instance", saved)


class _Watched(Agent):
    """An agent that writes down what its hooks are told."""

    def __init__(self, *args, **kwargs):
        """Starts with nothing seen."""
        super().__init__(*args, **kwargs)
        self.reads, self.copies, self.receipts = [], [], []

    def on_input_read(self, uuid, data_tag):
        """Writes down an input taken by the processor."""
        self.reads.append((uuid, data_tag))

    def on_sample_copied(self, from_uuid, from_tag, to_uuid, to_tag):
        """Writes down a copy."""
        self.copies.append(((from_uuid, from_tag), (to_uuid, to_tag)))

    async def on_sample_receipt(self, peer_id, receipt):
        """Writes down a receipt (async)."""
        self.receipts.append((peer_id, receipt))


class _Conn(harness.InProcNodeConn):
    """The in-process connection, which also keeps what left."""

    def __init__(self, *args, **kwargs):
        """Starts with nothing sent."""
        super().__init__(*args, **kwargs)
        self.sent = []

    async def send(self, peer_id, channel_trail, content_type, content=None):
        """Keeps the message, then sends it (async)."""
        self.sent.append((content_type, content))
        return await super().send(peer_id, channel_trail, content_type, content)


def _node(switchboard, name, proc, types, monkeypatch):
    """A node with a watched agent, on the given switchboard."""
    monkeypatch.setattr(harness, "Agent", _Watched)
    conn = _Conn(f"node-{name}", f"{name}-pub", f"{name}-world", switchboard)
    node, agent = harness.build_real_agent_node(f"{name}-pub", proc=proc, proc_inputs=list(types),
                                                proc_outputs=list(types), conn=conn, node_id=f"node-{name}",
                                                world_peer_id=f"{name}-world")
    if isinstance(proc, HumanModule):
        agent.node_profile.get_static_profile()["node_type"] = agent.HUMAN
    return node, agent


async def _person_and_agent(types, monkeypatch):
    """A person (A) and an agent that echoes (B), who know each other (async)."""
    switchboard = harness.InProcSwitchboard()
    node_a, agent_a = _node(switchboard, "A", HumanModule(), types, monkeypatch)
    node_b, agent_b = _node(switchboard, "B", lambda *data, first=False, last=False: tuple(data), types, monkeypatch)
    for node, other in ((node_a, node_b), (node_b, node_a)):
        peer_id = other.conn.local_peer_id_by_net[NodeConn.P2P_PUBLIC]
        node.conn.register_peer(peer_id, node_id=other.node_id, role=harness.ROLE_PUBLIC, pool=NodeConn.IN_PUBLIC)
        await node.agent.add_agent(peer_id, other.agent.node_profile)
        node.agent.behav.enable(False)
    return node_a, agent_a, node_b, agent_b


def _write(agent, *data):
    """The person writes to B: gives back the UUID and the tag of what was written."""
    agent.behav_lone_wolf.update_wildcard(Custom.PARTNER_WILDCARD, "B-pub")
    agent.behav_lone_wolf.apply_wildcards()
    uuid, tag = agent.prepare_stdin_if_human(public=True, peer_id="B-pub")
    agent.stdin.set(list(data), uuid=uuid, data_tag=tag, force=True)
    return uuid, agent.stdin.get_tag(uuid=uuid)


async def _ticks(count, *nodes):
    """Runs the nodes for some ticks (async)."""
    for _ in range(count):
        for node in nodes:
            await harness.tick(node)


def _sent(node, content_type):
    """The contents of the messages of a type that left a node, oldest first."""
    return [content for sent_type, content in node.conn.sent if sent_type == content_type]


def test_the_request_of_a_receipt_travels_with_the_sample():
    """A sample that asks for none keeps the shape it always had, as the ones of an older node."""
    asking = {"data": "hello", "data_uuid": "u", "data_tag": 1, "receipt": True}
    content = {"a": asking, "b": {"data": "hello", "data_uuid": "u", "data_tag": 1}}
    msg = Msg(sender="A-pub", content=content, content_type=Msg.STREAM_SAMPLE, channel="A-pub::dm:x")
    assert Msg.from_bytes(msg.to_bytes()).content == content


def test_a_message_can_be_followed_from_the_input_to_its_receipt(monkeypatch):
    """What the person wrote is read, copied under the UUID it leaves with, sent, and named by the receipt."""
    async def _go():
        """Writes one text to B (async)."""
        node_a, agent_a, node_b, _ = await _person_and_agent(["text"], monkeypatch)
        node_a.conn.asks_receipts = True
        written = _write(agent_a, "hello")
        await _ticks(4, node_a, node_b)

        assert agent_a.reads == [written]
        assert [source for source, _ in agent_a.copies] == [written]
        uuid, tag = agent_a.copies[0][1]
        (name, sample), = _sent(node_a, Msg.STREAM_SAMPLE)[0].items()
        assert (sample["data"], sample["data_uuid"], sample["data_tag"]) == ("hello", uuid, tag)
        assert agent_a.receipts == [("B-pub", {name: {"data_uuid": uuid, "data_tag": tag}})]
    asyncio.run(_go())


def test_a_text_with_a_picture_gets_one_receipt(monkeypatch):
    """The samples that travel in one message are named by one receipt."""
    async def _go():
        """Writes a text and a picture to B (async)."""
        node_a, agent_a, node_b, _ = await _person_and_agent(["text", "img"], monkeypatch)
        node_a.conn.asks_receipts = True
        _write(agent_a, "look", Image.new("RGB", (4, 4)))
        await _ticks(4, node_a, node_b)
        assert len(agent_a.receipts) == 1
        assert len(agent_a.receipts[0][1]) == 2
    asyncio.run(_go())


def test_no_receipt_for_who_did_not_ask_or_for_what_was_not_accepted(monkeypatch):
    """Without the request nothing is sent back; a sample that comes twice gets one receipt."""
    async def _go():
        """Writes to B, which gets the sample a second time (async)."""
        node_a, agent_a, node_b, _ = await _person_and_agent(["text"], monkeypatch)
        _write(agent_a, "hello")
        await _ticks(4, node_a, node_b)
        assert _sent(node_b, Msg.STREAM_SAMPLE_RECEIPT) == []

        node_a.conn.asks_receipts = True
        _write(agent_a, "again")
        await _ticks(4, node_a, node_b)
        sample = _sent(node_a, Msg.STREAM_SAMPLE)[-1]
        assert len(agent_a.receipts) == 1
        await node_a.conn.send("B-pub", "processor", Msg.STREAM_SAMPLE, sample)
        await _ticks(2, node_a, node_b)
        assert len(agent_a.receipts) == 1
    asyncio.run(_go())


def test_a_stream_can_opt_out_and_change_its_mind(monkeypatch):
    """The agent decides stream by stream, also for samples that travel in the same message."""
    async def _go():
        """Writes a text and a picture to B, first without a receipt for the picture (async)."""
        node_a, agent_a, node_b, _ = await _person_and_agent(["text", "img"], monkeypatch)
        node_a.conn.asks_receipts = True
        pictures = [stream for streams in agent_a.owned_streams.values() for stream in streams.values()
                    if stream.props.is_img()]
        for stream in pictures:
            stream.disable_receipts()
        _write(agent_a, "look", Image.new("RGB", (4, 4)))
        await _ticks(4, node_a, node_b)
        assert len(_sent(node_a, Msg.STREAM_SAMPLE)[-1]) == 2 and len(agent_a.receipts[-1][1]) == 1

        for stream in pictures:
            stream.enable_receipts()
        _write(agent_a, "again", Image.new("RGB", (4, 4)))
        await _ticks(4, node_a, node_b)
        assert len(agent_a.receipts) == 2 and len(agent_a.receipts[-1][1]) == 2
    asyncio.run(_go())


def test_a_pubsub_sample_asks_for_no_receipt(monkeypatch):
    """The owner of a pubsub stream does not hear from each of its subscribers."""
    async def _go():
        """A publishes a sample (async)."""
        node_a, agent_a, _, _ = await _person_and_agent(["text"], monkeypatch)
        node_a.conn.asks_receipts = True
        stream = Stream(name="news", pubsub=True, public=True)
        agent_a.add_stream(stream, owned=True)
        stream.set("x")
        published = []

        async def _publish(peer_id, channel, content_type, content=None):
            """Keeps what is published (async)."""
            published.append(content)
            return True
        monkeypatch.setattr(node_a.conn, "publish", _publish)
        await agent_a.send_stream_samples()
        assert [content["news"]["data"] for content in published] == ["x"]
        assert "receipt" not in published[0]["news"]
    asyncio.run(_go())


def test_a_stream_is_created_with_or_without_receipts():
    """They are on unless the stream says no."""
    assert Stream(name="chat").receipts and not Stream(name="video", data_type="img", receipts=False).receipts
