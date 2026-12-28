"""One agent, two classes: its own on the public side, the one of the world on the private side.

Joining a world does not replace the agent of the node. The agent takes the class of its role in the world (WAgent, made
from the received files), and wears its own again on the public side and when it leaves. Of its attributes, only the ones
it had before joining stay.
"""
import pytest
import asyncio
import test_sample_receipt
import inproc_harness as harness
from unaiverse.clock import clock
from unaiverse.stats import Stats
from unaiverse.agent import Agent, action
from unaiverse.hsm import HybridStateMachine
from unaiverse.streams.streams import Stream
from unaiverse.streams.dataprops import DataProps
from unaiverse.networking.p2p.messages import Msg
from unaiverse.interaction import CompletionReason
from unaiverse.networking.session.session import SessionEvent
from unaiverse.networking.session import SessionEventType, SessionRole
from test_sample_receipt import _person_and_agent, _sent, _ticks, _write

# The two roles of the world: they change all they can of what the agent receives, computes and sends
_FILES = {f"{role}.py": f'''
from unaiverse.agent import Agent, action
class WAgent(Agent):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.of_the_world = "{role}"
        self.contacts = ["set by the world"]
        self.floor = getattr(self, "floor", 0)
        self._status = 1
        self.__secret = 1
        self.peers = []
{extra}
    def is_{role}(self):
        return super().get_name() is not None
    def get_stream_sample(self, net_hash, sample_dict):
        for sample in sample_dict.values():
            sample["data"] = "changed on arrival"
        return super().get_stream_sample(net_hash, sample_dict)
    def hook_proc_tweak_outputs(self, outputs):
        return ("changed by the processor",)
    def hook_before_sending_sample(self, *args):
        return "changed on leaving"
    async def add_agent(self, peer_id, *args, **kwargs):
        self.peers.append(peer_id)
        return await super().add_agent(peer_id, *args, **kwargs)
    async def remove_agent(self, peer_id):
        self.peers.append(peer_id + " left")
        await super().remove_agent(peer_id)
    async def on_sample_receipt(self, peer_id, receipt):
        self.peers.append(peer_id + " wrote")
    async def on_send_event(self, peer_id, event):
        self.peers.append(peer_id + " got it")
    def prepare_stdin_if_human(self, public, peer_id):
        self.peers.append(peer_id + " is written to")
        return super().prepare_stdin_if_human(public, peer_id)
    async def on_tick(self):
        self.of_the_world += "."
    def callback(self):
        return "the one of the world"
''' for role, extra in (("guest", "        self.only_guest = 1"), ("keeper", ""))}


class _Mine(Agent):
    """An agent that cannot be created without its contacts, and that counts what it processes."""

    def __init__(self, contacts, **kwargs):
        """Keeps the contacts."""
        super().__init__(**kwargs)
        self.contacts, self._processed = contacts, 0

    @action(needs=("stdin",))
    async def process(self, interaction=None) -> bool:
        """Counts, then does the standard action (async)."""
        self._processed += 1
        return await super().process(interaction)


@pytest.fixture(autouse=True)
def _stepped_clock():
    """A clock past its first cycle, as in a running node; the clock of before comes back at the end."""
    saved = getattr(clock, "_Clock__instance", None)
    harness.install_clock().next_cycle()
    yield
    setattr(clock, "_Clock__instance", saved)


def _ready(node, monkeypatch):
    """The parts of a node that a join, a leave and the events of the Sessions use."""
    node.memory_finder, node.relay_reservation_expiry, node.keep_in_touch, node._dial_refusals = None, None, False, {}
    monkeypatch.setattr(node, "get_world_peer_id", lambda: "A-world")
    return node, node.agent


def _node(cls, monkeypatch):
    """A node with an agent of the given class."""
    monkeypatch.setattr(harness, "Agent", Agent if cls is Agent else (lambda **kwargs: cls(["a peer"], **kwargs)))
    conn = harness.InProcNodeConn("node-A", "A-pub", "A-world", harness.InProcSwitchboard())
    node, _ = harness.build_real_agent_node("A-pub", proc=lambda text: text, proc_inputs=["text"],
                                            proc_outputs=["text"], conn=conn, node_id="node-A",
                                            world_peer_id="A-world")
    return _ready(node, monkeypatch)


def _join(node, role="guest", with_behavior=True, files=_FILES, stats_class=None):
    """The agent part of a join, or of a change of role in the world."""
    machine = HybridStateMachine(Agent(proc=None))
    machine.add_state("idle", blocking=True)
    machine.add_transit("idle", "idle", action="nop")
    machine.set_role(role)
    node.world_agent_files = files
    node.world_role_fsms = {name: str(machine) if with_behavior else "" for name in ("guest", "keeper")}
    roles = Agent.build_augmented_roles_dictionaries(("guest", "keeper"))[1]
    node._Node__set_agent_role(roles[f"world_agent~{role}"], world_peer_id="host", stats_class=stats_class)


def _event(event_type, peer_id, profiles):
    """An event of the Session of a peer that opened it."""
    return SessionEvent(type=event_type, session_id="00" * 8, peer_id=peer_id, role=SessionRole.RESPONDER,
                        p2p_name="p2p_world" if peer_id == "prv" else "p2p_public",
                        data={name: profile.get_all_profile() for name, profile in profiles.items()})


def _leave(node):
    """The agent part of leaving the world."""
    asyncio.run(node._Node__leave_world_agent_part("host"))


@pytest.mark.parametrize("cls", [Agent, _Mine])
@pytest.mark.parametrize("with_behavior", [True, False])
def test_the_agent_is_always_the_same_object(monkeypatch, cls, with_behavior):
    """Whoever refers to it, in a world and out of it, with the attributes that were added to it from outside too."""
    node, agent = _node(cls, monkeypatch)
    agent.added = ["from outside"]
    machine = agent.behav_lone_wolf
    for _ in range(3):
        _join(node, with_behavior=with_behavior)
        assert node.agent is node.hosted is agent.im.agent is agent.proc.agent is agent.behav.agent is agent
        assert isinstance(agent, cls) and agent.is_guest() and agent.in_world()
        assert agent.of_the_world == "guest" and agent.added == ["from outside"]
        _leave(node)
        assert node.agent is node.hosted is agent.im.agent is agent.proc.agent is agent.behav.agent is agent
        assert type(agent) is cls and not agent.in_world() and agent.behav_lone_wolf is machine


def test_only_what_it_had_before_joining_stays(monkeypatch):
    """With the value of now: what the world added goes away, whatever its name."""
    node, mine = _node(_Mine, monkeypatch)
    before = set(vars(mine))
    mine._processed = 7
    _join(node)
    assert mine.contacts == ["a peer"]  # What the constructor of the role gives is not for an attribute it finds
    mine.contacts.append("met in the world")
    mine.added_later, mine._added_later = 1, [1]
    _leave(node)
    assert set(vars(mine)) == before
    assert mine.contacts == ["a peer", "met in the world"] and mine._processed == 7
    assert mine.world_profile is None and mine.world_role_fsms is None and mine._engaged_agents == set()


def test_what_the_world_counted_does_not_reach_the_next_one(monkeypatch):
    """The statistics start empty after a world, and its machine is gone."""
    class _WStats(Stats):
        """The statistics of a world."""

    for stats_class in (None, _WStats):
        node, agent = _node(Agent, monkeypatch)
        _join(node, stats_class=stats_class)
        assert type(agent.stats) is (stats_class or Stats)
        agent.stats.store_stat("state", "in the world", group_key="A-world", timestamp=1)
        assert agent.stats.get_payload_for_world(clear_buffer=False) != []
        _leave(node)
        assert type(agent.stats) is Stats and agent.stats.get_payload_for_world(clear_buffer=False) == []
        assert list(agent.behav.states) == ["empty"] and agent.behav.get_wildcards()["<world>"] == "<world>"


def test_a_change_of_role(monkeypatch):
    """The new role finds the old value of the names that it has too, and nothing of the others."""
    node, mine = _node(_Mine, monkeypatch)
    _join(node)
    stats, mine.floor = mine.stats, 3
    _join(node, "keeper")
    assert mine.is_keeper() and not hasattr(mine, "is_guest") and mine.stats is stats
    assert mine.floor == 3 and not hasattr(mine, "only_guest")
    assert mine.contacts == ["a peer"]
    with mine.side(public=True):
        _join(node, "guest")
        assert type(mine) is _Mine  # Asked by a public action, which goes on with its own methods
    assert mine.is_guest()
    _leave(node)
    assert type(mine) is _Mine and not hasattr(mine, "floor")


def test_what_is_set_on_the_agent_in_the_world_stays_until_it_leaves(monkeypatch):
    """The robot button of the browser sets is_human on the agent: a change of role must not turn it off."""
    node, agent = _node(Agent, monkeypatch)
    _join(node)
    agent.is_human = lambda: "set by hand"
    _join(node, role="keeper")
    assert agent.is_human() == "set by hand"
    _leave(node)
    assert "is_human" not in vars(agent)


def test_a_role_that_cannot_be_created_leaves_the_agent_as_it_was(monkeypatch):
    """The constructor of the role fails, at the join or at a change of role."""
    broken = "from unaiverse.agent import Agent\nclass WAgent(Agent):\n    def __init__(self, *args, **kwargs):\n" \
             "        self.half, self.contacts = 1, None\n        raise ValueError('broken')\n"
    node, mine = _node(_Mine, monkeypatch)
    before = dict(vars(mine))
    with pytest.raises(ValueError, match="broken"):
        _join(node, files={"guest.py": broken})
    assert type(mine) is _Mine and vars(mine) == before

    _join(node)
    before = dict(vars(mine))
    with pytest.raises(ValueError, match="broken"):
        _join(node, "keeper", files={"keeper.py": broken})
    assert mine.is_guest() and vars(mine) == before
    _leave(node)
    assert type(mine) is _Mine and not hasattr(mine, "floor")


@pytest.mark.parametrize("cls", [Agent, _Mine])
def test_a_world_does_not_change_the_public_answers(monkeypatch, cls):
    """A person writes to an agent before, inside and after a world that changes all it can."""
    monkeypatch.setattr(test_sample_receipt, "_Watched",
                        cls if cls is Agent else (lambda *args, **kwargs: cls([], *args, **kwargs)))

    async def _go():
        """Gives back the three answers (async)."""
        person, agent_of_person, node, agent = await _person_and_agent(["text"], monkeypatch)
        _ready(node, monkeypatch)

        async def _ask():
            """The person writes, and the agent answers with its own action (async)."""
            processed = getattr(agent, "_processed", 0)
            _write(agent_of_person, "hello")
            await _ticks(4, person, node)
            assert cls is Agent or agent._processed > processed

        await _ask()
        _join(node)
        await _ask()
        assert agent.of_the_world.startswith("guest.")  # The world acted meanwhile
        await node._Node__leave_world_agent_part("host")
        await _ask()
        return [sample["data"] for content in _sent(node, Msg.STREAM_SAMPLE) for sample in content.values()]
    assert asyncio.run(_go()) == ["hello"] * 3


def test_the_world_changes_the_private_side(monkeypatch):
    """The methods of the world run there, and the ones of the user's class where the world has none."""
    node, mine = _node(_Mine, monkeypatch)
    _join(node)
    assert mine.hook_before_sending_sample("data", 0, "net:hash", "name", None) == "changed on leaving"
    with mine.side(public=True):
        assert type(mine) is _Mine
        assert mine.hook_before_sending_sample("data", 0, "net:hash", "name", None) == "data"
        with mine.side(public=False):
            assert mine.is_guest()
        assert type(mine) is _Mine
    assert mine.is_guest()
    assert type(mine).process is _Mine.process


def test_the_world_does_not_change_what_is_broadcast_in_public(monkeypatch):
    """The samples of a stream that whoever subscribed receives."""
    node, agent = _node(Agent, monkeypatch)
    _join(node)
    published = {}

    async def publish(peer_id, channel, content_type, content):
        """Notes what is published (async)."""
        published[peer_id] = next(iter(content.values()))["data"]
        return True
    monkeypatch.setattr(node.conn, "publish", publish)
    for peer_id, public in (("A-pub", True), ("A-world", False)):
        props = DataProps(name="news", group="news", data_type="text", pubsub=True, public=public)
        stream = Stream(props=props)
        stream.set("hello", uuid=None)
        agent.owned_streams[f"{peer_id}::ps:news"] = {"news": stream}
    asyncio.run(agent.send_stream_samples())
    assert published == {"A-pub": "hello", "A-world": "changed on leaving"}


def test_what_happens_in_public_is_not_told_to_the_world(monkeypatch):
    """What the node does for a peer runs the methods of the agent for the network of that peer."""
    node, agent = _node(Agent, monkeypatch)
    _join(node)

    async def enrolled(profile, peer_id):
        """The peer that got in touch by itself (async)."""
        await node._dispatch_session_event(_event(SessionEventType.ESTABLISHED, peer_id, {"profile_b": profile}))

    async def back(profile, peer_id):
        """The peer that comes back after it was removed (async)."""
        agent.all_agents.pop(peer_id)
        await node._dispatch_session_event(_event(SessionEventType.RESUMED, peer_id, {"profile": profile}))

    async def _go():
        """A peer of each network comes, is written to, reads, writes and goes (async)."""
        for peer_id, role, pool in (("pub", Agent.ROLE_PUBLIC, node.conn.OUT_PUBLIC),
                                    ("prv", Agent.ROLE_WORLD_AGENT, node.conn.IN_WORLD_AGENTS)):
            node.conn.register_peer(peer_id, "node-B", role=role, pool=pool)
            for enter in (node._Node__join_agent, enrolled, back):
                await enter(node.profile, peer_id)
            node._Node__keyboard_to_stdin(peer_id == "pub", peer_id, text="hello")
            await node._Node__handle_send_event({"type": "written", "peer_id": peer_id, "seq": 1})
            msg = Msg(sender=peer_id, content_type=Msg.STREAM_SAMPLE_RECEIPT, content={}, channel="x::dm:y-z",
                      piggyback="node-B0")
            await node._agent_op_for_message(msg, lambda: node.agent.on_sample_receipt(msg.sender, msg.content))
            await node.purge(peer_id)
    asyncio.run(_go())
    assert agent.peers == ["prv"] * 3 + ["prv is written to", "prv got it", "prv wrote", "prv left"]


def test_the_callback_of_a_public_request_is_the_one_of_the_agent(monkeypatch):
    """When a request ends, the side is the one of the peer it was about."""
    from unaiverse.interaction import Interaction
    called = []

    class _WithCallback(_Mine):
        """An agent with a callback."""

        async def ended(self, interaction=None):
            """Notes the class it runs with (async)."""
            called.append(type(self) is _WithCallback)

    node, mine = _node(_WithCallback, monkeypatch)
    _join(node)
    mine.public_agents["pub-peer"] = mine.all_agents["pub-peer"] = node.profile
    for requester, target in (("pub-peer", None), ("A-pub", "pub-peer"), ("host", None)):
        interaction = Interaction(action_name="process", requester=requester, target=target, callback="ended")
        asyncio.run(mine.im.complete(interaction, CompletionReason.OK))
    assert called == [True, True, False]
