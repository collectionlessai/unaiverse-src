"""An agent of the user's own class comes back when it leaves a world.

Joining a world replaces the agent of the node with one of the world (a WAgent made from the received files). Leaving it
puts the agent of the user back: its attributes, its methods, and its public behavior running on it. A standard agent
has nothing of its own to keep, so the node does not hold it: a new one takes its place.
"""
import pytest
import asyncio
import inproc_harness as harness
from unaiverse.clock import clock
from unaiverse.agent import Agent, action
from unaiverse.hsm import HybridStateMachine
from unaiverse.networking.node.node import Node
from unaiverse.interaction import Interaction

_ROLES = ("guest", "keeper")
_FILES = {f"{role}.py": "from unaiverse.agent import Agent\n"
                        "class WAgent(Agent):\n"
                        "    def __init__(self, *args, **kwargs):\n"
                        "        super().__init__(*args, **kwargs)\n"
                        "        self.of_the_world = True\n" for role in _ROLES}


@pytest.fixture(autouse=True)
def _stepped_clock():
    """A clock past its first cycle, as in a running node; the clock of before comes back at the end."""
    saved = getattr(clock, "_Clock__instance", None)
    harness.install_clock().next_cycle()
    yield
    setattr(clock, "_Clock__instance", saved)


class _Mine(Agent):
    """An agent that cannot be created without its contacts, and that counts what it processes."""

    def __init__(self, contacts, **kwargs):
        """Keeps the contacts."""
        super().__init__(**kwargs)
        self.contacts, self.processed = contacts, 0

    @action(needs=("stdin",))
    async def process(self, interaction: Interaction | None = None) -> bool:
        """Counts, in place of the standard action (async)."""
        self.processed += len(self.contacts)
        return True


def _node(cls, monkeypatch):
    """A node with an agent of the given class: the constructor of Node keeps it, here it is done by hand."""
    build = Agent if cls is Agent else (lambda **kwargs: cls(["a peer"], **kwargs))
    monkeypatch.setattr(harness, "Agent", build)
    conn = harness.InProcNodeConn("node-A", "A-pub", "A-world", harness.InProcSwitchboard())
    node, agent = harness.build_real_agent_node("A-pub", proc=lambda text: text, proc_inputs=["text"],
                                                proc_outputs=["text"], conn=conn, node_id="node-A",
                                                world_peer_id="A-world")
    node._custom_agent = None if cls is Agent else agent
    node.memory_finder = None
    monkeypatch.setattr(node, "get_world_peer_id", lambda: "A-world")
    return node, agent


def _join(node, role="guest", with_behavior=True, changing_role=False):
    """The agent part of a join, or of a change of role in the world."""
    machine = HybridStateMachine(Agent(proc=None))
    machine.add_state("idle")
    machine.set_role(role)
    node.world_agent_files = _FILES
    node.world_role_fsms = {name: str(machine) if with_behavior else "" for name in _ROLES}
    roles = Agent.build_augmented_roles_dictionaries(_ROLES)[1]
    node._Node__replace_agent_instance_by_role(roles[f"world_agent~{role}"], world_peer_id="host",
                                               changing_an_existing_role_in_world=changing_role)
    assert type(node.agent).__name__ == "WAgent" and node.agent.of_the_world and node.agent.in_world()


def _leave(node):
    """The agent part of leaving the world."""
    asyncio.run(node._Node__leave_world_agent_part("host"))
    assert not node.agent.in_world() and not hasattr(node.agent, "of_the_world")
    assert node.agent is node.hosted and node.agent is node.agent.im.agent and node.agent is node.agent.proc.agent
    assert node.agent.world_profile is None and node.agent.world_role_fsms is None


def _run_public_process(node):
    """Runs the process action of the public behavior."""
    process = next(act for targets in node.agent.behav_lone_wolf.transitions.values()
                   for actions in targets.values() for act in actions if act.name == "process")
    asyncio.run(process._Action__fcn(interaction=None))


@pytest.mark.parametrize("with_behavior", [True, False])
def test_the_agent_of_the_user_comes_back_every_time(monkeypatch, with_behavior):
    """Its attributes and methods are there again, also when the role in the world had no behavior."""
    node, mine = _node(_Mine, monkeypatch)
    for times in (1, 2, 3):
        _join(node, with_behavior=with_behavior)
        mine.contacts.append("a peer met meanwhile")
        _leave(node)
        assert node.agent is mine and len(mine.contacts) == 1 + times
        assert mine.behav.agent is mine and mine.behav_lone_wolf.agent is mine
        processed = mine.processed
        _run_public_process(node)
        assert mine.processed == processed + 1 + times


def test_it_comes_back_after_a_change_of_role_in_the_world(monkeypatch):
    """The world replaces its own agent then: the one to put back is still the one of the user."""
    node, mine = _node(_Mine, monkeypatch)
    _join(node, "guest")
    first = node.agent
    _join(node, "keeper", changing_role=True)
    assert node.agent is not first
    _leave(node)
    assert node.agent is mine


def test_what_the_agent_learned_in_the_world_comes_back_with_it(monkeypatch):
    """The standard attributes are the ones of the moment it leaves, not the ones of before joining."""
    node, mine = _node(_Mine, monkeypatch)
    _join(node)
    node.agent.last_sent_interaction = "set in the world"
    node.agent.all_agents = {"met in the world": "profile"}
    _leave(node)
    assert mine.last_sent_interaction == "set in the world" and "met in the world" in mine.all_agents


def test_a_standard_agent_is_not_kept(monkeypatch):
    """A new one takes its place, as it always did."""
    node, standard = _node(Agent, monkeypatch)
    _join(node)
    _leave(node)
    assert type(node.agent) is Agent and node.agent is not standard


def test_the_node_keeps_only_an_agent_of_another_class(monkeypatch):
    """The constructor of Node says which agent is kept: here it stops right after that."""
    def _stop(*args, **kwargs):
        """The first thing the constructor does next."""
        raise InterruptedError

    monkeypatch.setattr(clock, "create", _stop)
    for agent, is_kept in ((Agent(proc=None), False), (_Mine([], proc=None), True)):
        node = Node.__new__(Node)
        with pytest.raises(InterruptedError):
            node.__init__(agent, node_name="A")
        assert (node._custom_agent is agent) == is_kept
