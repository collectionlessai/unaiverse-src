"""The interactive mode over a stand-in for the node: /join and /leave, and what happens when a link starts, ends or never
comes."""
import queue
import types
import asyncio
import pytest
from unaiverse.networking.node import interactive
from unaiverse.networking.node.interactive import InteractiveMode
from unaiverse.networking.session.session import PeerRelation

NODES = [("jolly-mayer", "Mario", "human", True), ("jolly-mayer", "SuperMario", "agent", True),
         ("stefano", "Mario2", "agent", True), ("stefano", "Agora", "world", True), ("stefano", "Luigi", "agent", False),
         ("stefano", "Me", "human", True), ("anna", "mario", "agent", True)]


class _Profile:
    """The profile of a peer, as build_unaid reads it."""

    def __init__(self, owner: str, name: str) -> None:
        self.static = {"nickname": owner, "node_name": name}

    def get_static_profile(self) -> dict:
        return self.static


class _Node:
    """What the mode use of a node. The root server answers as the real one: a text in the name or description."""

    def __init__(self) -> None:
        self.node_id, self.unaiverse_key = "id-Me", "key"
        self.rejoining_time = self.in_touch_time = -1.
        self.keep_rejoining = self.keep_in_touch = True
        self.joining_world_info = {}
        self.calls, self.relations, self.in_world, self.refuses = [], {}, False, False
        behav = types.SimpleNamespace(update_wildcard=lambda key, value, apply: self.calls.append(("partner", value)))
        self.agent = types.SimpleNamespace(all_agents={}, public_agents={}, world_profile=None,
                                           in_world=lambda: self.in_world, behav_lone_wolf=behav)
        self.conn = types.SimpleNamespace(
            get_world_node_peer_id=lambda: None,
            relation_of=lambda peer_id: self.relations.get(peer_id, PeerRelation.NONE))

    def _Node__root(self, api: str, payload: dict) -> list[dict]:
        text = payload["message"].strip().lower()
        return [{"node_id": f"id-{name}", "node_name": name, "owner_handle": owner, "node_type": node_type,
                 "is_alive": alive, "description": "friend of Luigi"} for owner, name, node_type, alive in NODES
                if (text in name.lower() or text in "friend of luigi") and payload["nickname"] in (None, owner)]

    async def ask_to_join_world(self, node_id: str) -> str | None:
        self.calls.append(("world", node_id))
        return self._dial(node_id)

    async def ask_to_get_in_touch(self, node_id: str) -> str | None:
        self.calls.append(("agent", node_id))
        return self._dial(node_id)

    def _dial(self, node_id: str) -> str | None:
        if self.refuses:
            return None
        self.relations[f"peer-{node_id}"] = PeerRelation.PENDING
        return f"peer-{node_id}"

    async def leave_world(self) -> None:
        self.calls.append(("leave world",))
        self.in_world = False

    async def leave(self, peer_id: str) -> None:
        self.calls.append(("leave", peer_id))
        self.agent.all_agents.pop(peer_id, None)


@pytest.fixture
def screen(monkeypatch):
    """The lines shown to the person."""
    lines = []
    monkeypatch.setattr(interactive, "log", types.SimpleNamespace(user=lines.append, error=lines.append))
    monkeypatch.setattr(interactive, "_ENDED_AFTER", 0.)
    monkeypatch.setattr(InteractiveMode, "_open_camera", lambda self: None)
    return lines


@pytest.fixture
def mode(screen):
    return InteractiveMode(_Node(), None, False, None)


def _type(mode: InteractiveMode, msg: str) -> None:
    asyncio.run(mode._handle(msg, None))


def _connect(mode: InteractiveMode, peer_id: str, owner: str = "anna", name: str = "mario") -> None:
    """The Session with the peer is established and the agent took it."""
    mode.node.relations[peer_id] = PeerRelation.UP
    mode.node.agent.all_agents[peer_id] = _Profile(owner, name)
    assert (mode._follow_link() or mode.connected)


def test_join_then_talk(mode, screen, monkeypatch):
    _type(mode, "/join mario2")
    assert mode.node.calls == [("agent", "id-Mario2")]
    assert (mode._follow_link() or not mode.connected) and mode.peer_id == "peer-id-Mario2"
    _connect(mode, "peer-id-Mario2", "stefano", "Mario2")
    assert ("partner", "peer-id-Mario2") in mode.node.calls and "Connected to stefano/Mario2" in screen[-1]
    sent = []
    monkeypatch.setattr(mode, "_to_stdin", lambda **what: sent.append(what["text"]))
    _type(mode, "hello")
    assert sent == ["hello"]


def test_join_a_name_that_many_have_shows_them(mode, screen):
    _type(mode, "/join mario")
    assert mode.node.calls == [] and len(mode.listed) == 2
    _type(mode, "/join 2")
    assert mode.node.calls == [("agent", "id-Mario")]


def test_join_a_name_with_its_owner(mode):
    _type(mode, "/join anna/mario")
    assert mode.node.calls == [("agent", "id-mario")]


def test_join_somebody_who_is_off(mode, screen):
    _type(mode, "/join Luigi")
    assert mode.node.calls == [] and "No visible node called 'Luigi' is online" in screen[-1]


@pytest.mark.parametrize("name", ["/join carla/Shy", "/join shy"])
def test_join_a_hidden_node_that_called_while_talking_with_another(mode, name):
    mode.called_by("p")
    _connect(mode, "p")
    mode.node.agent.public_agents = {"p": _Profile("anna", "mario"), "q": _Profile("carla", "Shy")}
    mode.called_by("q")
    _type(mode, name)
    assert mode.node.calls[1:] == [("leave", "p")] and mode.peer_id == "q" and not mode.is_world
    _connect(mode, "q", "carla", "Shy")
    assert mode.connected and mode.node.calls[-1] == ("partner", "q")


@pytest.mark.parametrize("typed, sent", [("/leav", False), ("/", False), ("/help me", False), ("/send", False),
                                         ("/usr/bin is a folder", True), ("/shrug I do not know", True)])
def test_a_mistyped_command_is_not_a_message(mode, screen, monkeypatch, typed, sent):
    mode.called_by("p")
    _connect(mode, "p")
    messages = []
    monkeypatch.setattr(mode, "_to_stdin", lambda **what: messages.append(what["text"]))
    _type(mode, typed)
    assert messages == ([typed] if sent else [])
    assert ("Not a valid command" in screen[-1]) is not sent


@pytest.mark.parametrize("typed", ["/exit", "/EXIT ", "exit()", "quit()"])
def test_the_keyboard_is_not_read_again_after_the_exit(mode, monkeypatch, typed):
    lines = [typed]
    monkeypatch.setattr("prompt_toolkit.prompt", lambda _: lines.pop(0))  # A second prompt has nothing to give
    monkeypatch.setattr(interactive.sys, "gettrace", lambda: None)
    for name in ("DEBUGPY_RUNNING", "PYCHARM_HOSTED"):
        monkeypatch.delenv(name, raising=False)
    mode._typed = queue.Queue()
    mode._read_keyboard(None)
    assert mode._typed.get_nowait()[0] == typed and lines == []


def test_join_leaves_the_current_one_and_stops_the_rejoin(mode):
    mode.called_by("p")
    _connect(mode, "p")
    _type(mode, "/join Agora")
    node = mode.node
    assert node.calls[1:] == [("leave", "p"), ("world", "id-Agora")]
    assert mode.peer_id == "peer-id-Agora" and mode.is_world
    assert not node.keep_rejoining and not mode.connected
    node.in_world, node.agent.world_profile = True, _Profile("stefano", "Agora")
    assert (mode._follow_link() or mode.connected)
    _type(mode, "/leave")
    assert node.calls[-1] == ("leave world",) and mode.peer_id is None


def test_a_call_starts_the_chat_and_its_end_goes_back_to_waiting(mode, screen):
    _type(mode, "hello")
    assert "Not connected" in screen[-1]
    mode.called_by("p")
    mode.called_by("q")  # Already talking with somebody
    _connect(mode, "p")
    mode.node.agent.all_agents.clear()
    mode.node.relations.clear()
    mode._follow_link()
    mode._follow_link()
    assert "link ended with anna/mario" in screen[-1]
    assert mode.peer_id is None and not mode.connected


def test_a_join_that_does_not_succeed_goes_back_to_waiting(mode, screen):
    _type(mode, "/join Agora")
    mode.node.relations.clear()
    mode._follow_link()
    mode._follow_link()
    assert "Could not connect to stefano/Agora" in screen[-1] and mode.peer_id is None
    mode.node.refuses = True
    _type(mode, "/join Agora")
    assert "Could not connect" in screen[-1] and mode.peer_id is None


def test_a_world_given_at_the_start_is_joined_again(screen):
    mode = InteractiveMode(_Node(), "w", True, None)
    mode.node.rejoining_time = 0.
    for _ in range(3):
        mode._follow_link()
    assert mode.peer_id == "w" and screen == []


def test_the_link_comes_back_by_itself(mode, screen):
    mode.called_by("p")
    mode.node.agent.all_agents = {"p": None}
    mode._follow_link()
    mode.node.agent.all_agents = {}
    mode.node.in_touch_time = 5.
    mode._follow_link()
    mode._follow_link()
    assert not mode.connected and mode.peer_id == "p"
    assert sum("connecting again" in line for line in screen) == 1
    mode.node.agent.all_agents = {"p": None}
    mode._follow_link()
    assert mode.connected and "Connected to" in screen[-1]


def test_help_lists_every_command(mode, screen):
    _type(mode, "/help")
    assert len(screen) == len(mode.COMMANDS)
    assert all(line.startswith(name) for name, line in zip(mode.COMMANDS, screen))
