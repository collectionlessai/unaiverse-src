"""
       █████  █████ ██████   █████           █████ █████   █████ ██████████ ███████████    █████████  ██████████
      ░░███  ░░███ ░░██████ ░░███           ░░███ ░░███   ░░███ ░░███░░░░░█░░███░░░░░███  ███░░░░░███░░███░░░░░█
       ░███   ░███  ░███░███ ░███   ██████   ░███  ░███    ░███  ░███  █ ░  ░███    ░███ ░███    ░░░  ░███  █ ░ 
       ░███   ░███  ░███░░███░███  ░░░░░███  ░███  ░███    ░███  ░██████    ░██████████  ░░█████████  ░██████   
       ░███   ░███  ░███ ░░██████   ███████  ░███  ░░███   ███   ░███░░█    ░███░░░░░███  ░░░░░░░░███ ░███░░█   
       ░███   ░███  ░███  ░░█████  ███░░███  ░███   ░░░█████░    ░███ ░   █ ░███    ░███  ███    ░███ ░███ ░   █
       ░░████████   █████  ░░█████░░████████ █████    ░░███      ██████████ █████   █████░░█████████  ██████████
        ░░░░░░░░   ░░░░░    ░░░░░  ░░░░░░░░ ░░░░░      ░░░      ░░░░░░░░░░ ░░░░░   ░░░░░  ░░░░░░░░░  ░░░░░░░░░░ 
                 A Collectionless AI Project (https://collectionless.ai)
                 Registration/Login: https://unaiverse.io
                 Code Repositories:  https://github.com/collectionlessai/
                 Main Developers:    Stefano Melacci (Project Leader), Christian Di Maio, Tommaso Guidi
"""
import os
import re
import cv2
import sys
import math
import time
import queue
import asyncio
import threading
import mimetypes
from PIL import Image
from typing import Any
from unaiverse.custom import Custom
from unaiverse.uai import has_fence
from collections.abc import Callable
from unaiverse.utils.logger import log
from unaiverse.networking.session import PeerRelation
from unaiverse.utils.misc import build_unaid, owner_handle
from unaiverse.streams.dataprops import DataProps, FileContainer

# Seconds without any relation with the peer before saying that the link ended: a World join moves from the public
# Session to the World one, and an attempt to join again starts a moment after the link ends
_ENDED_AFTER = 1.0

# What the person types to stop the node
_EXIT = ("/exit", "exit()", "quit()")


class InteractiveMode:
    """The interactive mode of an agent: a person at the keyboard talks with one agent or World at a time, and moves
    from one to another with commands. Connected to nobody, the next who gets in touch becomes the peer."""

    # What the person can type, and what /help says of it
    COMMANDS = {
        "/join <name>": "connects to an agent or World, by name, owner/name or number in the last list",
        "/leave": "leaves the current agent or World",
        "/agents": "shows who is connected",
        "/send <file>": "sends a file or a picture",
        "/debug": "turns the debug messages of the behaviors on or off",
        "/help": "shows this list",
        "/exit": "stops the node"
    }

    def __init__(self, node: Any, peer_id: str | None, is_world: bool, on_ctrl_c: Callable[[], None]) -> None:
        """Starts with the peer that the run was given, if any.

        Args:
            node: The node, which hosts the agent of the person.
            peer_id: The public peer ID of the agent or World the node is connecting to, or None.
            is_world: True if that peer is a World.
            on_ctrl_c: Called when the person presses Ctrl+C at the prompt.
        """
        self.node = node
        self.peer_id = peer_id
        self.is_world = is_world
        self.connected = False
        self.listed: list[dict] = []  # The nodes shown last: /join takes the number of one of them
        self._on_ctrl_c = on_ctrl_c
        self._name: str | None = None  # The name to show for the peer
        self._ended_at: float | None = None  # When the relation with the peer was first seen missing
        self._typed: queue.Queue | None = None  # What the keyboard thread read, None until it starts
        self._camera: cv2.VideoCapture | None = None

    async def tick(self) -> bool:
        """One tick: the state of the link, then what the person typed, if anything (async).

        Returns:
            True if the person asked to exit.
        """
        if self._typed is None:
            await self._start_keyboard()
        self._follow_link()
        try:
            msg, picture = self._typed.get_nowait()
        except queue.Empty:
            return False
        return await self._handle(msg.strip(), picture)

    def called_by(self, peer_id: str) -> None:
        """Takes a peer that got in touch as the one to talk with, if there is none.

        Args:
            peer_id: The public peer ID.
        """
        if self.peer_id is None:
            self.peer_id = peer_id

    async def search(self, text: str, owner: str | None = None) -> list[dict] | None:
        """Asks the root server for the nodes that are online, this one excluded (async).

        Args:
            text: A piece of the name or of the description. Nothing stands for all the nodes.
            owner: The nickname of the owner, or None for all.

        Returns:
            The nodes sorted by name, or None if the root server did not answer.
        """
        try:

            # A blank text stands for everything, and "s" is a light view of the nodes
            nodes = await asyncio.to_thread(self.node._Node__root, api="/discover/search/query", payload={
                "message": text or " ",
                "nickname": owner or None,
                "view": "s",
                "account_token": self.node.unaiverse_key
            })
        except Exception as e:
            log.error(f"The search failed: {e}")
            return None
        return sorted((n for n in nodes if n["is_alive"] and n["node_id"] != self.node.node_id),
                      key=lambda n: self._full_name(n).lower())

    def show(self, nodes: list[dict]) -> None:
        """Prints the nodes with the numbers that /join takes.

        Args:
            nodes: The nodes.
        """
        self.listed = nodes
        for i, node in enumerate(nodes, start=1):
            node_type = "person" if node["node_type"] == "human" else node["node_type"]
            description = " ".join((node.get("description") or "").split())
            if len(description) > 60:
                description = description[:57] + "..."
            log.user(f"{i:3}. {self._full_name(node)} ({node_type}) {description}")

    def show_received(self, channel: str, received: list[tuple[str, str]]) -> None:
        """Prints what a peer sent: a text as it is, a picture or a file with the place where it was saved.

        Args:
            channel: The channel of the message that brought it.
            received: The user hash and the UUID of each stream that got something.
        """
        agent = self.node.agent
        net_hash = DataProps.normalize_net_hash(channel)
        if net_hash in agent.known_streams:
            peer_id = DataProps.peer_id_from_net_hash(net_hash)
            group = DataProps.name_or_group_from_net_hash(net_hash)
            owner_account = owner_handle(agent.all_agents[peer_id].get_static_profile())
            agent_name = agent.all_agents[peer_id].get_static_profile()['node_name']
            for (user_hash, uuid) in received:
                if user_hash not in agent.known_streams_by_user_hash:
                    continue
                stream_obj = agent.known_streams_by_user_hash[user_hash]
                data = stream_obj.get(requested_by="print", uuid=uuid)
                name = stream_obj.props.get_name()
                if data is None:
                    continue
                if stream_obj.props.is_text():

                    # Rendering of protocol blocks happens in the logger, per sink: a message
                    # that carries one must reach it bare, since a gutter glued to the fence
                    # lines would make them parse as prose
                    if has_fence(data):
                        log.user(f"\n💬 [{owner_account}/{agent_name}.{group}.{name}]\n{data}")
                    else:
                        msg = "\n   ｜".join([line[i:i + 120] for line in data.splitlines()
                                             for i in range(0, len(line), 120)])
                        log.user(f"\n💬 [{owner_account}/{agent_name}.{group}.{name}]\n   ｜{msg}")
                elif stream_obj.props.is_img():
                    img = data  # Getting image
                    filename = f"{net_hash.replace(':', '_')}.{name}.png"
                    img.save(filename)
                    log.user(f"\n🖼️ [{owner_account}/{agent_name}.{group}.{name}]\n   "
                             f"｜Saved image to {filename})")
                elif stream_obj.props.is_file() and data.path is not None:

                    # The network already saved it (a file that travelled inside the message has no path)
                    log.user(f"\n🗂️ [{owner_account}/{agent_name}.{group}.{name}]\n   ｜Saved file to {data.path}")
                else:
                    msg = stream_obj.props.to_text(data)
                    msg = "\n   ｜".join([line[i:i + 120] for line in msg.splitlines()
                                         for i in range(0, len(line), 120)])
                    log.user(f"\n🗂️ [{owner_account}/{agent_name}.{group}.{name}]\n   "
                             f"｜Got a sample of type {stream_obj.props.data_type}, "
                             f"tag {stream_obj.get_tag()}\n   ｜{msg}")

    async def _handle(self, msg: str, picture: Image.Image | None) -> bool:
        """Runs a command, or gives what was typed to the peer (async).

        Args:
            msg: What the person typed.
            picture: The picture of the camera, if any.

        Returns:
            True if the person asked to exit.
        """
        agent = self.node.agent
        command, _, argument = msg.partition(" ")
        command, argument = command.lower(), argument.strip()
        if msg.lower() in _EXIT:
            await self._exit()
            return True
        if msg.lower() == "/help":
            for name, meaning in self.COMMANDS.items():
                log.user(f"{name:12} {meaning}")
        elif msg.lower() == "/leave":
            await self._leave()
        elif msg.lower() == "/agents":
            for agent_profile in agent.all_agents.values():
                log.user(f"{build_unaid(agent_profile)}")
        elif msg.lower() == "/debug":
            for behav in (agent.behav_lone_wolf, agent.behav):
                behav.set_debug_messages_active(not behav.are_debug_messages_active())
        elif command == "/join":
            await self._join(argument)
        elif not self.connected:
            log.user(f"*** Not connected. Commands: {', '.join(self.COMMANDS)} ***")
        elif command == "/send" and argument:

            # A file from disk: an image goes as image data, anything else as FILE data (streamed from disk to a peer
            # that takes file messages)
            self._send_file(argument.strip("\"'"))
        elif any(command == c.split()[0] for c in self.COMMANDS) or re.fullmatch(r"/\w*", msg):

            # A command with something missing or too much, or a mistyped one: not a message for the peer
            log.user(f"*** Not a valid command: '{msg}'. Type /help for the list ***")
        else:

            # The default stdin is where the human process picks up data, no matter what is the actual stdin from the
            # point of view of the interaction
            self._to_stdin(text=msg, img=picture, whatever="whatever")
        return False

    def _follow_link(self) -> None:
        """Notices that the link with the peer started or ended, and says it."""
        if self.peer_id is None:
            return
        node = self.node
        if node.agent.in_world() if self.is_world else self.peer_id in node.agent.all_agents:
            self._ended_at = None
            if self.connected:
                return
            self.connected = True
            self._name = build_unaid(node.agent.world_profile if self.is_world
                                     else node.agent.all_agents[self.peer_id]) or self.peer_id
            if not self.is_world:

                # What the person writes goes to the partner of the behavior
                node.agent.behav_lone_wolf.update_wildcard(Custom.PARTNER_WILDCARD, self.peer_id, apply=True)
            self._open_camera()
            log.user(f"\n*** Connected to {self._name} ***")
            return

        # A node may be joining again by itself (the time is 0 during an attempt, -1 when it is not)
        joining_again = node.rejoining_time >= 0. or node.in_touch_time >= 0.
        if joining_again and self.connected:
            self.connected = False
            log.user(f"*** The link ended with {self._name}, connecting again... ***")
        peers = [self.peer_id, node.conn.get_world_node_peer_id()] if self.is_world else [self.peer_id]
        if joining_again or any(p and node.conn.relation_of(p) is not PeerRelation.NONE for p in peers):
            self._ended_at = None
        elif self._ended_at is None:
            self._ended_at = time.monotonic()
        elif time.monotonic() - self._ended_at >= _ENDED_AFTER:
            log.user(f"*** {'The link ended with' if self.connected else 'Could not connect to'} "
                     f"{self._name or self.peer_id} ***")
            self._forget_peer()

    async def _join(self, target: str) -> None:
        """Connects to an agent or World, after leaving the current one (async).

        Args:
            target: A name, with or without its owner (owner/name), or the number of a node shown last.
        """
        if target.isdigit() and 1 <= int(target) <= len(self.listed):
            found = self.listed[int(target) - 1]
        else:

            # Who called while the person was with somebody else is already connected, and the search does not show it
            # when it is hidden
            waiting = [peer_id for peer_id, profile in self.node.agent.public_agents.items()
                       if peer_id != self.peer_id
                       and f"/{build_unaid(profile)}".lower().endswith(f"/{target}".lower())]
            if len(waiting) == 1:
                if self.peer_id is not None:
                    await self._leave()
                self.peer_id = waiting[0]
                return
            owner, _, name = target.rpartition("/")
            nodes = await self.search(name, owner) if name else []
            if nodes is None:
                return
            nodes = [n for n in nodes if n["node_name"].lower() == name.lower()]
            if len(nodes) != 1:
                log.user(f"*** More than one node is called '{target}', /join the number of one of them ***"
                         if nodes else f"*** No visible node called '{target}' is online ***")
                self.show(nodes)
                return
            found = nodes[0]
        if self.peer_id is not None:
            await self._leave()
        self._name = self._full_name(found)
        log.user(f"*** Connecting to {self._name}... ***")
        self.is_world = found["node_type"] == "world"
        connect = self.node.ask_to_join_world if self.is_world else self.node.ask_to_get_in_touch
        self.peer_id = await connect(node_id=found["node_id"])
        if self.peer_id is None:
            log.user(f"*** Could not connect to {self._name} ***")
            self._forget_peer()

    async def _leave(self) -> None:
        """Leaves the peer, also one that is still being connected (async)."""
        node = self.node
        if self.peer_id is None:
            log.user("*** Not connected ***")
            return

        # The person decided to go: the node must not go back by itself
        node.keep_rejoining = node.keep_in_touch = False
        node.rejoining_time = node.in_touch_time = -1.
        if node.agent.in_world():
            await node.leave_world()
        else:
            node.joining_world_info = None
            await node.leave(self.peer_id)
        log.user(f"*** Left {self._name or self.peer_id} ***")
        self._forget_peer()

    async def _exit(self) -> None:
        """Leaves everybody, before the node stops (async)."""
        node = self.node
        if self._camera is not None:
            self._camera.release()
        if node.agent.in_world():
            await node.leave_world()
        for peer_id in list(node.agent.all_agents.keys()):
            await node.purge(peer_id, reason=node._shutdown_reason_for(peer_id))

    def _forget_peer(self) -> None:
        """Goes back to waiting for a command or for somebody who gets in touch."""
        self.peer_id = None
        self.is_world = False
        self.connected = False
        self._name = None
        self._ended_at = None

    @staticmethod
    def _full_name(node: dict) -> str:
        """Gives the name of a node with its owner.

        Args:
            node: The node, as the root server describes it.

        Returns:
            The name, as owner/name.
        """
        return f"{node.get('owner_handle')}/{node['node_name']}"

    async def _start_keyboard(self) -> None:
        """Starts the thread that reads the keyboard, which works from now on, connected or not (async)."""
        log.disable_all_screen()  # Will disable all channels, except the default ones
        log.user(f"\n*** Interactive mode. Commands: {', '.join(self.COMMANDS)} ***\n")
        self._typed = queue.Queue()  # Create a thread-safe queue for communication
        threading.Thread(target=self._read_keyboard, args=(asyncio.get_running_loop(),), daemon=True).start()
        await asyncio.sleep(1)

    def _read_keyboard(self, main_loop: asyncio.AbstractEventLoop) -> None:
        """Reads the keyboard until the person exits. It runs in its own thread.

        Args:
            main_loop: The event loop of the node.
        """
        from prompt_toolkit import prompt
        from prompt_toolkit.patch_stdout import patch_stdout

        # The prompt does not work under a debugger: what to type is read from a file there
        debugging = sys.gettrace() is not None or 'DEBUGPY_RUNNING' in os.environ or 'PYCHARM_HOSTED' in os.environ
        prev_msg = None
        with patch_stdout(raw=True):
            while True:
                if not debugging:
                    try:
                        msg = prompt("\n👉 ")
                    except (KeyboardInterrupt, EOFError):

                        # While the prompt owns the terminal, Ctrl+C (and Ctrl+D) is a key it reads and raises here,
                        # in this thread, not a SIGINT for the main loop: hand it over as the stop request it is, and
                        # give the terminal back
                        main_loop.call_soon_threadsafe(self._on_ctrl_c)
                        break
                else:
                    msg = ""
                    if os.path.exists("human_input.txt"):
                        with open("human_input.txt", 'r') as file:
                            msg = file.read().strip()
                    if msg == prev_msg:
                        continue
                    prev_msg = msg
                if len(msg) > 0:
                    self._typed.put((msg, self._take_picture()))

                # A prompt opened now would die with the process, and leave the terminal without echo
                if msg.strip().lower() in _EXIT:
                    break

    def _open_camera(self) -> None:
        """Opens the camera, if the agent has an output of type image and there is a camera."""
        if self._camera is not None:
            return
        agent = self.node.agent
        outputs = agent.owned_streams[agent.get_proc_output_net_hash(public=not self.is_world)]

        # Linux only: missing camera?
        if os.path.exists("/dev") and not os.path.exists("/dev/video0"):
            return
        if any(stream.props.is_img() for stream in outputs.values()):
            self._camera = cv2.VideoCapture(0)

    def _take_picture(self) -> Image.Image | None:
        """Takes a picture with the camera, of at most 224 x 224 pixels in all.

        Returns:
            The picture, or None if there is no camera.
        """
        if self._camera is None:
            return None
        taken, frame = self._camera.read()
        if not taken:
            return None
        picture = Image.fromarray(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
        width, height = picture.size
        if width * height > 224 * 224:
            scale_factor = math.sqrt(224 * 224 / (width * height))
            picture = picture.resize((int(round(width * scale_factor)), int(round(height * scale_factor))),
                                     Image.Resampling.LANCZOS)
        return picture

    def _to_stdin(self, text: str | None = None,
                  img: Image.Image | None = None, file: FileContainer | None = None,
                  whatever: object | None = None) -> None:
        """Writes what the person gave in interactive mode in the default stdin of the agent, each piece in the input of
        its type (text, img, file, and anything else in the input that takes all), where the human processor picks it
        up, whatever the stdin of the interaction is.

        Args:
            text: The text typed, if any.
            img: The image (a webcam shot, or a picture sent with /send), if any.
            file: The file sent with /send, if any.
            whatever: What goes in an input of any other type.
        """
        peer_id = self.node.get_world_peer_id() if self.is_world else self.peer_id
        uuid, tag = self.node.agent.prepare_stdin_if_human(not self.is_world, peer_id=peer_id)
        if len(self.node.agent.stdin) == 0:
            log.error("Empty stdin!")
            return
        if len(self.node.agent.proc_inputs) == 1:
            self.node.agent.stdin.set([text], uuid=uuid, data_tag=tag, force=True)
            return
        inputs = []
        for proc_input in self.node.agent.proc_inputs:
            if proc_input.is_text():
                inputs.append(text)
            elif proc_input.is_img():
                inputs.append(img)
            elif proc_input.is_file():
                inputs.append(file)
            else:
                inputs.append(whatever)
        self.node.agent.stdin.set(inputs, uuid=uuid, data_tag=tag, force=True)

    @staticmethod
    def _shrink_image(image: Image.Image, max_pixels: int) -> Image.Image:
        """Shrinks a picture so that its area is at most max_pixels pixels, in steps: it is halved while it is still
        more than twice the target, then resized to the target. The limit is on the area and not on the longest edge,
        so a panorama and a square photo weigh about the same. A picture already within the limit is returned as it
        is. A palette picture becomes RGBA and a 1-bit one L, which can be resampled; any other mode is kept.

        Args:
            image: The picture.
            max_pixels: The largest area allowed, in pixels.

        Returns:
            The picture within the limit.
        """
        width, height = image.size

        # Both sides shrink by the same factor, so the area shrinks by its square
        scale = min(1., (max_pixels / (width * height)) ** 0.5)
        if scale >= 1.:
            return image
        target = (max(1, round(width * scale)), max(1, round(height * scale)))
        shrunk = image

        # Resampling a palette or a 1-bit picture would pick pixels instead of averaging them
        if shrunk.mode in ('P', '1'):
            shrunk = shrunk.convert('RGBA' if shrunk.mode == 'P' else 'L')
        try:
            while shrunk.width >= 2 * target[0] and shrunk.height >= 2 * target[1]:
                shrunk = shrunk.reduce(2)
        except ValueError:
            pass  # A mode that reduce() does not take (as I;16): one resize from where it is
        return shrunk.resize(target, Image.Resampling.LANCZOS)

    def _send_file(self, file_name: str) -> None:
        """The /send command of interactive mode: sends a file from disk. An image goes as image data (in the img
        input), anything else as FILE data (in the file input, path-backed, so it is streamed from disk to a peer that
        takes file messages, and read into the message for any other peer).

        Args:
            file_name: The file (a path; ~ is expanded).
        """
        path = os.path.abspath(os.path.expanduser(file_name))
        if not file_name or not os.path.isfile(path):
            log.error(f"No such file: {file_name}")
            return
        has_img = any(p.is_img() for p in self.node.agent.proc_inputs)
        has_file = any(p.is_file() for p in self.node.agent.proc_inputs)
        mime, _ = mimetypes.guess_type(path)
        if has_img and mime is not None and mime.startswith("image/"):
            picture = None
            try:
                with Image.open(path) as image:
                    image.load()
                    picture = image.copy()
            except (OSError, ValueError) as e:
                log.user(f"*** {os.path.basename(path)} is not an image I can read ({e}): sent as a file ***")
            if picture is not None:
                picture = self._shrink_image(picture, Custom.MAX_IMAGE_PIXELS['sd'])
                self._to_stdin(img=picture)
                log.user(f"*** Sending the picture {os.path.basename(path)} ***")
                return
        if not has_file:
            log.error("This agent has no input of type 'file': it cannot send files")
            return
        self._to_stdin(file=FileContainer.from_path(path))
        log.user(f"*** Sending the file {os.path.basename(path)} ({os.path.getsize(path)} bytes) ***")
