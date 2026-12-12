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
import json
import psutil
from typing import TYPE_CHECKING
from unaiverse.clock import clock
from unaiverse.utils.logger import log
from unaiverse.streams.streams import DataProps
from unaiverse.networking.p2p.messages import Msg
from unaiverse.utils.inspector_events import inspector_events
from unaiverse.networking.session.sess_msg import WORLD_DISENGAGEMENT

# This import ONLY happens during IDE/Type inspection (node.py imports this file)
if TYPE_CHECKING:
    from unaiverse.hsm.hsm import HybridStateMachine
    from unaiverse.networking.node.node import Node


class Inspector:
    """The inspector of a node: the peer of the owner that watches the node and steers it.

    The node creates one Inspector and keeps it for its whole life. The inspector becomes active when its peer sends
    INSPECT_ON and stops being active when that peer is in no pool anymore. While it is active the node calls
    send_status() at a fixed period and handle_command() for each INSPECT_CMD.
    """

    def __init__(self, node: "Node") -> None:
        """Creates the inspector of a node, not active until its peer sends INSPECT_ON.

        Args:
            node: The node that the inspector watches.
        """
        self.node = node

        # True between the INSPECT_ON of the inspector and the moment its peer leaves
        self.activated = False
        self.peer_id = None

        # The pause asked by the inspector: the loops of the node read it and hold the ticks
        self.told_to_pause = False

        # What the last status carried, so that the large parts go out only when they change
        self.cache = Inspector.empty_cache()

        # The answers to the commands received since the last status, which carries them
        self.acks = []

        # This process, whose CPU is measured between two statuses (psutil compares with the previous call)
        self.process = psutil.Process()

    @staticmethod
    def empty_cache() -> dict:
        """The cache of a new inspector, which has received nothing yet."""
        return {"behav": None, "known_streams_count": 0, "all_agents": None}

    def activate(self, peer_id: str) -> None:
        """Starts feeding the inspector that sent INSPECT_ON from this peer.

        Args:
            peer_id: The peer of the inspector.
        """
        self.activated = True
        log.inspector_enabled(True)
        self.peer_id = peer_id

        # A new view knows nothing yet: the next status sends the machine and the profiles again, and the timeline
        # starts empty
        self.cache = Inspector.empty_cache()
        inspector_events.start()
        log.misc("Inspector activated")

    def drop_if_gone(self) -> None:
        """Deactivates the inspector once its peer is in no pool anymore.

        The pools are read directly, and not the diff of update(): an inspector whose
        Session ends on a Session event (a clean GOAWAY, a failed handshake) is evicted
        outside update(), so no diff ever reports it, and the node would keep feeding an
        inspector that left, or stay paused by it. A transport drop evicts it too, so a
        blip deactivates it as before and the inspector announces itself again.
        """
        if not self.activated:
            return
        if self.peer_id is not None and self.node.conn.get_pool_of(self.peer_id) is not None:
            return
        self.activated = False
        log.inspector_enabled(False)
        self.peer_id = None
        self.cache = Inspector.empty_cache()
        inspector_events.stop()
        log.misc("Inspector disconnected")

    async def handle_command(self, cmd: str, arg: str | None, cmd_id: str | None = None) -> None:
        """Handles commands received from an inspector node and keeps the answer for the next status. (async)

        Args:
            cmd: The command string.
            arg: The argument for the command, or None if no argument is provided.
            cmd_id: The id that the inspector gave to the command, which comes back in the answer (None from an
                inspector that sends no id).
        """
        node = self.node
        log.misc(f"Handling inspector message {cmd}, with arg {arg}")
        error = None

        if arg is not None and not isinstance(arg, str):
            error = "Expecting a string argument from the inspector!"
        else:
            if cmd == "ask_to_join_world":
                log.user(f"Inspector asked to join world: {arg}")
                if arg is None:
                    error = "Missing inspector arguments!"
                elif await node.ask_to_join_world(node_name=arg) is None:
                    error = f"Could not ask to join the world {arg}"
            elif cmd == "ask_to_get_in_touch":
                log.user(f"Inspector asked to get in touch with an agent: {arg}")
                if await node.ask_to_get_in_touch(node_name=arg, public=True) is None:
                    error = f"Could not get in touch with {arg}"
            elif cmd == "leave":
                log.user(f"Inspector asked to leave an agent: {arg}")
                if arg is None:
                    error = "Missing inspector arguments!"
                else:
                    await node.purge(arg, reason=WORLD_DISENGAGEMENT)
            elif cmd == "leave_world":
                log.user("Inspector asked to leave the current world")
                await node.leave_world()
            elif cmd == "pause":
                log.user("Inspector asked to pause")
                self.told_to_pause = True
            elif cmd == "play":
                log.user("Inspector asked to play")
                self.told_to_pause = False
            elif cmd == "save":
                log.user("Inspector asked to save")
                if arg is None:
                    error = "Missing inspector arguments!"
                else:
                    node.hosted.save(arg)
            else:
                error = f"Unknown inspector command: {cmd}"

        if error is not None:
            log.error(error)
        self.acks.append({'id': cmd_id, 'cmd': cmd, 'ok': error is None, 'error': error, 't': clock.get_time()})

    def running_machine(self) -> tuple[str, "HybridStateMachine | None"]:
        """Tells which machine the hosted entity runs now, the world one first.

        Returns:
            The name of the machine ("world" or "lone_wolf") and the machine (None if the node has none).
        """
        hosted = self.node.hosted

        # An agent runs both machines in a world (behave() ticks the world one first) and only the lone-wolf one
        # outside; a world node has only its own machine
        if hosted.is_world or hosted.in_world():
            return "world", hosted.behav
        return "lone_wolf", hosted.behav_lone_wolf

    @staticmethod
    def machine_status(name: str, machine: "HybridStateMachine") -> dict:
        """Tells where the machine is: the state, and the action that runs with the state it goes to.

        Args:
            name: The name of the machine ("world" or "lone_wolf").
            machine: The machine.

        Returns:
            The dict {machine, state, action, to, step}: action is the id of an edge of to_dict(with_ids=True), or
            None when no action runs.
        """

        # While an action runs the machine sits in the limbo state, which is the state the action leaves from
        state = machine.get_state_name(consider_limbo=True)
        action = machine.get_action()
        to = None
        if action is not None and state is not None:
            for to_state, actions in machine.transitions[state].items():
                if any(a is action for a in actions):
                    to = to_state
        return {'machine': name, 'state': state, 'action': action.id if action is not None else None, 'to': to,
                'step': machine.get_action_step_idx()}

    def changed_profiles(self) -> dict | None:
        """Gives the profiles of the known agents if the set of agents changed since the last status.

        Returns:
            The profiles by peer ID (with the world host in a world), or None when nothing changed.
        """
        node = self.node
        hosted = node.hosted

        # The peers and not their count: a partner replaced by another one changes the set
        if self.cache['all_agents'] == set(hosted.all_agents):
            return None
        self.cache['all_agents'] = set(hosted.all_agents)

        all_agents_profiles = {k: v.get_all_profile() for k, v in hosted.all_agents.items()}

        # Inspector expects also to have access to the profile of the world,
        # so we patch this thing by adding it here. This is the REMOTE world-host's
        # peer-id (conn.get_world_node_peer_id), NOT our own local world peer-id
        # (node.get_world_peer_id / conn.world_peer_id).
        world_node_peer_id = node.conn.get_world_node_peer_id()
        if hosted.in_world() and world_node_peer_id is not None:
            all_agents_profiles[world_node_peer_id] = hosted.world_profile.get_all_profile()
        return all_agents_profiles

    async def send_status(self) -> None:
        """Sends status updates and data to the connected inspector node. (async)

        The status has "v": 2. The machine and the profiles are large and go in a status of their own only when they
        change, so that a normal status stays small: the inspector keeps the last value of a part that arrives null.
        """
        node = self.node
        hosted = node.hosted
        now = clock.get_time()
        machine_name, machine = self.running_machine()

        # The machine, the first time and when the agent moves to the other one (a world gives a new one with a role)
        behav = None
        if self.cache['behav'] is not machine:
            self.cache['behav'] = machine
            if machine is not None:

                # A string as before, and an argument of an action that JSON cannot hold travels as its text
                behav = json.dumps(machine.to_dict(with_ids=True), default=str)
        all_agents_profiles = self.changed_profiles()
        if behav is not None or all_agents_profiles is not None:
            await self.send({'v': 2, 't': now, 'machine': machine_name, 'behav': behav,
                             'all_agents_profiles': all_agents_profiles})

        # Collecting known streams info
        if self.cache['known_streams_count'] != len(hosted.known_streams):
            self.cache['known_streams_count'] = len(hosted.known_streams)
            known_streams_props = {(k + "-" + name): v.get_props().to_dict() for k, stream_dict in
                                   hosted.known_streams.items() for name, v in stream_dict.items()}
        else:
            known_streams_props = None

        behav_status = None
        if machine is not None:
            behav_status = Inspector.machine_status(machine_name, machine)

        # The normal status (behav and all_agents_profiles stay null for the inspectors that read them here)
        acks = self.acks
        self.acks = []
        await self.send({'v': 2, 't': now, 'paused': self.told_to_pause, 'acks': acks,
                         'events': inspector_events.take(), 'events_dropped': inspector_events.dropped,
                         'resources': self.resources(now),
                         'console': log.get_inspector_console(),
                         'behav': None,
                         'behav_status': behav_status,
                         'all_agents_profiles': None,
                         'known_streams_props': known_streams_props})
        await self.send_samples()

    def resources(self, now: float) -> dict:
        """Takes the snapshot of the resources that every status carries.

        Args:
            now: The time of the status.

        Returns:
            The dict {t, cpu_percent, rss_mb, sys_mem_used_gb, model, connections}, where connections lists every peer
            in a pool with the round trip of its last ping (None before the first answer).
        """
        hosted = self.node.hosted
        conn = self.node.conn
        connections = []
        for peer_id, pool in list(conn.peer_id_to_pool_name.items()):
            connections.append({'peer': peer_id, 'pool': pool, 'rtt_ms': conn.get_rtt_ms(peer_id)})

        # The class of the module that the processor wraps (a world has no processor)
        model = None
        if hosted.proc is not None:
            model = type(hosted.proc.module).__name__
        return {'t': now,
                'cpu_percent': self.process.cpu_percent(interval=None),
                'rss_mb': round(self.process.memory_info().rss / 2 ** 20, 1),
                'sys_mem_used_gb': round(psutil.virtual_memory().used / 2 ** 30, 2),
                'model': model,
                'connections': connections}

    async def send(self, status: dict) -> None:
        """Sends one status to the inspector. (async)

        Args:
            status: The content of the CONSOLE_AND_BEHAV_STATUS message.
        """
        if not (await self.node.conn.send(self.peer_id, channel_trail=None,
                                          content_type=Msg.CONSOLE_AND_BEHAV_STATUS, content=status)):
            log.error("Failed to send data to the inspector")

    async def send_samples(self) -> None:
        """Sends the new sample of each stream (not pubsub) to the inspector, one message per group. (async)"""
        node = self.node
        hosted = node.hosted
        my_peer_ids = (node.get_public_peer_id(), node.get_world_peer_id())
        for net_hash, streams_dict in list(hosted.known_streams.items()):  # A copy: the loop awaits
            peer_id = DataProps.peer_id_from_net_hash(net_hash)

            # Preparing sample dict
            something_to_send = False
            content = {name: {} for name in streams_dict.keys()}
            for name, stream in streams_dict.items():
                data = stream.get(requested_by="__send_to_inspector")

                if data is not None:
                    something_to_send = True

                log.debug(f"[Inspector.send_samples] Preparing to send stream samples from {net_hash}, {name}")
                content[(peer_id + "|" + name) if peer_id not in my_peer_ids else name] = \
                    {'data': data, 'data_tag': stream.get_tag(), 'data_uuid': None, 't': stream.get_timestamp()}

            # Checking if there is something valid in this group of streams to send to inspector
            if not something_to_send:
                log.debug(f"[Inspector.send_samples] No stream samples to send to inspector for {net_hash}, "
                          f"all internal streams returned None")
                continue

            log.debug(f"[Inspector.send_samples] Sending samples of {net_hash} by direct message, to inspector")
            name_or_group = DataProps.name_or_group_from_net_hash(net_hash)
            if not (await node.conn.send(self.peer_id, channel_trail=name_or_group,
                                         content_type=Msg.STREAM_SAMPLE, content=content)):
                log.error(f"Failed to send stream sample data to the inspector (hash: {net_hash})")
