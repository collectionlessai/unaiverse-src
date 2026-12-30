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
from unaiverse.utils.logger import log, Ch
from unaiverse.networking.p2p.messages import Msg
from unaiverse.streams.dataprops import StreamType
from unaiverse.streams.streams import Stream, DataProps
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

        # The cycle time of the INSPECT_ON: the samples set before it stay out
        self.activated_at = 0.

        # The answers to the commands received since the last status, which carries them
        self.acks = []

        # The log channels that the command "log" switched on in the logger, which were off before it: the inspector
        # switches them off again when it leaves, so that the node logs as it did before the inspection
        self.channels_switched_on = set()

        # This process, whose CPU is measured between two statuses (psutil compares with the previous call). In the
        # browser psutil is an empty module (Pyodide.js of the SDK) and there is no process to measure: None then
        try:
            self.process = psutil.Process()
        except AttributeError:
            self.process = None

    @staticmethod
    def empty_cache() -> dict:
        """The cache of a new inspector, which has received nothing yet."""
        return {"behav": {}, "known_streams": {}, "all_agents": None}

    def activate(self, peer_id: str) -> None:
        """Starts feeding the inspector that sent INSPECT_ON from this peer.

        Args:
            peer_id: The peer of the inspector.
        """
        self.activated = True
        self.peer_id = peer_id

        # A new view knows nothing yet: the next status sends the machine and the profiles again, and the timeline
        # starts empty
        self.cache = Inspector.empty_cache()
        self.activated_at = clock.get_cycle_time()
        self.switch_off_log_channels()  # An INSPECT_ON again after a drop starts from the channels of the node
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
        self.peer_id = None
        self.cache = Inspector.empty_cache()
        self.switch_off_log_channels()
        inspector_events.stop()
        log.misc("Inspector disconnected")

    async def handle_command(self, cmd: str, arg: str | dict | None, cmd_id: str | None = None) -> None:
        """Handles commands received from an inspector node and keeps the answer for the next status. (async)

        Args:
            cmd: The command string.
            arg: The argument for the command, or None if no argument is provided. "ask_to_join_world" takes the name of
                the world, or {'world': name, 'options': {...}} with the options of the join (as role_preference).
            cmd_id: The id that the inspector gave to the command, which comes back in the answer (None from an
                inspector that sends no id).
        """
        node = self.node
        log.misc(f"Handling inspector message {cmd}, with arg {arg}")
        error = None

        join_options = {}
        if cmd == "ask_to_join_world" and isinstance(arg, dict):
            join_options = arg.get('options', {})
            arg = arg.get('world')

        if arg is not None and not isinstance(arg, str):
            error = "Expecting a string argument from the inspector!"
        elif not isinstance(join_options, dict):
            error = "Expecting the options of the join as a dictionary!"
        else:
            if cmd == "ask_to_join_world":
                log.user(f"Inspector asked to join world: {arg}")
                if arg is None:
                    error = "Missing inspector arguments!"
                else:
                    join_options['node_name'] = arg
                    if await node.ask_to_join_world(**join_options) is None:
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
            elif cmd == "log":
                log.user(f"Inspector asked for the log channels: {arg}")
                if arg is None:
                    error = "Missing inspector arguments!"
                else:
                    error = self.set_log_channels(arg)
            elif cmd == "save":
                log.user("Inspector asked to save")
                if arg is None:
                    error = "Missing inspector arguments!"
                else:

                    # A path that cannot be written raises: the answer says why and the node goes on running
                    try:
                        if not node.hosted.save(arg):
                            error = "Nothing to save: the processor of this agent is not a PyTorch module"
                    except Exception as e:
                        error = f"Could not save: {e}"
            else:
                error = f"Unknown inspector command: {cmd}"

        if error is not None:
            log.error(error)
        self.acks.append({'id': cmd_id, 'cmd': cmd, 'ok': error is None, 'error': error, 't': clock.get_time()})

    def set_log_channels(self, arg: str) -> str | None:
        """Sends to the inspector the lines of the channels it asked for, besides the always-on ones.

        Args:
            arg: The names of the channels separated by commas, as "NETWORK,SESSION". An empty string goes back to the
                always-on channels only.

        Returns:
            None, or the error for the answer when a name is not a channel (nothing changes then).
        """
        channels = set()
        for name in arg.split(","):
            name = name.strip()
            if name == "":
                continue
            if name not in Ch.__members__:
                return f"Unknown log channel: {name}"
            channels.add(Ch[name])

        # A channel that is off in the logger never reaches the timeline. It is switched on here and off when the
        # inspector leaves
        self.switch_off_log_channels()
        for ch in channels:
            if not log.is_active(ch):
                log.enable(ch)
                self.channels_switched_on.add(ch)
        inspector_events.extra_channels = frozenset(channels)
        return None

    def switch_off_log_channels(self) -> None:
        """Switches off the channels that the command "log" switched on, and only those."""
        if len(self.channels_switched_on) > 0:
            log.disable(*self.channels_switched_on)
        self.channels_switched_on = set()
        inspector_events.extra_channels = frozenset()

    def running_machines(self) -> dict[str, "HybridStateMachine"]:
        """Tells which machines the hosted entity runs now.

        Returns:
            The machines by name: "lone_wolf" serves the public network and "world" the world the agent is in. An agent
            in a world ticks both in parallel (behave()), while a world node has only its own machine.
        """
        hosted = self.node.hosted
        machines = {}
        if not hosted.is_world and hosted.behav_lone_wolf is not None:
            machines["lone_wolf"] = hosted.behav_lone_wolf
        if (hosted.is_world or hosted.in_world()) and hosted.behav is not None:
            machines["world"] = hosted.behav
        return machines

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
        machines = self.running_machines()

        # Each machine in a status of its own, the first time and when it is replaced (a world gives a new one with a
        # role). It is a string as before, and an argument of an action that JSON cannot hold travels as its text
        for name, machine in machines.items():
            if self.cache['behav'].get(name) is not machine:
                await self.send({'v': 2, 't': now, 'machine': name,
                                 'behav': json.dumps(machine.to_dict(with_ids=True), default=str),
                                 'all_agents_profiles': None})
        self.cache['behav'] = machines
        all_agents_profiles = self.changed_profiles()
        if all_agents_profiles is not None:
            await self.send({'v': 2, 't': now, 'behav': None, 'all_agents_profiles': all_agents_profiles})

        # Collecting known streams info, only when the streams changed (their names and not their count: a partner
        # replaced by another one leaves the count as it was) or the processor read one for the first time
        known_streams_props = None
        known_streams = {}
        for net_hash, stream_dict in hosted.known_streams.items():
            for name, stream in stream_dict.items():
                key = net_hash + "-" + name
                known_streams[key] = self.cache['known_streams'].get(key, False) or Inspector.read_by_processor(stream)
        if self.cache['known_streams'] != known_streams:
            self.cache['known_streams'] = known_streams
            known_streams_props = {}
            for net_hash, stream_dict in hosted.known_streams.items():
                for name, stream in stream_dict.items():
                    key = net_hash + "-" + name
                    known_streams_props[key] = {**stream.get_props().to_dict(),
                                                'machine': self.machine_of_stream(net_hash),
                                                'processed': known_streams[key]}

        # One entry per machine, since an agent in a world works there and in the public network at the same time
        behav_status = [{'machine': name, **machine.get_status()} for name, machine in machines.items()]

        # The normal status (behav and all_agents_profiles stay null for the inspectors that read them here)
        acks = self.acks
        self.acks = []
        await self.send({'v': 2, 't': now, 'paused': self.told_to_pause, 'acks': acks,
                         'events': inspector_events.take(), 'events_dropped': inspector_events.dropped,
                         'resources': self.resources(now),
                         'behav': None,
                         'behav_status': behav_status,
                         'all_agents_profiles': None,
                         'known_streams_props': known_streams_props})
        await self.send_samples()

    @staticmethod
    def read_by_processor(stream: Stream) -> bool:
        """Tells whether the processor read some of the data a stream holds now. A node also receives data that its
        processor never sees (a temperature, the camera of another node), and the inspector shows them apart.

        Args:
            stream: The stream.

        Returns:
            True if the action "process" read at least one of its samples.
        """
        return any("process" in data.data_timestamp_when_got_by for data in stream.data_by_uuid.values())

    def machine_of_stream(self, net_hash: str) -> str:
        """Tells which machine works on a stream, so that the inspector keeps the public network and the world apart.

        Args:
            net_hash: The net hash of the stream, which starts with the peer that owns it.

        Returns:
            "lone_wolf" for the streams of the public network, "world" for those of the world.
        """
        peer_id = DataProps.peer_id_from_net_hash(net_hash)
        if peer_id == self.node.get_public_peer_id() or peer_id in self.node.hosted.public_agents:
            return "lone_wolf"
        return "world"

    def resources(self, now: float) -> dict:
        """Takes the snapshot of the resources that every status carries.

        Args:
            now: The time of the status.

        Returns:
            The dict {t, cpu_percent, rss_mb, sys_mem_used_gb, processor, connections} (CPU and memory None in the
            browser), where processor is
            {kind, name, model} (see processor()) and connections lists every peer in a pool with the round trip of its
            last ping (None before the first answer) and whether its messages pass through a relay.
        """
        conn = self.node.conn
        connections = []
        relayed = conn.get_relayed_peers()
        for peer_id, pool in list(conn.peer_id_to_pool_name.items()):
            connections.append({'peer': peer_id, 'pool': pool, 'rtt_ms': conn.get_rtt_ms(peer_id),
                                'relayed': peer_id in relayed})

        # Without a process (the browser) psutil has no virtual_memory either: CPU and memory stay None
        cpu_percent, rss_mb, sys_mem_used_gb = None, None, None
        if self.process is not None:
            cpu_percent = self.process.cpu_percent(interval=None)
            rss_mb = round(self.process.memory_info().rss / 2 ** 20, 1)
            sys_mem_used_gb = round(psutil.virtual_memory().used / 2 ** 30, 2)
        return {'t': now,
                'cpu_percent': cpu_percent,
                'rss_mb': rss_mb,
                'sys_mem_used_gb': sys_mem_used_gb,
                'processor': self.processor(),
                'connections': connections}

    def processor(self) -> dict:
        """Tells what the processor of the hosted entity is, so that the inspector says what the agent does.

        Returns:
            The dict {kind, name, model}: kind is one of chat, classifier, image, vision, speech, transcribe, tensor or
            none (no processor, as a sensor or a world), name is the class of the module and model is the model the
            module declares in model_name (None when it declares none).
        """
        hosted = self.node.hosted
        if hosted.proc is None or not hosted.proc_outputs:
            return {'kind': 'none', 'name': None, 'model': None}
        module = hosted.proc.module
        return {'kind': Inspector.processor_kind(hosted.proc_inputs or [], hosted.proc_outputs),
                'name': type(module).__name__,
                'model': getattr(module, 'model_name', None)}

    @staticmethod
    def stream_view(stream_type: StreamType) -> str | None:
        """The view of a stream of the processor: the one it declares, or the one its data type suggests.

        Args:
            stream_type: A StreamType of proc_inputs or proc_outputs.

        Returns:
            One of DataProps.VALID_VIEWS, or None for a file that declares nothing (it can be anything).
        """
        props = stream_type.props[0]
        if props.view is not None:
            return props.view
        if props.data_type == "img":
            return "image"
        if props.data_type == "tensor":

            # A tensor with one label per value is the probabilities of the classes of a classifier
            return "classes" if props.tensor_labels is not None else "tensor"
        if props.data_type == "text":
            return "text"
        return None

    @staticmethod
    def processor_kind(proc_inputs: list[StreamType], proc_outputs: list[StreamType]) -> str:
        """Guesses the kind of a processor from what its first output gives and from what it reads.

        Args:
            proc_inputs: The StreamType of the inputs.
            proc_outputs: The StreamType of the outputs (at least one).

        Returns:
            One of chat, classifier, image, vision, speech, transcribe or tensor.
        """
        output = Inspector.stream_view(proc_outputs[0])
        inputs = [Inspector.stream_view(stream_type) for stream_type in proc_inputs]
        if output == "audio":
            return "speech"
        if output == "classes":
            return "classifier"
        if output == "boxes":
            return "vision"
        if output == "image":
            return "image"
        if output in ("tensor", "series"):
            return "tensor"

        # A text out of an image describes it, a text out of audio transcribes it, any other text is a chat
        if "image" in inputs:
            return "vision"
        if "audio" in inputs:
            return "transcribe"
        return "chat"

    async def send(self, status: dict) -> None:
        """Sends one status to the inspector. (async)

        Args:
            status: The content of the CONSOLE_AND_BEHAV_STATUS message.
        """
        if not (await self.node.conn.send(self.peer_id, channel_trail=None,
                                          content_type=Msg.CONSOLE_AND_BEHAV_STATUS, content=status)):
            log.error("Failed to send data to the inspector")

    async def send_samples(self) -> None:
        """Sends the new samples of the streams to the inspector, one message per group and interaction (async).

        A sample is named "<net hash>-<name>" as in known_streams_props. The name alone is not enough: an agent has the
        same streams in the public network and in its world.
        """
        for net_hash, streams_dict in list(self.node.hosted.known_streams.items()):  # A copy: the loop awaits

            # The data of a chat are stored under the uuid of their interaction, the data of a sensor under None
            contents = {}
            for name, stream in streams_dict.items():
                for uuid in list(stream.data_by_uuid):

                    # The get() of the base class on purpose: the one of a buffered stream moves to the next sample,
                    # and the inspector would take it away from the agent
                    data = Stream.get(stream, requested_by="__send_to_inspector", uuid=uuid)
                    if data is None or stream.get_timestamp(uuid) < self.activated_at:
                        continue
                    contents.setdefault(uuid, {})[net_hash + "-" + name] = \
                        {'data': data, 'data_tag': stream.get_tag(uuid), 'data_uuid': uuid,
                         't': stream.get_timestamp(uuid)}

            for content in contents.values():
                log.debug(f"[Inspector.send_samples] Sending samples of {net_hash} by direct message, to inspector")
                if not (await self.node.conn.send(self.peer_id,
                                                  channel_trail=DataProps.name_or_group_from_net_hash(net_hash),
                                                  content_type=Msg.STREAM_SAMPLE, content=content)):
                    log.error(f"Failed to send stream sample data to the inspector (hash: {net_hash})")
