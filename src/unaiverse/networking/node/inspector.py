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
from typing import TYPE_CHECKING
from unaiverse.utils.logger import log
from unaiverse.streams.streams import DataProps
from unaiverse.networking.p2p.messages import Msg
from unaiverse.networking.session.sess_msg import WORLD_DISENGAGEMENT

# This import ONLY happens during IDE/Type inspection (node.py imports this file)
if TYPE_CHECKING:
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

    @staticmethod
    def empty_cache() -> dict:
        """The cache of a new inspector, which has received nothing yet."""
        return {"behav": None, "known_streams_count": 0, "all_agents_count": 0}

    def activate(self, peer_id: str) -> None:
        """Starts feeding the inspector that sent INSPECT_ON from this peer.

        Args:
            peer_id: The peer of the inspector.
        """
        self.activated = True
        log.inspector_enabled(True)
        self.peer_id = peer_id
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
        log.misc("Inspector disconnected")

    async def handle_command(self, cmd: str, arg: str | None) -> None:
        """Handles commands received from an inspector node. (async)

        Args:
            cmd: The command string.
            arg: The argument for the command, or None if no argument is provided.
        """
        node = self.node
        log.misc(f"Handling inspector message {cmd}, with arg {arg}")

        if arg is not None and not isinstance(arg, str):
            log.error("Expecting a string argument from the inspector!")
        else:
            if cmd == "ask_to_join_world":
                log.user(f"Inspector asked to join world: {arg}")
                if arg is None:
                    log.error("Missing inspector arguments!")
                else:
                    await node.ask_to_join_world(node_name=arg)
            elif cmd == "ask_to_get_in_touch":
                log.user(f"Inspector asked to get in touch with an agent: {arg}")
                await node.ask_to_get_in_touch(node_name=arg, public=True)
            elif cmd == "leave":
                log.user(f"Inspector asked to leave an agent: {arg}")
                if arg is None:
                    log.error("Missing inspector arguments!")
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
                    log.error("Missing inspector arguments!")
                else:
                    node.hosted.save(arg)
            else:
                log.error(f"Unknown inspector command: {cmd}")

    async def send_status(self) -> None:
        """Sends status updates and data to the connected inspector node. (async)"""
        node = self.node
        hosted = node.hosted

        # Collecting console
        console = log.get_inspector_console()

        # Collecting the HSM
        if self.cache['behav'] != hosted.behav:
            self.cache['behav'] = hosted.behav
            behav = str(hosted.behav)
        else:
            behav = None

        # Collecting status of the HSM
        if hosted.behav is not None:
            _behav = hosted.behav
            state = _behav.get_state().id if _behav.get_state() is not None else None
            action = _behav.get_action().id if _behav.get_action() is not None else None
            behav_status = {'state': state, 'action': action,
                            'state_with_action': _behav.get_state().has_action()
                            if (state is not None) else False}
        else:
            behav_status = None

        # Collecting known agents
        if self.cache['all_agents_count'] != len(hosted.all_agents):
            self.cache['all_agents_count'] = len(hosted.all_agents)

            all_agents_profiles = {k: v.get_all_profile() for k, v in hosted.all_agents.items()}

            # Inspector expects also to have access to the profile of the world,
            # so we patch this thing by adding it here. This is the REMOTE world-host's
            # peer-id (conn.get_world_node_peer_id), NOT our own local world peer-id
            # (node.get_world_peer_id / conn.world_peer_id).
            world_node_peer_id = node.conn.get_world_node_peer_id()
            if hosted.in_world() and world_node_peer_id is not None:
                all_agents_profiles[world_node_peer_id] = hosted.world_profile.get_all_profile()
        else:
            all_agents_profiles = None

        # Collecting known streams info
        if self.cache['known_streams_count'] != len(hosted.known_streams):
            self.cache['known_streams_count'] = len(hosted.known_streams)
            known_streams_props = {(k + "-" + name): v.get_props().to_dict() for k, stream_dict in
                                   hosted.known_streams.items() for name, v in stream_dict.items()}
        else:
            known_streams_props = None

        # Packing console, HSM status, and possibly HSM
        console_behav_status_and_behav = {'console': console,
                                          'behav': behav,
                                          'behav_status': behav_status,
                                          'all_agents_profiles': all_agents_profiles,
                                          'known_streams_props': known_streams_props}

        # Sending console, HSM status, and possibly HSM to the inspector
        if not (await node.conn.send(self.peer_id, channel_trail=None,
                                     content_type=Msg.CONSOLE_AND_BEHAV_STATUS,
                                     content=console_behav_status_and_behav)):
            log.error("Failed to send data to the inspector")

        # Sending stream data (not pubsub) to the inspector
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

                log.debug(f"[Inspector.send_status] Preparing to send stream samples from {net_hash}, {name}")
                content[(peer_id + "|" + name) if peer_id not in my_peer_ids else name] = \
                    {'data': data, 'data_tag': stream.get_tag(), 'data_uuid': None}

            # Checking if there is something valid in this group of streams to send to inspector
            if not something_to_send:
                log.debug(f"[Inspector.send_status] No stream samples to send to inspector for {net_hash}, "
                          f"all internal streams returned None")
                continue

            log.debug(f"[Inspector.send_status] Sending samples of {net_hash} by direct message, to inspector")
            name_or_group = DataProps.name_or_group_from_net_hash(net_hash)
            if not (await node.conn.send(self.peer_id, channel_trail=name_or_group,
                                         content_type=Msg.STREAM_SAMPLE, content=content)):
                log.error(f"Failed to send stream sample data to the inspector (hash: {net_hash})")
