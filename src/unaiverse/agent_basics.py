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
import sys
import time
import json
import torch
import pickle
import asyncio
import uuid as _uuid
from typing import Any
import importlib.resources
from PIL.Image import Image
from unaiverse.clock import clock
from unaiverse.stats import Stats
from unaiverse.custom import Custom
from collections.abc import Callable
from collections.abc import Generator
from unaiverse.utils.logger import log
from unaiverse.hsm.action import Action
from unaiverse.hsm.hsm import HybridStateMachine
from unaiverse.networking.p2p.messages import Msg
from unaiverse.streams.streamproxy import StreamProxy
from unaiverse.networking.node.connpool import NodeConn
from unaiverse.networking.node.profile import NodeProfile
from unaiverse.streams.streams import Stream, BufferedStream
from contextlib import contextmanager, AbstractContextManager
from unaiverse.utils.inspector_events import inspector_events
from unaiverse.networking.session.sess_msg import LOCAL_ERROR
from unaiverse.streams.dataprops import DataProps, StreamType, TensorLabels
from unaiverse.uai import (MAX_INBOX_PEERS, MAX_OUTPUT_BYTES, VIA_BLOCK, VIA_FREETEXT, AnswerOutcome,
                                ReplyEvent, describe_answer, encode_partial, encode_reply, has_fence,
                                interactive_fields, newest_form, parse_message, parts_to_model_text,
                                read_answer, reprompt_person, retry_prompt)
from unaiverse.interaction import Interaction, InteractionManager, InteractionStatus, CompletionReason
from unaiverse.modules.utils import AgentProcessorChecker, ModuleWrapper, HumanModule, has_human_processor
from unaiverse.utils.misc import (GenException, FileTracker, collect_py_files, load_agent_class_in_memory,
                                  pack_py_files, unpack_py_files, prune_to_import_closure, build_unaid)


_STEPWISE_RETRY_TIMEOUT_S = 60.0  # Default budget for a single stepwise computation


class _StepwiseRun:
    """In-flight state of a stepwise computation, parked in the interaction mark."""

    __slots__ = ("gen", "deadline", "started_at", "chunks")

    def __init__(self, gen: Generator, deadline: float, started_at: float) -> None:
        """Initializes the bookkeeping of a stepwise computation.

        Args:
            gen: The generator that runs the computation, one chunk per step.
            deadline: The monotonic time after which the computation is abandoned.
            started_at: The monotonic time the computation started.
        """
        self.gen = gen
        self.deadline = deadline
        self.started_at = started_at
        self.chunks = 0


class AgentBasics:
    """This class contains those methods and properties that are about building the agent, known agents,
    known streams, etc., and no actions at all (see the class "Agent" for actions)."""

    # Role bits (a.k.a. role int): default roles, shared by every possible agent
    ROLE_PUBLIC = 0 << 0  # 00000000 = 0 means "public"
    ROLE_WORLD_MASTER = (1 << 0) | (1 << 1)  # 00000011 = 3 means "world master" (the first bit means "about world")
    ROLE_WORLD_AGENT = (1 << 0) | (0 << 1)  # 00000001 = 1 means "world agent" (the first bit means "about world")
    CUSTOM_ROLES = []

    # How many times a model is asked again, within one turn, for an answer that does not honour the form it
    # was given, and how many seconds are left unspent before the asking interaction expires. Both are
    # class attributes so that a world's role file can tune them for its own models and time budgets.
    UAI_MAX_RETRIES = 2
    UAI_DEADLINE_MARGIN = 15.

    # From role bits (int) to string
    ROLE_BITS_TO_STR = {
        ROLE_PUBLIC: "public_agent",
        ROLE_WORLD_MASTER: "world_master",
        ROLE_WORLD_AGENT: "world_agent",
    }

    # From role string to bits (int)
    ROLE_STR_TO_BITS = {
        "public_agent": ROLE_PUBLIC,
        "world_master": ROLE_WORLD_MASTER,
        "world_agent": ROLE_WORLD_AGENT,
    }

    # The two tables above are shared by every agent of the process and augment_roles() rewrites them in place at
    # every join. The custom roles are always built on these untouched copies of the default roles. Building them
    # on the live tables kept the roles of the world visited before: a role name found in both worlds kept its old
    # bits, and the role bits of the new world were then shown with the names of the old one.
    BASE_ROLE_BITS_TO_STR = dict(ROLE_BITS_TO_STR)
    BASE_ROLE_STR_TO_BITS = dict(ROLE_STR_TO_BITS)

    # Types of badges
    BADGE_TYPES = {'completed', 'attended', 'intermediate', 'pro'}

    # The type associated to a human: it is not exploited at a node-level, only at agent level
    HUMAN = "human"  # Human agent

    # Set on the agent while it is in a world (see take_world_class)
    __own_class: type | None = None  # Its class out of the world
    __own_attributes: frozenset = frozenset()  # The names of the attributes it had before joining
    __world_class: type | None = None  # The class of its role in the world
    __on_public_side = False  # Which of the two classes it has now (see side)

    def __init__(self,
                 proc: ModuleWrapper | torch.nn.Module | Callable | str | None,
                 proc_inputs: list[StreamType | str] | None = None,
                 proc_outputs: list[StreamType | str] | None = None,
                 proc_opts: dict | None = None,
                 merge_flat_stream_labels: bool = False,
                 buffer_generated: bool = False,
                 buffer_generated_by_others: str = "none",
                 world_folder: str | None = None,
                 policy_filter: Callable | None = None,
                 policy_filter_lone_wolf: Callable | None = None) -> None:
        """Create a new agent.

        Args:
            proc: The processing module (e.g., a neural network) for the agent. Can be None (or string 'human').
            proc_inputs: list of DataProps defining the expected inputs for processor (if None it will be guessed).
            proc_outputs: list of DataProps defining the expected outputs from processor (if None it will be guessed).
            proc_opts: A dictionary of options for the processor.
            merge_flat_stream_labels: If True, merges flat stream labels across all owned streams.
            buffer_generated: If True, generated streams will be buffered.
            buffer_generated_by_others: If set to "one" or "all", streams generated by other agents will be buffered
                ("one" per peer or "all"). If set to "none", no buffering will happen (default).
            world_folder: World only. Folder where the world data is (role files, represented by *.json behavior files).
            policy_filter: The name of a method of the Agent class or a function that implements a
                policy filtering function, overriding what the action-selection-policy decided (when in a world).
            policy_filter_lone_wolf: Same as policy_filter, but for the public network.
        """

        # Agent-related features
        self.behav: HybridStateMachine  # HSM that describes the agent behavior in the private/world net
        self.behav_lone_wolf: HybridStateMachine  # HSM that describes the agent behavior in public net
        self.behav_wildcards = {}
        self.proc = proc
        self.proc_updated_since_last_save = False
        self.proc_inputs = proc_inputs
        self.proc_outputs = proc_outputs
        self.proc_opts = proc_opts
        self.proc_last_inputs = None
        self.proc_last_outputs = None
        self.proc_human_peer_id_to_interaction = {}

        # Last interactive form received from each peer, with the time it arrived, so that what this agent
        # writes next can be encoded as an answer to it. It is conversation memory, not node state: it is
        # never saved nor restored.
        self.uai_inbox = {}
        self.uai_writing_to = None  # Who a person at a keyboard is writing to, when there is one
        self.proc_optional_inputs: list[dict] | None = None  # Must be None to be filled later: do not put an empty list
        self.proc_net_hash: dict[str, None | str] = {'public': None, 'private': None}
        self.proc_in_net_hash: dict[str, None | str] = {'public': None, 'private': None}
        self.merge_flat_stream_labels = merge_flat_stream_labels
        self.buffer_generated = buffer_generated
        self.buffer_generated_by_others = buffer_generated_by_others
        self.world_folder = world_folder
        self.policy_filter = policy_filter
        self.policy_filter_opts = {}
        self.policy_filter_lone_wolf = policy_filter_lone_wolf
        self.policy_filter_lone_wolf_opts = {}
        self.clock = clock  # Backward compatibility

        if self.buffer_generated_by_others not in {"one", "all", "none"}:
            raise GenException("Param buffer_generated_by_others can be set to 'one', 'all', or 'none' only.")

        # Streams
        self.known_streams = {}  # All streams that are known to this agent, organized by net hash
        self.owned_streams = {}  # The streams that are generated/offered by this agent, organized by net hash
        self.env_streams = {}  # The owned streams that come from environmental sources (e.g., a camera), by net hash
        self.proc_streams = {}  # The owned streams that are generated by the agent's processor, organized by net hash
        self.proc_in_streams = {}  # The owned streams that are input to the agent's processor, organized by net hash
        self.known_streams_by_user_hash = {}  # From peer_id:name to stream object
        self.owned_streams_by_user_hash = {}  # From stream name to stream object
        self.env_streams_by_user_hash = {}  # From peer_id:name to stream object
        self.proc_streams_by_user_hash = {}  # From peer_id:name to stream object
        self.proc_in_streams_by_user_hash = {}  # From peer_id:name to stream object
        self.compat_in_streams: list[set] = []  # Streams compatible with the processor input (dynamically set)
        self.compat_out_streams: list[set] = []  # Streams compatible with the processor output (dynamically set)

        # Agents, world masters, expected world masters
        self.all_agents: dict[str, NodeProfile] = {}  # ID -> profile (all types of agent)
        self.public_agents: dict[str, NodeProfile] = {}  # ID -> profile of agents talking in public manner
        self.world_agents: dict[str, NodeProfile] = {}  # ID -> profile of all agents living in this world
        self.world_masters: dict[str, NodeProfile] = {}  # ID -> profile of all master-agents living in this world
        self.human_agents: dict[str, NodeProfile] = {}  # ID -> profile (human agents)
        self.artificial_agents: dict[str, NodeProfile] = {}  # ID -> profile (artificial agent)
        self.world_profile = None
        self.world_role_fsms = None  # Dict role -> FSM (JSON string), delivered by the world's grant bundle
        self.is_world = False  # If this instance is about a world: it will be discovered at creation time
        self.last_sent_interaction = None

        # World specific attributes (they are only used if this agent is actually a world)
        self.packed_agent_files: str = ""
        self.role_to_behav = {}
        self.agent_badges: dict[str, list[dict]] = {}  # Peer_id -> collected badges for other agents
        self.role_changed_by_world: bool = False
        self.received_address_update: bool = False

        # Internal properties about the way streams are used
        self.last_buffered_peer_id_to_info = {}  # If buffering was turned on
        self.last_buffered_id_counter = 0
        self.last_ref_uuid = None
        self.overridden_action_step = None
        self.locked_set_proc_input = False

        # Stats
        self.stats: Stats | None = None

        # Information inherited from the node that hosts this agent
        self.node_name = "unk"
        self.node_conn = None
        self.node_profile = None
        self.node_ask_to_get_in_touch_fcn: Callable | None = None
        self.node_purge_fcn: Callable | None = None
        self.node_identity_dir = ''

        # Utilities (keep the "__" prefix, or they will be cleared on world leaving!)
        self.__proc_in_streams_by_user_hash_pub = {}
        self.__proc_streams_by_user_hash_pub = {}
        self.__env_streams_by_user_hash_pub = {}
        self.__proc_in_streams_by_user_hash_prv = {}
        self.__proc_streams_by_user_hash_prv = {}
        self.__env_streams_by_user_hash_prv = {}

        # Checking and filling (guessing) missing processor-related info (proc_inputs and proc_outputs)
        # and allocating a dummy processor if it was not specified (if None)
        AgentProcessorChecker(self)

        # Whether the inputs of the processor that have a default value may go without fresh data when a request runs
        # an action that needs stdin (see Agent.process): True for a person, whose message fills only some of them
        # (text, image, file). Set here, from the processor given at construction, and kept when the processor is
        # changed later (e.g. the AI mode of the browser, which also marks the node as an agent): it can be set by hand
        self.proc_defaults_have_priority = self.proc is not None and isinstance(self.proc.module, HumanModule)

        # The stream_hash of compatible streams for each data_props are stored in a set
        self.compat_in_streams = [set() for _ in range(len(self.proc_inputs))] \
            if self.proc_inputs is not None else []
        self.compat_out_streams = [set() for _ in range(len(self.proc_outputs))] \
            if self.proc_outputs is not None else []

        # Interaction Manager, stdin/stdout
        assert isinstance(self.proc_optional_inputs, list)
        self.im = InteractionManager(self, max_interactions=Custom.MAX_INTERACTIONS)

        # What the send queues report about each peer we send to (see on_send_event): peer ID -> {"state": "ok" |
        # "failing" | "dropped", "refused", "dropped", "last_written_seq", "last_error", "last_change"}
        self.send_status: dict[str, dict] = {}

        # The messages larger than a chunk on their way, both directions (see on_transfer_progress): (peer ID, "send" |
        # "receive", seq) -> {"done", "total", "kind", "files", "attempt", "time"}; a message leaves at 100% or dropped
        self.transfers: dict[tuple[str, str, int], dict] = {}
        self.stdin = StreamProxy(replace_none_samples_with=[item["default_value"] if item["has_default"] else None
                                                            for item in self.proc_optional_inputs])
        self.stdtar = StreamProxy()
        self.stdext = StreamProxy()
        self.stdout = StreamProxy()

        # Loading default public HSM
        if hasattr(self, "process"):  # Trick to distinguish if this is an Agent or a World (both sons of this class)
            self.is_world = False

            # Public HSM: safe way to load a file packed in a pip package
            self.behav_lone_wolf = HybridStateMachine(self, policy=self.policy_default)
            utils_path = importlib.resources.files("unaiverse.utils")
            json_file = utils_path.joinpath("public.json")
            file = json_file.open()
            self.behav_lone_wolf.load(file)
            file.close()
            self.set_policy_filter(self.policy_filter_lone_wolf, public=True)

            # PrivatE HSM: Setting an empty HSM as default is not provided (private/world)
            self.__set_empty_world_behavior()

        else:
            self.is_world = True
            if self.world_folder is None:
                raise GenException("No world folder was indicated (world_folder argument)")

    def take_world_class(self, role_class: type) -> None:
        """Gives to this agent the class of its role in a world, at the join or at a change of role.

        The agent stays the same object. The constructor of the role runs on it, to create the attributes of the role:
        an attribute that the agent already has keeps its value. The ones of the previous role that the new one does not
        have go away.

        Args:
            role_class: The class of the role (the WAgent of the received files).
        """
        class_before, before = self.__class__, dict(vars(self))
        own_class = self.__own_class or class_before
        own_attributes = self.__own_attributes or frozenset(before)
        try:
            self.__keep_attributes(own_attributes)

            # The class of the role alone: the constructor of the user's class already ran, and may want arguments
            self.__class__ = role_class
            self.__init__(proc=None)

            # What the world does not override is then the one of the user's class, and not of Agent
            self.__class__ = type(role_class.__name__, (role_class, own_class), {"__module__": role_class.__module__})
        except Exception:
            self.__class__ = class_before
            vars(self).clear()
            vars(self).update(before)
            raise
        for name, value in before.items():
            if hasattr(self, name):
                vars(self)[name] = value
        self.__own_class, self.__own_attributes, self.__world_class = own_class, own_attributes, self.__class__
        self.__set_side(self.__on_public_side)

    def drop_world_class(self) -> None:
        """Gives back to this agent its own class, when it leaves a world: of its attributes, only the ones that it had
        before joining stay, and the behavior, the statistics and the profile of the world go away."""
        if self.__own_class is not None:
            self.__class__ = self.__own_class
            self.__keep_attributes(self.__own_attributes)
        self.__set_empty_world_behavior()
        self.stats = Stats(is_world=False)
        self.world_profile = None
        self.world_role_fsms = None

    @contextmanager
    def side(self, public: bool) -> Generator[None, None, None]:
        """In a world, runs what is in the "with" block with the methods of the agent's own class (public side) or with
        the ones of the world (private side, the default out of any block). Out of a world, nothing changes.

        Use it where nothing else can use the agent at the same time: in a tick, or in an operation of the node on the
        agent (Node._agent_op).

        Args:
            public: True for the public side.
        """
        side_before = self.__on_public_side
        self.__set_side(public)
        try:
            yield
        finally:
            self.__set_side(side_before)

    def side_of(self, peer_id: str) -> AbstractContextManager:
        """The side (see side) of what is about a peer.

        Args:
            peer_id: The peer.

        Returns:
            The context manager to use in a "with".
        """
        return self.side(public=peer_id in self.public_agents or self.node_conn.is_public(peer_id))

    def stepwise(self, interaction: Interaction | None, make_gen: Callable[..., Generator], /, *args: Any,
                 retry_timeout: float = _STEPWISE_RETRY_TIMEOUT_S, **kwargs: Any) -> tuple[bool, Any]:
        """Run a generator-based computation one chunk per tick across HSM retries.

        Usage inside an @action body:
            done, result = self.stepwise(interaction, core_gen_factory, arg1, kw=...)
            if not done:
                return False          # pedantic retry: the node loop keeps pumping
            ... apply result on the main task ...

        make_gen(*args, **kwargs) must build a fresh generator whose return value is the
        result of the computation; every yield marks a chunk boundary. The first call
        builds the generator, makes the action pedantic so that returning False means
        "retry next tick", and advances ONE chunk; each later call advances one more
        chunk, returning (False, None) until the generator returns, then (True, result).
        Everything runs on the main task: no threads, no concurrency, just cooperative
        slicing, so the pump latency is bounded by the longest single chunk.

        The retry budget travels in the mark as a deadline: past it, the poll cleans up
        and raises, which the @action wrapper turns into a single discard. A chunk that
        raises is cleaned up and re-raised the same way.

        Contract for the generator: self-contained compute in short chunks (each chunk
        inflates the tick it runs in); never yield while holding a thread-global mode
        (e.g. inside torch.no_grad(): enter and exit it within the chunk); re-runnable
        from scratch (a discarded interaction abandons the generator, and a later
        trigger calls make_gen again); any state flipped on shared objects (e.g. the
        model train/eval mode) must be restored in a finally block, which also runs when
        an abandoned generator is garbage-collected. Only viable on single-step actions
        or from step >= 1 of a multi-step interaction (a False at step 0 of a multi-step
        is discarded regardless of pedantic).

        With interaction=None (direct call from code) the generator is drained inline,
        blocking, like the plain synchronous function it wraps.
        """
        if interaction is None:
            gen = make_gen(*args, **kwargs)
            while True:
                try:
                    next(gen)
                except StopIteration as stop:
                    return True, stop.value
        if retry_timeout <= 0.:
            raise GenException("stepwise retry_timeout must be > 0")

        run = interaction.get_mark()
        if run is None:
            action_ref = interaction.action_ref
            assert isinstance(action_ref, Action)
            if not action_ref.is_pedantic():
                action_ref.set_timeout(retry_timeout)  # So that returning False means retry
            now = time.perf_counter()
            run = _StepwiseRun(make_gen(*args, **kwargs), now + retry_timeout, now)
            interaction.set_mark(run)
        assert isinstance(run, _StepwiseRun)

        if time.perf_counter() >= run.deadline:

            # Budget exhausted: give up in a single discard. The abandoned generator is
            # collected once the mark is gone, running its finally cleanup.
            self._finish_stepwise(interaction, healthy=False)
            raise GenException(f"Stepwise computation exceeded its retry budget "
                               f"({run.deadline - run.started_at:.0f} s, "
                               f"{run.chunks} chunks done)")

        try:
            next(run.gen)
        except StopIteration as stop:
            self._finish_stepwise(interaction, healthy=True)
            log.misc(f"Stepwise computation completed: {run.chunks} chunks in "
                     f"{time.perf_counter() - run.started_at:.2f} s")
            return True, stop.value
        except Exception:
            self._finish_stepwise(interaction, healthy=False)
            raise  # -> @action wrapper -> False -> non-pedantic -> discarded in one shot

        run.chunks += 1
        return False, None

    def set_node_info(self, conn: NodeConn, profile: NodeProfile,
                      ask_to_get_in_touch_fcn: Callable, purge_fcn: Callable,
                      node_identity_dir: str) -> bool:
        """Set the required information from the node that hosts this agent.

        Args:
            conn: The connection pool manager from the node.
            profile: The profile of the hosting node.
            ask_to_get_in_touch_fcn: The function to call to request getting in touch with another peer.
            purge_fcn: The function to call to purge (kill/disconnect) a connection.
            node_identity_dir: The folder where the node identity files are stored.

        Returns:
            True upon successful setup.
        """

        # Getting basic references
        self.node_conn = conn
        self.node_profile = profile
        self.node_name = profile.get_static_profile()['node_name']
        self.node_ask_to_get_in_touch_fcn = ask_to_get_in_touch_fcn
        self.node_purge_fcn = purge_fcn
        self.node_identity_dir = node_identity_dir

        # Checking if human, marking the node
        assert self.proc is None or isinstance(self.proc, ModuleWrapper)  # It is None in worlds!
        if self.proc is not None and isinstance(self.proc.module, HumanModule):
            self.node_profile.get_static_profile()["node_type"] = self.HUMAN

        # Adding peer_id information into the already existing stream data (if any)
        # (initially marked with generic wildcards like <public_peer_id>, ...)
        net_hashes = list(self.known_streams.keys())
        for net_hash in net_hashes:
            if net_hash.startswith("<public_peer_id>") or net_hash.startswith("<private_peer_id>"):
                stream_dict = self.known_streams[net_hash]
                for stream_obj in stream_dict.values():
                    self.add_stream(stream_obj, owned=True)  # This will also re-add streams using the node clock

        # Removing place-holder streams
        for peer_id in ["<public_peer_id>", "<private_peer_id>"]:
            to_remove = []
            for net_hash in self.known_streams.keys():
                if DataProps.peer_id_from_net_hash(net_hash) == peer_id:
                    for _name, _stream in self.known_streams[net_hash].items():
                        to_remove.append((net_hash, _name))

            # Removing
            for (net_hash, name) in to_remove:
                user_hash = DataProps.user_hash_from_net_hash(net_hash, name)
                del self.known_streams[net_hash][name]
                if len(self.known_streams[net_hash]) == 0:
                    del self.known_streams[net_hash]
                if user_hash in self.known_streams_by_user_hash:
                    del self.known_streams_by_user_hash[user_hash]

                # Removing all the owned streams (environment and processor streams are of course "owned")
                if net_hash in self.owned_streams:
                    if name in self.owned_streams[net_hash]:
                        del self.owned_streams[net_hash][name]
                        if len(self.owned_streams[net_hash]) == 0:
                            del self.owned_streams[net_hash]
                if user_hash in self.owned_streams_by_user_hash:
                    del self.owned_streams_by_user_hash[user_hash]
                if net_hash in self.env_streams:
                    if name in self.env_streams[net_hash]:
                        del self.env_streams[net_hash][name]
                        if len(self.env_streams[net_hash]) == 0:
                            del self.env_streams[net_hash]
                if user_hash in self.env_streams_by_user_hash:
                    del self.env_streams_by_user_hash[user_hash]
                if net_hash in self.proc_streams:
                    if name in self.proc_streams[net_hash]:
                        del self.proc_streams[net_hash][name]
                        if len(self.proc_streams[net_hash]) == 0:
                            del self.proc_streams[net_hash]
                if user_hash in self.proc_streams_by_user_hash:
                    del self.proc_streams_by_user_hash[user_hash]
                if net_hash in self.proc_in_streams:
                    if name in self.proc_in_streams[net_hash]:
                        del self.proc_in_streams[net_hash][name]
                        if len(self.proc_in_streams[net_hash]) == 0:
                            del self.proc_in_streams[net_hash]
                if user_hash in self.proc_in_streams_by_user_hash:
                    del self.proc_in_streams_by_user_hash[user_hash]
                self.__proc_streams_by_user_hash_pub.pop(user_hash, None)
                self.__proc_streams_by_user_hash_prv.pop(user_hash, None)
                self.__proc_in_streams_by_user_hash_pub.pop(user_hash, None)
                self.__proc_in_streams_by_user_hash_prv.pop(user_hash, None)
                self.__env_streams_by_user_hash_pub.pop(user_hash, None)
                self.__env_streams_by_user_hash_prv.pop(user_hash, None)
                log.misc(f"Successfully removed known stream with network hash {net_hash}, stream name: {name}")

        # World only: loading action files and refactoring (or building) JSON files of the different roles.
        # This where the world guesses roles.
        if self.is_world:
            assert self.world_folder is not None

            # Check role-JSON files in the world folder
            role_json_tracker = FileTracker(self.world_folder, ext=".json")

            # This usually does nothing, but if you like to dynamically create JSON files, overload this method
            self.create_behav_files()

            # Loading and refactoring roles and behaviors
            self.load_and_refactor_action_file_and_behav_files(force_save=role_json_tracker.something_changed())

            # Building combination of default roles (considering public, world_agent, world_master default roles), and
            # agent/world specific roles
            self.augment_roles()

        # Creating streams associated to the processor input (right now we assume there is no need to buffer them)
        self.create_proc_input_streams(buffered=False)

        # Creating streams associated to the processor output
        self.create_proc_output_streams(buffered=self.buffer_generated)

        # Updating node profile by indicating the processor-related streams
        self.update_streams_in_profile()

        # Blocking stdin for humans
        if has_human_processor(self):
            self.set_default_stdin_binding(public=True)
            self.stdin.disable()
            self.set_default_stdin_binding(public=False)
            self.stdin.disable()

        return True

    def get_connection_pool_manager(self) -> NodeConn:
        """Gets the connection pool manager (the NodeConn coordinator) of the node.

        Returns:
            The NodeConn of the node.
        """
        return self.node_conn

    def set_default_stdin_binding(self, public: bool | None = None) -> None:
        """Set default bindings for the stdin."""

        if (public is not None and not public) or (public is None and self.behaving_in_world()):
            self.stdin.bind(self.__proc_in_streams_by_user_hash_prv, uuid=Custom.SYSTEM_INTERACTION_UUID)

        if (public is not None and public) or (public is None and not self.behaving_in_world()):
            self.stdin.bind(self.__proc_in_streams_by_user_hash_pub, uuid=Custom.SYSTEM_INTERACTION_UUID)

    def set_default_stream_binding(self, public: bool | None = None) -> None:
        """Set default bindings for the stdin, stdtar, stdext, stdout stream proxies."""

        if (public is not None and not public) or (public is None and self.behaving_in_world()):
            self.stdin.bind(self.__proc_in_streams_by_user_hash_prv, uuid=Custom.SYSTEM_INTERACTION_UUID)
            self.stdtar.bind({}, uuid=Custom.SYSTEM_INTERACTION_UUID)
            self.stdext.bind(self.__env_streams_by_user_hash_prv, uuid=Custom.SYSTEM_INTERACTION_UUID)
            self.stdout.bind(self.__proc_streams_by_user_hash_prv, uuid=Custom.SYSTEM_INTERACTION_UUID)

        if (public is not None and public) or (public is None and not self.behaving_in_world()):
            self.stdin.bind(self.__proc_in_streams_by_user_hash_pub, uuid=Custom.SYSTEM_INTERACTION_UUID)
            self.stdtar.bind({}, uuid=Custom.SYSTEM_INTERACTION_UUID)
            self.stdext.bind(self.__env_streams_by_user_hash_pub, uuid=Custom.SYSTEM_INTERACTION_UUID)
            self.stdout.bind(self.__proc_streams_by_user_hash_pub, uuid=Custom.SYSTEM_INTERACTION_UUID)

    def get_default_stdin_bindings(self, public: bool | None = None) -> dict:
        """Returns the streams that are bind by default on the stdin."""
        if (public is not None and not public) or (public is None and self.behaving_in_world()):
            return self.__proc_in_streams_by_user_hash_prv

        if (public is not None and public) or (public is None and not self.behaving_in_world()):
            return self.__proc_in_streams_by_user_hash_pub
        return {}

    def get_default_stream_bindings(self, public: bool | None = None) -> tuple[dict, dict, dict, dict]:
        """Returns the streams that are bind by default on the standard streams (stdin, stdtar, stdext, stdout)."""
        if (public is not None and not public) or (public is None and self.behaving_in_world()):
            return (self.__proc_in_streams_by_user_hash_prv, {},
                    self.__env_streams_by_user_hash_prv, self.__proc_streams_by_user_hash_prv)

        if (public is not None and public) or (public is None and not self.behaving_in_world()):
            return (self.__proc_in_streams_by_user_hash_pub, {},
                    self.__env_streams_by_user_hash_pub, self.__proc_streams_by_user_hash_pub)
        return {}, {}, {}, {}

    def get_proc_output_net_hash(self, public: bool = True) -> str | None:
        """Return the network hash of the processor output streams.

        Args:
            public: If True, returns the public net hash, otherwise the private one.

        Returns:
            The network hash string, or None if not yet set.
        """
        return self.proc_net_hash['public'] if public else self.proc_net_hash['private']

    def get_proc_input_net_hash(self, public: bool = True) -> str | None:
        """Return the network hash of the processor input streams.

        Args:
            public: If True, returns the public net hash, otherwise the private one.

        Returns:
            The network hash string, or None if not yet set.
        """
        return self.proc_in_net_hash['public'] if public else self.proc_in_net_hash['private']

    def prepare_stdin_if_human(self, public: bool, peer_id: str) -> tuple[str, int]:
        """Prepares the stdin of a human agent to receive what the person writes to a peer.

        Args:
            public: True when writing on the public network, False in the world.
            peer_id: The peer the person is writing to.

        Returns:
            The pair (uuid, data_tag) to use when setting the data into the stdin.
        """
        self.set_default_stdin_binding(public)

        # Who this person is writing to, taken before the world swap below: it is what tells an answer to a
        # form apart from a message meant for somebody else
        self.uai_writing_to = peer_id

        # Zero-step: if we are in a world, the peer ID used for indexing the interaction cache is the world peer ID
        peer_id = peer_id if public else self.node_conn.get_world_node_peer_id()

        # First of all, clearing residuals of interactions that were completed in the past
        to_remove = []
        for _peer_id, _interaction in self.proc_human_peer_id_to_interaction.items():
            if _interaction.is_completed():
                to_remove.append(_peer_id)
        for _peer_id in to_remove:
            del self.proc_human_peer_id_to_interaction[_peer_id]

        # Getting existing interaction or defaulting to the system one
        if peer_id in self.proc_human_peer_id_to_interaction:
            interaction = self.proc_human_peer_id_to_interaction[peer_id]
            uuid = interaction.uuid
        else:
            interaction = None
            uuid = Custom.SYSTEM_INTERACTION_UUID

        # Getting data tag
        if interaction is not None and interaction.stdin_streams is not None and len(interaction.stdin_streams) > 0:
            self.stdin.bind(interaction.stdin_streams, uuid=interaction.uuid)
            tag = self.stdin.get_tag()
            self.set_default_stdin_binding(public)
        else:
            tag = self.stdin.get_tag()

        return uuid, tag

    @staticmethod
    def generate_id() -> str:
        """Generate a random 8-character hexadecimal ID string.

        Returns:
            An 8-character hexadecimal string.
        """
        return _uuid.uuid4().hex[0:8]

    def inject_received_interaction(self, sender: str, interaction_dict: dict) -> None:
        """Registers an interaction received from a peer, linking it to its action in the behavior.

        Args:
            sender: The peer that sent the interaction.
            interaction_dict: The interaction, as received (a dictionary).
        """

        # Creating the interaction object
        interaction = Interaction.from_dict(interaction_dict)

        # The requester is written by who sends the request: it must be the (verified) sender, not somebody else
        if interaction.requester != sender:
            log.error(f"Dropping a request of {sender} in the name of {interaction.requester}")
            return

        # Marking
        public = sender in self.public_agents

        # Also register with the HSM for action selection
        behav = self.behav_lone_wolf if public else self.behav
        assert isinstance(behav, HybridStateMachine)

        if (interaction.action_name is not None and len(interaction.action_name) > 0 and
                not behav.request_action(interaction)):  # Here the interaction links to action (IM does not do this!)
            log.error(f"Cannot enqueue a received interaction!")
        else:

            # Register with the InteractionManager
            log.misc(f"Registering received interaction for action "
                     f"{interaction.action_name}")

            # The partner follows the conversation: the turns this agent takes on its own go to the public peer whose
            # request it accepted last
            if self.im.register_received(interaction, public) and public:
                self.set_lone_wolf_partner(sender)

    async def reject_received_interaction(self, sender: str, interaction_dict: dict) -> None:
        """Tells the sender of an interaction that it was not accepted, instead of dropping it silently (async).

        The sender's interaction completes at once with reason REJECTED, so the action waiting for it goes on instead
        of waiting for its timeout. Used when there is no room for it (in the interaction manager, or among the
        messages waiting for the end of a running action).

        Args:
            sender: The peer that sent the interaction.
            interaction_dict: The interaction, as received (a dictionary).
        """
        my_public_peer_id, my_private_peer_id = self.get_peer_ids()
        status = {'status_generated_by': my_public_peer_id if sender in self.public_agents else my_private_peer_id,
                  'uuid': interaction_dict.get('uuid') if isinstance(interaction_dict, dict) else None,
                  'status': InteractionStatus.COMPLETED.value,
                  'completion_reason': CompletionReason.REJECTED.value,
                  'destination_state': None,
                  'data_tags': None}
        inspector_events.add_message("msg_out", sender, Msg.INTERACTION_STATUS, status)
        if not (await self.node_conn.send(sender, channel_trail=None, content=status,
                                          content_type=Msg.INTERACTION_STATUS)):
            log.error(f"Could not tell {sender} that its interaction was rejected")

    def set_lone_wolf_partner(self, peer_id: str | None) -> None:
        """Points the <partner> wildcard of the lone-wolf behavior at a public peer (agents that are not a person).

        The partner is where the turns this agent takes on its own are sent (the default public behavior sends them to
        <partner>); the answers to requests go to whoever asked, whatever the partner. It is the public peer that got
        in touch last (dialing or dialed), then the one whose request was accepted last; when it leaves, the public
        peer that got in touch last among the others.

        A person decides whom they write to, so the partner of a person's agent is left to whoever drives it: the
        browser sets it to the peer the person writes to at every message (the Forward command of Node.js), with many
        chats open; the interactive mode of node.py sets it to the peer of the console. Nothing is changed here then.

        Args:
            peer_id: A public peer, or None to put the placeholder back (a send to it then fails cleanly).
        """
        behav = getattr(self, "behav_lone_wolf", None)
        if behav is None or self.is_human():
            return
        value = peer_id if peer_id is not None else Custom.PARTNER_WILDCARD
        wildcards = behav.get_wildcards()
        if Custom.PARTNER_WILDCARD not in wildcards or wildcards[Custom.PARTNER_WILDCARD] == value:
            return
        behav.update_wildcard(Custom.PARTNER_WILDCARD, value)
        behav.apply_wildcards()

    @staticmethod
    def build_augmented_roles_dictionaries(custom_roles: list[str] | set[str]) -> tuple[dict[int, str], dict[str, int]]:
        """Augment the custom roles (role1, role2, etc.) with the default ones (public, world_master, etc.), generating
        all the mixed roles (world_master~role1, world_master~role2, ...)"""

        role_bits_to_str = dict(AgentBasics.BASE_ROLE_BITS_TO_STR)
        role_str_to_bits = dict(AgentBasics.BASE_ROLE_STR_TO_BITS)

        # Both Agent and World: Fusing basic roles and custom roles
        if len(custom_roles) > 0:
            if len(custom_roles) > 30:  # Safe value, could be increased
                log.critical("Maximum number of custom role overcame (max is 30)")
            for i, role_str in enumerate(custom_roles):
                role_int = 1 << (i + 2)  # 000000100, then 00001000, etc. (recall that the first two bits are reserved)
                role_str_to_bits[role_str] = role_int
                role_bits_to_str[role_int] = role_str

        # Both Agent and World: Augmenting roles
        roles_not_to_be_augmented = {AgentBasics.ROLE_PUBLIC,
                                     AgentBasics.ROLE_WORLD_AGENT,
                                     AgentBasics.ROLE_WORLD_MASTER}
        role_bits_to_str_original = {k: v for k, v in role_bits_to_str.items()}
        for role_int, role_str in role_bits_to_str_original.items():
            if role_int not in roles_not_to_be_augmented and "~" not in role_str:
                for role_base_int in {AgentBasics.ROLE_WORLD_AGENT, AgentBasics.ROLE_WORLD_MASTER}:
                    augmented_role_int = role_base_int | role_int
                    augmented_role_str = role_bits_to_str[role_base_int] + "~" + role_str
                    if augmented_role_str not in role_str_to_bits:
                        role_str_to_bits[augmented_role_str] = augmented_role_int
                        role_bits_to_str[augmented_role_int] = augmented_role_str

        return role_bits_to_str, role_str_to_bits

    def augment_roles(self,
                      role_bits_to_str: dict[int, str] | None = None,
                      role_str_to_bits: dict[str, int] | None = None) -> None:
        """Augment the custom roles (role1, role2, etc.) with the default ones (public, world_master, etc.), generating
        all the mixed roles (world_master~role1, world_master~role2, ...)"""

        if role_bits_to_str is None or role_str_to_bits is None:
            role_bits_to_str, role_str_to_bits = AgentBasics.build_augmented_roles_dictionaries(self.CUSTOM_ROLES)

        self.ROLE_BITS_TO_STR.clear()
        for k, v in role_bits_to_str.items():
            self.ROLE_BITS_TO_STR[k] = v
        self.ROLE_STR_TO_BITS.clear()
        for k, v in role_str_to_bits.items():
            self.ROLE_STR_TO_BITS[k] = v

    async def clear_world_related_data(self, world_peer_id: str) -> None:
        """Destroy all the cached information that is about a world (useful when leaving a world) (async)."""

        # Clearing status variables
        self.reset_agent_status_attrs()

        # Clear/reset
        await self.__remove_all_world_private_streams()
        await self.__remove_all_world_related_agents()
        if world_peer_id in self.proc_human_peer_id_to_interaction:
            del self.proc_human_peer_id_to_interaction[world_peer_id]
        self.node_conn.reset_rendezvous_tag()
        await self.node_conn.unsubscribe(world_peer_id, channel=f"{world_peer_id}::ps:rv")  # Special rendezvous (ps:rv)

        # Back to the default roles: the role tables and the custom roles were the ones of the world until now
        self.CUSTOM_ROLES.clear()
        self.augment_roles()

    def load_and_refactor_action_file_and_behav_files(self, force_save: bool = False) -> None:
        """This method is called when building a world object. It loads the behavior files and refactors them.
        It loads the action file agent.py. It checks consistency between the agent action files agent.py and the roles
        in the behavior files.

            Args:
                force_save: Boolean to force the saving of the JSON and of a "pdf" folder with the PDFs of the state
                    machines.
        """

        # World only: the world discovers CUSTOM_ROLES from the JSON files in the world folder
        if self.world_folder is not None and self.is_world:

            # Guessing roles from the list of JSON files
            listdir = os.listdir(self.world_folder)  # Do this only once
            listdir.sort()  # Keep it stable
            self.CUSTOM_ROLES = [os.path.splitext(f)[0] for f in listdir
                                 if os.path.isfile(os.path.join(self.world_folder, f))
                                 and f.lower().endswith(".json")]
            if len(self.CUSTOM_ROLES) == 0:
                raise GenException(f"No world-role files (*.json) were found in the world folder {self.world_folder}")

            # Default behaviors (getting roles, that are the names of the files with extension "json")
            default_behav_files = [os.path.join(self.world_folder, f) for f in listdir
                                   if os.path.isfile(os.path.join(self.world_folder, f)) and
                                   f.lower().endswith(".json")]

            # Loading Python files in the "world" folder
            try:
                self.packed_agent_files = pack_py_files(collect_py_files(self.world_folder,
                                                                         exclude_dirs={'pdf', 'stats'}))
            except Exception as e:
                raise GenException(f'Error while reading the agent-related python files in {self.world_folder} [{e}]')

            # Loading and refactoring behaviors
            agent_files = unpack_py_files(self.packed_agent_files)

            # We keep the compatibility with the case of a single agent.py
            if len(self.CUSTOM_ROLES) > 0:
                found = 0
                found_agent_py = False
                for role in self.CUSTOM_ROLES:
                    for file_name in agent_files.keys():
                        if file_name == "agent.py":
                            found_agent_py = True
                        if file_name == f"{role}.py":
                            found += 1
                            break
                if found != len(self.CUSTOM_ROLES):
                    if found_agent_py:
                        code_content = agent_files["agent.py"]
                        stats_source = agent_files.get('stats.py')

                        # All roles go to the content of agent.py; stats.py (when present)
                        # must survive the rewrite, since it now travels inside the bundle
                        agent_files = {f"{k}.py": code_content for k in self.CUSTOM_ROLES}
                        if stats_source is not None:
                            agent_files['stats.py'] = stats_source
                    else:
                        raise GenException(f'Mismatching JSON-file roles and .py files in {self.world_folder}')

            for role, default_behav_file in zip(self.CUSTOM_ROLES, default_behav_files):
                dummy_agent_memory_finder = None

                try:

                    # Creating a dummy agent which supports the actions of the following state machines
                    try:
                        role_class, dummy_agent_memory_finder = load_agent_class_in_memory(agent_files, role)
                        dummy_agent = role_class(proc=None)
                        loaded_roles = dummy_agent.CUSTOM_ROLES
                        dummy_agent.CUSTOM_ROLES = self.CUSTOM_ROLES
                    except Exception as e:
                        raise GenException(f'Unable to create a valid dummy agent object for agent with role {role} '
                                           f'[{e}]')

                    # Checking if the roles you wrote in agent.py are coherent with the JSON files in this folder;
                    # most agents declare no roles at all (they inherit the world's ones by the injection above),
                    # so the check only applies when the agent code takes a stance, and order does not matter
                    if loaded_roles and set(loaded_roles) != set(self.CUSTOM_ROLES):
                        raise GenException(f"Mismatching roles. "
                                           f"Roles in JSON files: {self.CUSTOM_ROLES}. "
                                           f"Roles specified in the agent.py file: {loaded_roles}")

                    try:
                        behav = HybridStateMachine(dummy_agent)
                        behav.load(default_behav_file)
                        self.role_to_behav[role] = str(behav)
                    except Exception as e:
                        raise GenException(f'Error while loading or handling '
                                           f'behav file {default_behav_file} for role {role} [{e}]')

                    # Refactoring and saving PDF
                    try:
                        if (force_save or
                                behav.save(os.path.join(self.world_folder, f'{role}.json'),
                                           only_if_changed=dummy_agent)):
                            os.makedirs(os.path.join(self.world_folder, 'pdf'), exist_ok=True)
                            behav.save_pdf(os.path.join(self.world_folder, 'pdf', f'{role}.pdf'))
                    except Exception as e:
                        raise GenException(f'Error while saving the behav file {default_behav_file} for role {role} '
                                           f'[{e}]')

                finally:

                    # Clearing memory — runs on success AND on every GenException above
                    if dummy_agent_memory_finder is not None:
                        dummy_agent_memory_finder.cleanup()

            # Ship only what joiners can execute: the role files plus the closure of
            # their relative imports, with stats.py forced in (it is executed in a bare
            # module on the joiner, so its own imports are world-side only and are not
            # followed). World-side code and non-imported files stay private.
            entry_files = [f"{role}.py" for role in self.CUSTOM_ROLES]
            pruned_files = prune_to_import_closure(agent_files, entry_files, forced=('stats.py',))
            kept_private = sorted(set(agent_files) - set(pruned_files))
            self.packed_agent_files = pack_py_files(pruned_files)
            log.misc(f"World code bundle: shipping {sorted(pruned_files)}" +
                     (f", keeping private {kept_private}" if kept_private else ""))

    def create_behav_files(self) -> None:
        """This method is called when building a world object. In your custom world-class, you can overload this method
        and create the JSON files with the role-related behaviors, if you like. Recall that acting like this is not
        mandatory at all: you can just manually create the JSON  files, and this method will simply do nothing."""
        pass

    def get_name(self) -> str:
        """Returns the name of the agent or world from the node's profile.

        Args:
            None.

        Returns:
            The name of the agent or world.
        """
        return self.node_name

    def get_profile(self) -> NodeProfile:
        """Returns the profile of the node hosting this agent/world.

            Returns:
                The NodeProfile of this node.
        """
        return self.node_profile

    def get_role(self, agent: str) -> str | None:
        """Gets the base role (no world-master/agent bits) of a connected agent.

        Args:
            agent: The peer id of the agent.

        Returns:
            The name of the role, or None when unknown.
        """
        role_int = self.node_conn.get_role(agent)
        base_role_int = (role_int >> 2) << 2
        return self.ROLE_BITS_TO_STR[base_role_int] if base_role_int in self.ROLE_BITS_TO_STR else None

    def get_agents_by_role(self, role: str | list[str], handshake_completed: bool = True) -> list[str]:
        """Finds the peers that have the given role(s).

        Args:
            role: A role or a list of roles (an augmented role, e.g. "world_master~role1", matches exactly).
            handshake_completed: Whether to consider only the peers that are among the agents, in touch and with
                their profile and streams known, or every member of the world with the role (default: True).

        Returns:
            The list of the peer ids found.
        """
        role_list = role if isinstance(role, list) else [role]
        searched_roles_int = set()

        for role in role_list:
            is_augmented = "~" in role
            role_int = self.ROLE_STR_TO_BITS[role]
            if not is_augmented:
                for role_prefix_int in {AgentBasics.ROLE_WORLD_AGENT, AgentBasics.ROLE_WORLD_MASTER}:
                    searched_roles_int.add(role_prefix_int | role_int)
            else:
                searched_roles_int.add(role_int)

        found_agents = []
        for role_int in searched_roles_int:
            _, _found_connected_peer_ids = self.node_conn.find_addrs_by_role(role_int, return_peer_ids_too=True)
            if handshake_completed:
                for agent in _found_connected_peer_ids:
                    if agent in self.all_agents:
                        found_agents.append(agent)
            else:
                found_agents += _found_connected_peer_ids

        return found_agents

    def get_current_role(self, return_int: bool = False, ignore_base_role: bool = True) -> str | int | None:
        """Returns the current role of the agent.

        Args:
            return_int: If True, returns the integer representation of the role.
            ignore_base_role: If True, returns only the specific role part, not the base.

        Returns:
            The role as a string or integer, or None if the agent is not living in any worlds.
        """
        if self.in_world():
            role_str = self.node_profile.get_dynamic_profile()['connections']['role']
            if ignore_base_role:
                role_str = role_str.split("~")[-1]
            if not return_int:
                return role_str
            else:
                return self.ROLE_STR_TO_BITS[role_str]
        else:
            return None

    async def add_agent(self, peer_id: str, profile: NodeProfile,
                        add_proc_streams: bool = True,
                        add_env_streams: bool = True,
                        add_pubsub_streams: bool = True) -> bool:
        """Add a new known agent (async).

        Args:
            peer_id: The unique identifier of the peer.
            profile: The NodeProfile object containing the peer's/agent's information.
            add_proc_streams: True if the processor's streams of the peer must be added to the list of known streams,
                if compatible.
            add_env_streams: True if the environmental streams of the peer must be added to the list of known streams,
                if compatible.
            add_pubsub_streams: True if pubsub streams must be added/subscribed.

        Returns:
            True if the agent was successfully added, False otherwise.
        """
        must_remove_agent_before_adding_again = False

        # Re-adding an existing agent might happen, for example when the profile of a known agent changed and was
        # sent again (e.g., changes of addresses, ...).
        # If the profile only changed from the point of view of innocent properties (connections, role, addresses, ...)
        # then we can overwrite the existing one with no issues. If streams changed, then we remove the agent and add
        # it again.
        if peer_id in self.all_agents:

            if profile.get_static_profile()["node_type"] != self.all_agents[peer_id].get_static_profile()["node_type"]:
                must_remove_agent_before_adding_again = True

            dynamic_profile = profile.get_dynamic_profile()
            environmental_streams = dynamic_profile['streams']
            proc_streams = dynamic_profile['proc_outputs']

            _dynamic_profile = self.all_agents[peer_id].get_dynamic_profile()
            _environmental_streams = _dynamic_profile['streams']
            _proc_streams = _dynamic_profile['proc_outputs']

            def compare(A: list[dict] | None, B: list[dict] | None):
                set_A = {json.dumps(d, sort_keys=True) for d in (A or [])}
                set_B = {json.dumps(d, sort_keys=True) for d in (B or [])}
                return set_A - set_B, set_B - set_A

            added, lost = compare(environmental_streams, _environmental_streams)
            if (add_env_streams and len(added) > 0) or len(lost) > 0:
                must_remove_agent_before_adding_again = True

            added, lost = compare(proc_streams, _proc_streams)
            if (add_proc_streams and len(added) > 0) or len(lost) > 0:
                must_remove_agent_before_adding_again = True

            if must_remove_agent_before_adding_again:

                # If the agent was already there, we remove it and add will add it again (in case of changes)
                await self.remove_agent(peer_id)  # It has no effects if the agent is not existing
            else:

                # If nothing structural changed, do not try to deal with streams
                if add_env_streams:
                    add_env_streams = False
                if add_proc_streams:
                    add_proc_streams = False

                # Temporarily remove the agent from these dicts, since they depend on the role, that might have changed
                self.public_agents.pop(peer_id, None)
                self.world_agents.pop(peer_id, None)
                self.world_masters.pop(peer_id, None)

        # Guessing the type of agent to add (accordingly to the default roles shared by every agent)
        role = self.node_conn.get_role(peer_id)
        self.all_agents[peer_id] = profile
        if role & 1 == self.ROLE_PUBLIC:
            self.public_agents[peer_id] = profile
            public = True
        elif role & 3 == self.ROLE_WORLD_AGENT:
            self.world_agents[peer_id] = profile
            public = False
        elif role & 3 == self.ROLE_WORLD_MASTER:
            self.world_masters[peer_id] = profile
            public = False
        else:
            log.error(f"Cannot add agent with peer ID {peer_id} - unknown role: {role}")
            del self.all_agents[peer_id]
            return False

        # Human or artificial?
        if profile.get_static_profile()["node_type"] == AgentBasics.HUMAN:
            self.human_agents[peer_id] = profile
        else:
            self.artificial_agents[peer_id] = profile

        # Check compatibility of the streams owned by the agent we are adding with our-agent's processor
        if self.proc_outputs is not None and self.proc_inputs is not None:

            # Check compatibility of the environmental streams of the agent we are adding with our-agent's processor
            environmental_streams = profile.get_dynamic_profile()['streams']
            if (add_env_streams and environmental_streams is not None and
                    not (await self.add_compatible_streams(peer_id, environmental_streams,
                                                           buffered=False,
                                                           public=public,
                                                           skip_pubsub=not add_pubsub_streams))):
                await self.remove_agent(peer_id)  # Clearing
                return False

            # Check compatibility of the generated streams of the agent we are adding with our-agent's processor
            proc_streams = profile.get_dynamic_profile()['proc_outputs']
            if (add_proc_streams and proc_streams is not None and
                    not (await self.add_compatible_streams(peer_id, profile.get_dynamic_profile()['proc_outputs'],
                                                           buffered=False,
                                                           public=public,
                                                           skip_pubsub=not add_pubsub_streams))):
                await self.remove_agent(peer_id)  # Clearing
                return False

        log.misc(f"Successfully added agent {profile.get_static_profile()['node_name']} "
                 f"with peer ID {peer_id} (public: {public})")

        # A public peer that got in touch (this agent dialed it, or was dialed) is the partner of its own turns
        if public:
            self.set_lone_wolf_partner(peer_id)
        return True

    async def remove_agent(self, peer_id: str) -> None:
        """Remove an agent (async).

        Args:
            peer_id: The unique identifier of the peer to remove.
        """
        if peer_id in self.all_agents:

            # Removing from agent list
            del self.all_agents[peer_id]
            if peer_id in self.world_agents:
                del self.world_agents[peer_id]
            elif peer_id in self.world_masters:
                del self.world_masters[peer_id]
            elif peer_id in self.public_agents:
                del self.public_agents[peer_id]

                # The partner leaving: the public peer that got in touch last among the others, or the placeholder
                # (not for a person, see set_lone_wolf_partner)
                behav = getattr(self, "behav_lone_wolf", None)
                if (behav is not None and not self.is_human() and
                        behav.get_wildcards().get(Custom.PARTNER_WILDCARD) == peer_id):
                    self.set_lone_wolf_partner(next(reversed(self.public_agents), None))

            if peer_id in self.artificial_agents:
                del self.artificial_agents[peer_id]
            elif peer_id in self.human_agents:
                del self.human_agents[peer_id]

            if peer_id in self.proc_human_peer_id_to_interaction:
                del self.proc_human_peer_id_to_interaction[peer_id]

            # Clearing from the list of processor-input-compatible-streams
            if self.compat_in_streams is not None:
                for i, _ in enumerate(self.compat_in_streams):
                    to_remove = []
                    for net_hash_name in self.compat_in_streams[i]:
                        if DataProps.peer_id_from_net_hash(net_hash_name[0]) == peer_id:
                            to_remove.append(net_hash_name)
                    for net_hash_name in to_remove:
                        self.compat_in_streams[i].remove(net_hash_name)

            # Clearing from the list of processor-output-compatible-streams
            if self.compat_out_streams is not None:
                for i, _ in enumerate(self.compat_out_streams):
                    to_remove = []
                    for net_hash_name in self.compat_out_streams[i]:
                        if DataProps.peer_id_from_net_hash(net_hash_name[0]) == peer_id:
                            to_remove.append(net_hash_name)
                    for net_hash_name in to_remove:
                        self.compat_out_streams[i].remove(net_hash_name)

            # Clearing streams owned by the removed agent from the list of known streams
            await self.remove_streams(peer_id)

            # Removing from the status variables
            self.remove_peer_from_agent_status_attrs(peer_id)

            # Updating buffered stream index
            if peer_id in self.last_buffered_peer_id_to_info:
                del self.last_buffered_peer_id_to_info[peer_id]  # Only if present

            # Resetting counter, if needed
            if len(self.last_buffered_peer_id_to_info) == 0:
                self.last_buffered_id_counter = 0

            # Clearing pending interactions
            await self.im.remove_interactions_of_agent(peer_id)

            log.misc(f"Successfully removed agent with peer ID {peer_id}")

    def remove_all_agents(self) -> None:
        """Remove all known agents."""

        # Clearing all agents
        self.all_agents = {}
        self.public_agents = {}
        self.world_masters = {}
        self.world_agents = {}
        self.human_agents = {}
        self.artificial_agents = {}

        # Clearing the list of processor-output-compatible-streams
        if self.compat_in_streams is not None and self.proc_inputs is not None:
            self.compat_in_streams = [set() for _ in range(len(self.proc_inputs))]
        if self.compat_out_streams is not None and self.proc_outputs is not None:
            self.compat_out_streams = [set() for _ in range(len(self.proc_outputs))]

        # Clearing the list of known streams (not our own streams!)
        self.remove_all_streams(owned_too=False)
        log.misc(f"Successfully removed all agents")

    def add_behav_wildcard(self, wildcard_from: str, wildcard_to: object) -> None:
        """Adds a wildcard mapping for the agent's behavior state machine, use when joining worlds.

        Args:
            wildcard_from: The string to be used as a wildcard.
            wildcard_to: The object to replace the wildcard.
        """
        self.behav_wildcards[wildcard_from] = wildcard_to

    def add_stream(self, stream: Stream, owned: bool = True, net_hash: str | None = None) -> dict[str, Stream]:
        """Add a new stream to the set of known streams.

        Args:
            stream: The Stream object to add.
            owned: If True, the streams are considered owned by this agent.
            net_hash: Optional network hash for the streams. If None, it will be generated.

        Returns:
            A dictionary containing the added stream and the possibly already present streams belonging to the same
            group (stream name -> stream object).
        """

        # Stream net hash
        assert stream.props is not None
        if net_hash is None:
            public_peer_id, private_peer_id = self.get_peer_ids()
            peer_id = public_peer_id if stream.is_public() else private_peer_id
            net_hash = stream.net_hash(peer_id)
        user_hash = stream.user_hash(stream.peer_id_from_net_hash(net_hash))

        # It is fine to overwrite an existing stream, but the net hash cannot change
        if net_hash not in self.known_streams and user_hash in self.known_streams_by_user_hash:
            raise GenException(f"Naming clash in streams. "
                               f"Net hash {net_hash} is not known (stream name: {stream.props.get_name()}), "
                               f"but user hash {user_hash} is already existing. "
                               f"Are you using the same name for two different streams? (not allowed)")

        # Adding the new stream
        if net_hash not in self.known_streams:
            self.known_streams[net_hash] = {}
        else:
            for _stream in self.known_streams[net_hash].values():
                public = _stream.get_props().is_public()
                pubsub = _stream.get_props().is_pubsub()
                if public and not stream.get_props().is_public():
                    log.error(f"Cannot add a stream to a group with different properties (public): "
                              f"hash: {net_hash}, name: {stream.get_props().get_name()}, "
                              f"public: {stream.get_props().is_public()}")
                    return {}
                if pubsub and not stream.get_props().is_pubsub():
                    log.error(f"Cannot add a stream to a group with different properties (pubsub): "
                              f"hash: {net_hash}, name: {stream.get_props().get_name()}, "
                              f"public: {stream.get_props().is_public()}")
                    return {}
                break
        self.known_streams[net_hash][stream.get_props().get_name()] = stream  # Overwrite if existing
        self.known_streams_by_user_hash[user_hash] = stream  # Overwrite if existing

        if owned:
            is_proc_outputs_stream = False
            is_proc_inputs_stream = False

            # Adding an 'owned' processor output stream (i.e., the stream coming from OUR OWN processor)
            if self.proc_outputs is not None:
                proc_outputs_name_and_group = set()
                for props in self.proc_outputs:
                    assert not isinstance(props, str)
                    proc_outputs_name_and_group.add((props.get_name(), props.get_group()))
                if (stream.get_props().get_name(), stream.get_props().get_group()) in proc_outputs_name_and_group:
                    if net_hash not in self.proc_streams:
                        self.proc_streams[net_hash] = {}
                    self.proc_streams[net_hash][stream.get_props().get_name()] = stream
                    self.proc_streams_by_user_hash[user_hash] = stream
                    if stream.is_public():
                        self.__proc_streams_by_user_hash_pub[user_hash] = stream
                    else:
                        self.__proc_streams_by_user_hash_prv[user_hash] = stream
                    is_proc_outputs_stream = True

            # Adding an 'owned' processor input stream (i.e., the stream entering OUR OWN processor)
            if self.proc_inputs is not None and not is_proc_outputs_stream:
                proc_inputs_name_and_group = set()
                for props in self.proc_inputs:
                    assert not isinstance(props, str)
                    proc_inputs_name_and_group.add((props.get_name(), props.get_group()))
                if (stream.get_props().get_name(), stream.get_props().get_group()) in proc_inputs_name_and_group:
                    if net_hash not in self.proc_in_streams:
                        self.proc_in_streams[net_hash] = {}
                    self.proc_in_streams[net_hash][stream.get_props().get_name()] = stream
                    self.proc_in_streams_by_user_hash[user_hash] = stream
                    if stream.is_public():
                        self.__proc_in_streams_by_user_hash_pub[user_hash] = stream
                    else:
                        self.__proc_in_streams_by_user_hash_prv[user_hash] = stream
                    is_proc_inputs_stream = True

            if net_hash not in self.owned_streams:
                self.owned_streams[net_hash] = {}
            self.owned_streams[net_hash][stream.get_props().get_name()] = stream
            self.owned_streams_by_user_hash[user_hash] = stream

            if not is_proc_outputs_stream and not is_proc_inputs_stream:
                if net_hash not in self.env_streams:
                    self.env_streams[net_hash] = {}
                self.env_streams[net_hash][stream.get_props().get_name()] = stream
                self.env_streams_by_user_hash[user_hash] = stream
                if stream.is_public():
                    self.__env_streams_by_user_hash_pub[user_hash] = stream
                else:
                    self.__env_streams_by_user_hash_prv[user_hash] = stream
        else:

            # If a stream is not owned (i.e., it is from somebody else), the delta property >= 0 must be cleared,
            # since it is expected to limit the speed to the "set" operation on the owner-side. If we keep it here too
            # then it will also limit the speed of our "set" operation, that in principle is fine (we are getting
            # data at the speed the owner is setting it): however, a small network latency might end-up in making us
            # discard a sample that was sent with the right timing.
            if stream.props.delta >= 0.:
                stream.props.delta = -1.  # Forcing

        # If needed, merging descriptor labels (attribute labels) and sharing them with all streams
        if self.merge_flat_stream_labels:
            self.merge_flat_data_stream_props()

        return self.known_streams[net_hash]

    def add_streams(self, streams: list[Stream], owned: bool = True, net_hash: str | None = None) \
            -> list[dict[str, Stream]]:
        """Add a list of new streams to this environment.

        Args:
            streams: A list of Stream objects to add.
            owned: If True, the streams are considered owned by this agent.
            net_hash: Optional network hash for the streams. If None, it will be generated for each.

        Returns:
            A list of dictionaries (it could be empty in case of issues), where each dictionary is what
            is returned by add_stream().
        """

        # Adding the new stream
        ret = []
        for stream in streams:
            stream_dict = self.add_stream(stream, owned, net_hash)
            if len(stream_dict) == 0:
                return []
            ret.append(stream_dict)
        return ret

    async def remove_streams(self, peer_id: str, name: str | None = None, owned_too: bool = False) -> None:
        """Remove a known stream (async).

        Args:
            peer_id: The hash of each stream included the peer ID of the owner, so this is the peer ID associated with
                the stream(s) to remove.
            name: The optional name of the stream to remove. If None, all streams with this peer_id are removed.
            owned_too: If True, also removes streams from the owned stream dict (so also environmental and processor).
        """

        # Identifying what to remove
        to_remove = []
        for net_hash in self.known_streams.keys():
            if DataProps.peer_id_from_net_hash(net_hash) == peer_id:
                for _name, _stream in self.known_streams[net_hash].items():
                    if name is None or name == _name:
                        to_remove.append((net_hash, _name))

        # Removing
        for (net_hash, name) in to_remove:
            if not owned_too and net_hash in self.owned_streams:
                continue

            group = DataProps.name_or_group_from_net_hash(net_hash)
            user_hash = DataProps.user_hash_from_net_hash(net_hash, name if name is not None else group)

            del self.known_streams[net_hash][name]
            if len(self.known_streams[net_hash]) == 0:
                del self.known_streams[net_hash]
            if user_hash in self.known_streams_by_user_hash:
                del self.known_streams_by_user_hash[user_hash]

            # Unsubscribing to pubsub
            if DataProps.is_pubsub_from_net_hash(net_hash):
                if peer_id != "<private_peer_id>" and peer_id != "<public_peer_id>":
                    if not (await self.node_conn.unsubscribe(peer_id, channel=net_hash)):

                        # log.error(f"Failed in unsubscribing from pubsub, peer_id: {peer_id}, channel: {net_hash}")
                        pass
                    else:
                        log.misc(f"Successfully unsubscribed from pubsub, peer_id: {peer_id}, channel: {net_hash}")

            # Removing all the owned streams (environment and processor streams are of course "owned")
            if net_hash in self.owned_streams:
                if name in self.owned_streams[net_hash]:
                    del self.owned_streams[net_hash][name]
                    if len(self.owned_streams[net_hash]) == 0:
                        del self.owned_streams[net_hash]
            if user_hash in self.owned_streams_by_user_hash:
                del self.owned_streams_by_user_hash[user_hash]
            if net_hash in self.env_streams:
                if name in self.env_streams[net_hash]:
                    del self.env_streams[net_hash][name]
                    if len(self.env_streams[net_hash]) == 0:
                        del self.env_streams[net_hash]
            if user_hash in self.env_streams_by_user_hash:
                del self.env_streams_by_user_hash[user_hash]
            if net_hash in self.proc_streams:
                if name in self.proc_streams[net_hash]:
                    del self.proc_streams[net_hash][name]
                    if len(self.proc_streams[net_hash]) == 0:
                        del self.proc_streams[net_hash]
            if user_hash in self.proc_streams_by_user_hash:
                del self.proc_streams_by_user_hash[user_hash]
            log.misc(f"Successfully removed known stream with network hash {net_hash}, stream name: {name}")

    def remove_all_streams(self, owned_too: bool = False) -> None:
        """Remove all not-owned streams.

        Args:
            owned_too: If True, also removes the owned streams of this agent (so also environmental and processor ones).
        """
        if not owned_too:
            self.known_streams = {k: v for k, v in self.owned_streams.items()}
            self.known_streams_by_user_hash = {k: v for k, v in self.owned_streams_by_user_hash.items()}
        else:
            self.known_streams = {}
            self.owned_streams = {}
            self.env_streams = {}
            self.proc_streams = {}
            self.proc_in_streams = {}
            self.known_streams_by_user_hash = {}
            self.owned_streams_by_user_hash = {}
            self.env_streams_by_user_hash = {}
            self.proc_streams_by_user_hash = {}
            self.proc_in_streams_by_user_hash = {}
        log.misc(f"Successfully removed all streams!")

    def get_stream(self, name_or_group: str, peer_id: str | None = None, data_type: str | None = None) -> Stream | None:
        """Gets a known stream of a peer by name (or group).

        Args:
            name_or_group: The name or the group of the stream.
            peer_id: The owner of the stream (default: None, meaning this agent).
            data_type: The data type to look for, when a group has streams of several types (default: None).

        Returns:
            The stream, or None when not found.
        """
        if peer_id is None:
            peer_id = self.get_peer_id()
        user_hash = DataProps.build_user_hash(peer_id, name_or_group)
        if user_hash in self.known_streams_by_user_hash:
            return self.known_streams_by_user_hash[user_hash]
        else:
            streams = self.get_streams(group_name=name_or_group, peer_id=peer_id)
            if streams is not None and len(streams) > 0:
                if data_type is not None:
                    for stream in streams:
                        assert stream.props is not None
                        if stream.props.data_type == data_type:
                            return stream
                    return None
                elif len(streams) == 1:
                    return streams[0]
                else:
                    return None  # Ambiguous case
            else:
                return None

    def get_streams(self, group_name: str, peer_id: str | None = None) -> list[Stream] | None:
        """Gets the known streams of a group of a peer.

        Args:
            group_name: The name of the group.
            peer_id: The owner of the streams (default: None, meaning this agent).

        Returns:
            The list of the streams, or None when not found.
        """
        if peer_id is None:
            peer_id = self.get_peer_id()
        net_hash_ps = DataProps.build_net_hash(peer_id, pubsub=True, name_or_group=group_name)
        if net_hash_ps in self.known_streams:
            return list(self.known_streams[net_hash_ps].values())
        else:
            net_hash_dm = DataProps.build_net_hash(peer_id, pubsub=False, name_or_group=group_name)
            if net_hash_dm in self.known_streams:
                return list(self.known_streams[net_hash_dm].values())
            else:
                return None

    def find_streams(self, peer_id: str, name_or_group: str | None = None, discard_owned: bool = False) \
            -> dict[str, dict[str, Stream]]:
        """Find streams associated with a given peer ID and optionally by name or group.

        Args:
            peer_id: The peer ID of the (owner of the) streams to find.
            name_or_group: Optional name or group of the streams to find.
            discard_owned: If True, the owned streams are not searched (default False).

        Returns:
            A dictionary where keys are network hashes and values are dictionaries of streams
            (stream name to Stream object) matching the criteria.
        """
        ret = {}
        for net_hash, streams_dict in self.known_streams.items():
            if discard_owned and net_hash in self.owned_streams:
                continue
            _peer_id = Stream.peer_id_from_net_hash(net_hash)
            _name_or_group = Stream.name_or_group_from_net_hash(net_hash)
            if peer_id == _peer_id:
                if name_or_group is None or name_or_group == _name_or_group:
                    ret[net_hash] = streams_dict
                else:
                    for _name, _stream in streams_dict.items():
                        if name_or_group == _name:
                            if net_hash not in ret:
                                ret[net_hash] = {}
                            ret[net_hash][name_or_group] = _stream
        return ret

    def get_last_streamed_data(self, agent_name: str) -> list:
        """Get the last data samples from the processor streams of a given agent.

        Args:
            agent_name: The name of the agent.

        Returns:
            A list of data samples taken from all the known streams associated to the provided agent.
        """
        data_list = []
        for peer_id, profile in self.all_agents.items():
            if profile.get_static_profile()['node_name'] == agent_name:
                net_hash_to_stream_dict = self.find_streams(peer_id, name_or_group="processor")
                for net_hash, streams_dict in net_hash_to_stream_dict.items():
                    for stream_name, stream_obj in streams_dict.items():
                        data_list.append(stream_obj.get())
        return data_list

    def merge_flat_data_stream_props(self) -> None:
        """Merge the labels of the descriptor components, across all streams, sharing them."""

        # Set of pivot labels
        superset_labels = []

        # Checking the whole list of streams, but considering only the ones with generic data, flat, and labels
        considered_streams = []

        for stream_dict in self.owned_streams.values():
            for stream in stream_dict.values():

                # Skipping not flat, or not generic, or unlabeled streams
                if not stream.props.is_flat_tensor_with_labels():
                    continue

                # Saving list of considered streams
                considered_streams.append(stream)

                # Adding the current stream-labels to the pivot labels
                for label in stream.props.tensor_labels:
                    if label not in superset_labels:
                        superset_labels.append(label)

        # Telling each stream in which positions their labels fall, given the pivot labels
        for stream in considered_streams:

            # In the case of BufferedStream, we have to update the data buffer by clearing previously applied
            # adaptation first (I know it looks similar to what is done below, but we must clear first!)
            if isinstance(stream, BufferedStream):
                assert stream.props is not None
                for uuid in stream.data_buffer_by_uuid.keys():
                    for data in stream.data_buffer_by_uuid[uuid]:
                        data.data = stream.props.clear_label_adaptation(data.data)

            # Updating labels
            assert stream.props is not None and isinstance(stream.props.tensor_labels, TensorLabels)
            stream.props.tensor_labels.interleave_with(superset_labels)

            # In the case of BufferedStream, we have to update the data buffer with the new labels
            if isinstance(stream, BufferedStream):
                assert stream.props is not None

                for uuid in stream.data_buffer_by_uuid.keys():
                    for data in stream.data_buffer_by_uuid[uuid]:
                        data.data = stream.props.adapt_tensor_to_tensor_labels(data.data)

    def resolve_agent_ref(self, ref: str) -> str | None:
        """Resolve an agent name or peer_id to a peer_id.

        If ``ref`` is already a known peer_id, it is returned as-is.
        Otherwise, the method searches all known agents by node_name.

        Args:
            ref: A peer_id or agent name.

        Returns:
            The peer_id if found, None otherwise.
        """

        # If already a valid peer_id
        if ref in self.all_agents:
            return ref

        # Search by owner/node_name (if only node_name is provided, assumes it is one of your agents)
        if '/' not in ref:
            ref = build_unaid(self.get_profile(), ref)

        for peer_id, profile in self.all_agents.items():
            if build_unaid(profile) == ref:
                return peer_id

        return None

    def resolve_stream_ref(self, ref: str, public: bool) -> str | None:
        """Resolve a stream name to a stream user or net hash (heuristic, gives priority to owned streams).

        Args:
            ref: A stream name, without peer IDs, just the name.
            public: A boolean to inform the resolve procedure whether it must look for streams among public agents
                (True) or world-related agents (False).

        Returns:
            The stream user hash or net hash if found, None otherwise.
        """

        # If already a valid user hash
        if ref in self.known_streams_by_user_hash:
            return ref

        # If already a valid net hash
        if ref in self.known_streams:
            return ref

        # If it is formatted as a net hash, but was not found, then nothing to do
        if Stream.is_net_hash(ref):
            return None

        # By default, we will try to resolve by looking at owned (first) and other (then) streams
        search_owned_streams = True
        search_other_streams = True
        owner = None

        # If it looks like a user hash but was not found in the code above, then it could be a stream group
        # represented as a user hash, so we clear it, and we keep the group name only. Moreover, since it will also
        # contain a peer ID, we immediately know where to look
        if Stream.is_user_hash(ref):
            peer_id = DataProps.peer_id_from_user_hash(ref)
            ref = DataProps.name_from_user_hash(ref)
            search_owned_streams = peer_id == self.get_peer_id()
            search_other_streams = not search_owned_streams
            owner = peer_id  # Only the streams of this peer: another peer's stream with the same name is not it

        # Search your own streams first (priority)
        if search_owned_streams:
            for user_hash, stream_obj in self.owned_streams_by_user_hash.items():
                if public and not stream_obj.is_public():
                    continue
                if ref == Stream.name_from_user_hash(user_hash):
                    return user_hash
            for net_hash, stream_dict in self.owned_streams.items():
                if len(stream_dict) == 0:
                    continue
                if public and not next(iter(stream_dict.values())).is_public():
                    continue
                if ref == Stream.name_or_group_from_net_hash(net_hash):
                    return net_hash

        # Search all streams then
        if search_other_streams:
            for user_hash, stream_obj in self.known_streams_by_user_hash.items():
                if public and not stream_obj.is_public():
                    continue
                if owner is not None and DataProps.peer_id_from_user_hash(user_hash) != owner:
                    continue
                if ref == Stream.name_from_user_hash(user_hash):
                    return user_hash
            for net_hash, stream_dict in self.known_streams.items():
                if len(stream_dict) == 0:
                    continue
                if public and not next(iter(stream_dict.values())).is_public():
                    continue
                if owner is not None and DataProps.peer_id_from_net_hash(net_hash) != owner:
                    continue
                if ref == Stream.name_or_group_from_net_hash(net_hash):
                    return net_hash

        return None

    def user_stream_hash_to_net_hash(self, user_stream_hash: str) -> str | None:
        """Converts a user-defined stream hash (peer_id:name_or_group) to a network hash
        (peer_id::dm:... or peer_id::ps:name_or_group) by searching the known hashes in the known streams.

        Args:
            user_stream_hash: The user-defined stream hash string (peer_id:name).

        Returns:
            The corresponding network hash string (peer_id::dm:... or peer_id::ps:name_or_group), or None if not found.
        """
        if user_stream_hash is None:
            return None
        if "::" in user_stream_hash:
            return user_stream_hash  # It was already fine
        components = user_stream_hash.split(":")
        peer_id = components[0]
        name = components[-1]
        for net_hash, stream_dict in self.known_streams.items():
            _peer_id = Stream.peer_id_from_net_hash(net_hash)
            _name_or_group = Stream.name_or_group_from_net_hash(net_hash)
            if _peer_id == peer_id and _name_or_group == name:
                return net_hash
            for _name in stream_dict.keys():
                if _peer_id == peer_id and _name == name:
                    return net_hash
        return None

    def create_proc_input_streams(self, buffered: bool = False) -> None:
        """Creates the processor input streams based on the `proc_inputs` defined for the agent.

        Args:
            buffered: If True, the created streams will be of type BufferedStream.
        """

        # Adding input streams (grouped together), passing the node clock
        if self.proc_inputs is not None:
            for i, procs in enumerate(self.proc_inputs):
                assert not isinstance(procs, str)
                procs.set_group("processor_in")  # Adding default group info, forced, do not change this!

                # Creating the streams
                for props in procs.props:
                    if not buffered:
                        stream = Stream(props=props.clone())
                    else:
                        stream = BufferedStream(props=props.clone())

                    self.add_stream(stream, owned=True)

                    public_peer_id, private_peer_id = self.get_peer_ids()
                    peer_id = public_peer_id if stream.is_public() else private_peer_id
                    net_hash = stream.net_hash(peer_id)
                    if stream.is_public():
                        self.proc_in_net_hash['public'] = net_hash
                    else:
                        self.proc_in_net_hash['private'] = net_hash

                    # forcing the input stream to be compatible with proc inputs
                    self.compat_in_streams[i].add((net_hash, props.get_name()))

    def create_proc_output_streams(self, buffered: bool = False) -> None:
        """Creates the processor output streams based on the `proc_outputs` defined for the agent.

        Args:
            buffered: If True, the created streams will be of type BufferedStream.
        """

        # Adding generated streams (grouped together), passing the node clock
        if self.proc_outputs is not None:
            for i, procs in enumerate(self.proc_outputs):
                assert not isinstance(procs, str)
                procs.set_group("processor")  # Adding default group info, forced, do not change this!

                # Creating the streams
                for props in procs.props:
                    if not buffered:
                        stream = Stream(props=props.clone())
                    else:
                        stream = BufferedStream(props=props.clone())

                    self.add_stream(stream, owned=True)

                    public_peer_id, private_peer_id = self.get_peer_ids()
                    peer_id = public_peer_id if stream.is_public() else private_peer_id
                    net_hash = stream.net_hash(peer_id)
                    if stream.is_public():
                        self.proc_net_hash['public'] = net_hash
                    else:
                        self.proc_net_hash['private'] = net_hash

    async def add_compatible_streams(self, peer_id: str,
                                     streams_in_profile: list[dict], buffered: bool = False,
                                     add_all: bool = False, public: bool = True, skip_pubsub: bool = False) -> bool:
        """Add to the list of processor-compatible-streams those streams provided as arguments that are actually
        found to be compatible with the processor (if they are pubsub, it also subscribes to them) (async).

        Args:
            peer_id: The peer ID of the agent providing the streams.
            streams_in_profile: A list of dictionaries (DataProps to dict) representing the streams in peer's profile.
            buffered: If True, the added streams will be of type BufferedStream.
            add_all: If True, all streams from the profile are added, regardless of processor compatibility.
            public: Consider public streams only (or private streams only).
            skip_pubsub: Skip pubsub streams.

        Returns:
            True if compatible streams were successfully added and subscribed to, False otherwise.
        """
        added_streams = []

        if add_all:

            # This is the case in which we add all streams, storing all pairs (DataProps, net_hash)
            for j in streams_in_profile:
                jj = DataProps.from_dict(j)
                if (public == jj.is_public()
                        and (not jj.is_pubsub() or not skip_pubsub)):
                    net_hash = jj.net_hash(peer_id)
                    added_streams.append((jj, net_hash))
        else:

            # This is the case in which a processor is present, hence storing pairs (DataProps, net_hash)
            # of the found compatible streams
            added_net_hash_to_prop_name = {}

            # Find streams that are compatible with our 'proc_inputs'
            assert self.proc_inputs is not None
            for i, in_proc in enumerate(self.proc_inputs):
                assert not isinstance(in_proc, str)
                for j in streams_in_profile:
                    jj = DataProps.from_dict(j)
                    if (public == jj.is_public() and in_proc.is_compatible(jj)
                            and (not jj.is_pubsub() or not skip_pubsub)):
                        net_hash = jj.net_hash(peer_id)

                        if net_hash not in added_net_hash_to_prop_name:
                            added_net_hash_to_prop_name[net_hash] = set()
                        if jj.name not in added_net_hash_to_prop_name[net_hash]:
                            added_net_hash_to_prop_name[net_hash].add(jj.name)
                            added_streams.append((jj, net_hash))

                        # Saving the position in the proc_input list
                        self.compat_in_streams[i].add((net_hash, jj.get_name()))

            # Find streams that are compatible with our 'proc_outputs'
            has_cross_entropy = []
            assert self.proc_outputs is not None
            assert self.proc_opts is not None
            if 'losses' in self.proc_opts:
                for i in range(0, len(self.proc_outputs)):
                    if self.proc_opts['losses'][i] is not None and \
                            (self.proc_opts['losses'][i] == torch.nn.functional.cross_entropy or
                             isinstance(self.proc_opts['losses'][i], torch.nn.CrossEntropyLoss) or
                             "cross_entropy" in self.proc_opts['losses'][i].__name__):
                        has_cross_entropy.append(True)
                    else:
                        has_cross_entropy.append(False)

            for i, out_proc in enumerate(self.proc_outputs):
                out_proc: StreamType
                for j in streams_in_profile:
                    jj = DataProps.from_dict(j)
                    if ((public == jj.is_public() and
                            (out_proc.is_compatible(jj) or (jj.is_tensor_target_id() and has_cross_entropy[i])))
                            and (not jj.is_pubsub() or not skip_pubsub)):
                        net_hash = jj.net_hash(peer_id)

                        if net_hash not in added_net_hash_to_prop_name:
                            added_net_hash_to_prop_name[net_hash] = set()
                        if jj.name not in added_net_hash_to_prop_name[net_hash]:
                            added_net_hash_to_prop_name[net_hash].add(jj.name)
                            added_streams.append((jj, net_hash))

                        # Saving the position in the proc_output list
                        self.compat_out_streams[i].add((net_hash, jj.get_name()))

        net_hashes_to_subscribe = set()

        # For each compatible stream found...
        for (props, net_hash) in added_streams:

            # Check if it is a new stream or a data stream to add to an already known stream
            already_known_stream = net_hash in self.known_streams

            # A stream already known with the same properties and of the same kind is kept: a new object would detach
            # the interactions registered on the old one, which would then never see the samples arriving on the new
            # one (an interaction naming the stream, registered just before a subscribe that adds the stream again);
            # the delta is not compared, since it is cleared on the streams of the others (see add_stream)
            known = self.known_streams.get(net_hash, {}).get(props.get_name())
            if known is not None and isinstance(known, BufferedStream) == buffered:
                known_props, new_props = known.get_props().to_dict(), props.to_dict()
                known_props.pop('delta')
                new_props.pop('delta')
                if known_props == new_props:
                    continue

            # Creating the stream object
            if not buffered:
                stream = Stream(props=props.clone())
            else:
                stream = BufferedStream(props=props.clone())

            # Add the data stream to the list of known streams
            # if the stream already exists it will be overwritten (which is fine in case of changes)
            self.add_stream(stream, owned=False, net_hash=net_hash)

            # If the stream is over PubSub, and we are not already subscribed, we will subscribe
            if props.is_pubsub() and not already_known_stream:
                net_hashes_to_subscribe.add(net_hash)

        # Opening PubSubs
        for net_hash in net_hashes_to_subscribe:
            log.misc(f"Opening channel for the not-owned but processor-compatible stream {net_hash}")
            if not (await self.node_conn.subscribe(peer_id, channel=net_hash)):
                log.error(f"Error subscribing to {net_hash}")
                return False

        return True

    async def subscribe_to_pubsub_owned_streams(self) -> bool:
        """Subscribes to all owned streams that are marked as PubSub (async).

        Returns:
            True if all subscriptions were successful, False otherwise.
        """

        # Opening channels for all the (groups of) owned streams (generated and not)
        for net_hash in list(self.owned_streams.keys()):  # A copy: the loop awaits
            is_pubsub = Stream.is_pubsub_from_net_hash(net_hash)

            if is_pubsub:
                log.misc(f"Opening channel for the owned stream {net_hash}")
                peer_id = Stream.peer_id_from_net_hash(net_hash)  # Guessing peer ID from the net hash

                if not (await self.node_conn.subscribe(peer_id, channel=net_hash)):
                    log.error(f"Cannot open a channel for owned stream hash {net_hash}")
                    return False
        return True

    def update_streams_in_profile(self) -> None:
        """Updates the agent's profile with information about its owned (environmental and processor) streams."""

        # Filling the information about the streams that can be generated and handled
        dynamic_profile = self.node_profile.get_dynamic_profile()
        if (hasattr(self, 'proc_outputs') and hasattr(self, 'proc_inputs') and
                self.proc_outputs is not None and self.proc_inputs is not None):
            dynamic_profile['proc_outputs'] = \
                [dct for d in self.proc_outputs
                 if hasattr(d, "to_list_of_dicts") for dct in d.to_list_of_dicts()]  # noqa
            dynamic_profile['proc_inputs'] = \
                [dct for d in self.proc_inputs
                 if hasattr(d, "to_list_of_dicts") for dct in d.to_list_of_dicts()]  # noqa

        # Adding the list of locally-created ("environmental") streams to the profile
        list_of_props = []
        public_peer_id, private_peer_id = self.get_peer_ids()
        for net_hash, streams_dict in self.owned_streams.items():
            if net_hash not in self.proc_streams.keys() and net_hash not in self.proc_in_streams.keys():
                if (DataProps.peer_id_from_net_hash(net_hash) == public_peer_id or
                        DataProps.peer_id_from_net_hash(net_hash) == private_peer_id):
                    for stream in streams_dict.values():
                        list_of_props.append(stream.get_props().to_dict())  # DataProp
        if len(list_of_props) > 0:
            dynamic_profile['streams'] = list_of_props

    async def send_profile_to_all(self) -> None:
        """Sends the agent's profile to all known agents (async)."""

        agents = list(self.all_agents.keys())
        for peer_id in agents:
            log.misc(f"Sending profile to {peer_id}")
            if not (await self.node_conn.send(peer_id, channel_trail=None,
                                              content=self.node_profile.get_all_profile(),
                                              content_type=Msg.PROFILE)):
                if self.node_conn.sends_are_queued:

                    # A full send queue refused it: the peer is behind, not gone (the Session tells that)
                    log.error(f"Profile to {peer_id} refused (send queue full), sent again at the next round")
                else:
                    log.error("Failed to send profile, removing (disconnecting) " + peer_id)
                    await self.remove_agent(peer_id)

    async def behave(self) -> None:
        """Behave in the current environment, calling the state-machines of the public and private networks (async)."""

        assert isinstance(self.behav_lone_wolf, HybridStateMachine)
        assert isinstance(self.behav, HybridStateMachine)

        if self.in_world():
            log.set_sub("prv")
            log.misc("Behaving (world)...")
            if self.behav is None:
                log.error("No behaviour specified")
            else:
                if self.behav_lone_wolf is not None:
                    self.behav_lone_wolf.enable(False)
                self.behav.enable(True)
                self.stdin.bind(self.__proc_in_streams_by_user_hash_prv, uuid=Custom.SYSTEM_INTERACTION_UUID)
                self.stdout.bind(self.__proc_streams_by_user_hash_prv, uuid=Custom.SYSTEM_INTERACTION_UUID)
                self.stdext.bind(self.__env_streams_by_user_hash_prv, uuid=Custom.SYSTEM_INTERACTION_UUID)
                await self.on_tick()
                await self.behav.act()
                self.behav.enable(False)

        log.set_sub("pub")
        log.misc("Behaving (public)...")
        if self.behav_lone_wolf is None:
            log.error("No behaviour specified")
        else:
            if self.behav is not None:
                self.behav.enable(False)
            self.behav_lone_wolf.enable(True)
            self.stdin.bind(self.__proc_in_streams_by_user_hash_pub, uuid=Custom.SYSTEM_INTERACTION_UUID)
            self.stdout.bind(self.__proc_streams_by_user_hash_pub, uuid=Custom.SYSTEM_INTERACTION_UUID)
            self.stdext.bind(self.__env_streams_by_user_hash_pub, uuid=Custom.SYSTEM_INTERACTION_UUID)
            with self.side(public=True):
                await self.behav_lone_wolf.act()
            self.behav_lone_wolf.enable(False)

        log.set_sub("gen")

        # Clear expired interactions at every clock cycle and notify originators
        await self.im.complete_expired()

        # Also drain recently completed interactions for status notification
        completed = self.im.drain_completed()

        # Clear stream-expired data
        self.im.clear_expired_stream_data()

        for interaction in completed:
            if (interaction.requester is not None and not interaction.volatile and
                    interaction.requester in self.all_agents):
                log.inter(f"Communicating completion of interaction {interaction.to_code_str(True)}")
                my_public_peer_id, my_private_peer_id = self.get_peer_ids()
                if interaction.requester in self.public_agents:
                    my_peer_id: str = my_public_peer_id
                else:
                    my_peer_id: str = my_private_peer_id
                status = interaction.to_status_dict(status_generated_by=my_peer_id)
                inspector_events.add_message("msg_out", interaction.requester, Msg.INTERACTION_STATUS, status)
                ret = await self.node_conn.send(interaction.requester, channel_trail=None,
                                                content=status, content_type=Msg.INTERACTION_STATUS)
                if not ret and self.node_conn.sends_are_queued:

                    # A full send queue refused it: the requester is behind, not gone (the Session tells that); its
                    # interaction will end by its own timeout
                    log.error(f"Interaction status to {interaction.requester} refused (send queue full)")
                elif not ret:
                    log.error(
                        f"Failed to send interaction status to peer {interaction.requester}, disconnecting it")

                    assert self.node_purge_fcn is not None

                    # Send-failure teardown: LOCAL_ERROR (best-effort GOAWAY on a possibly dead link).
                    await self.node_purge_fcn(interaction.requester, reason=LOCAL_ERROR)

    def learn_behave(self, state: int, last_action: int, prev_state: int) -> None:
        """A placeholder method for behavioral learning, intended to be implemented by child classes.
        It receives state and action information to update a behavioral model.

        Args:
            state: The current state of the agent.
            last_action: The last action taken.
            prev_state: The previous state of the agent.

        Returns:
            None in the base implementation; subclasses are expected to return state-related feedback.
        """
        pass

    async def on_tick(self) -> None:
        """Hook called once per tick, before the world behavior acts; override it in agents (async)."""
        pass

    def get_peer_id(self) -> str:
        """Return the current peer ID of the agent, depending on whether it is behaving in a world or not.

        Returns:
            The private peer ID if the agent is behaving in a world, the public peer ID otherwise.
        """
        public_peer_id, private_peer_id = self.get_peer_ids()
        if self.behaving_in_world():
            return private_peer_id
        else:
            return public_peer_id

    def get_peer_ids(self) -> tuple[str, str]:
        """Retrieve the public and private peer IDs of the agent, from the underlying node's dynamic profile.

        Returns:
            A tuple containing the public peer ID and the private peer ID.
            If either ID is not available, a placeholder string is returned <public_peer_id>, <private_peer_id>.
        """
        public_peer_id = None
        private_peer_id = None
        if self.node_profile is not None:
            dynamic_profile = self.node_profile.get_dynamic_profile()
            public_peer_id: str = dynamic_profile['peer_id']  # Public
            private_peer_id: str = dynamic_profile['private_peer_id']  # Private
        public_peer_id: str = '<public_peer_id>' if public_peer_id is None else public_peer_id
        private_peer_id: str = '<private_peer_id>' if private_peer_id is None else private_peer_id
        return public_peer_id, private_peer_id

    def evaluate_profile(self, role: int, profile: NodeProfile) -> bool:
        """Evaluate if a given profile is valid for this agent based on its role. It helps in identifying and filtering
         out invalid or 'cheating' profiles.

        Args:
            role: The expected integer role (e.g., ROLE_PUBLIC, ROLE_WORLD_MASTER) for the profile.
            profile: The NodeProfile object to be evaluated.

        Returns:
            True if the profile is considered valid for the specified role, False otherwise.
        """

        # If the role in the profile is not the provided role, a profile-cheater was found
        if (profile.get_dynamic_profile()['connections']['role'] in self.ROLE_STR_TO_BITS and
                self.ROLE_STR_TO_BITS[profile.get_dynamic_profile()['connections']['role']] != role):
            log.user(f"Cheater found: "
                     f"{profile.get_dynamic_profile()['connections']['role']} != {self.ROLE_BITS_TO_STR[role]}")
            return False  # Cheater found

        # These are just examples: you are expected to reimplement this method in your custom agent file
        if (role & 1 == self.ROLE_PUBLIC and
                profile.get_dynamic_profile()['guessed_location'] == 'Some Dummy Location, Just An Example Here'):
            return False
        elif (role & 3 == self.ROLE_WORLD_MASTER and
              profile.get_dynamic_profile()['guessed_location'] == 'Some Other Location, Just Another Example Here'):
            return False
        else:
            return True

    def accept_new_role(self, role: int) -> None:
        """Set the agent's role and optionally load a default behavior (private/world behavior).

        Args:
            role: The integer role to assign to the agent (e.g., ROLE_PUBLIC, ROLE_WORLD_MASTER).
        """
        base_role_str = self.ROLE_BITS_TO_STR[(role >> 2) << 2]
        full_role_str = self.ROLE_BITS_TO_STR[role]

        self.node_profile.get_dynamic_profile()['connections']['role'] = full_role_str

        # The role FSMs arrive with the grant bundle; profiles of legacy worlds still
        # carry them in the dynamic section, so fall back there when the bundle had none
        base_role_to_behav = self.world_role_fsms or {}
        if not base_role_to_behav and self.world_profile is not None:
            base_role_to_behav = self.world_profile.get_dynamic_profile().get('world_roles_fsm') or {}
        default_behav = base_role_to_behav.get(base_role_str)  # A public role will not be found in the world map

        if default_behav is not None and isinstance(default_behav, str) and len(default_behav) > 0:
            default_behav_hsm = HybridStateMachine(self)
            default_behav_hsm.load(default_behav)
            self.behav = HybridStateMachine(self, policy=self.policy_default)
            self.behav.include(default_behav_hsm, make_a_copy=True)
            self.behav.set_role(base_role_str)
            self.set_policy_filter(self.policy_filter, public=False)

    def action_freshness_rule(self, action_name: str | None) -> tuple[tuple[str, ...] | None, bool]:
        """What an action needs from a request before it runs on it: the groups of streams that must have fresh data,
        and whether the processor inputs with a default value may go without (see the @action decorator).

        An override that says nothing (a plain @action) keeps what the action it overrides said: the classes of the
        agent are searched from the most specific one, and the first method of that name that says something wins.

        Args:
            action_name: The name of the action (the method).

        Returns:
            The pair (needs, defaults_have_priority): needs is None for "all the streams of the request".
        """
        needs = None
        defaults_have_priority = None
        if action_name:
            for cls in type(self).__mro__:
                fcn = cls.__dict__.get(action_name)
                if fcn is None or not getattr(fcn, "_is_action", False):
                    continue
                if needs is None:
                    needs = getattr(fcn, "_action_needs", None)
                if defaults_have_priority is None:
                    defaults_have_priority = getattr(fcn, "_action_defaults_have_priority", None)
                if needs is not None and defaults_have_priority is not None:
                    break

        # The agent can give priority to the defaults of its processor inputs, for the actions that read stdin
        priority = bool(defaults_have_priority)
        if needs is not None and "stdin" in needs and getattr(self, "proc_defaults_have_priority", False):
            priority = True
        return needs, priority

    def is_human(self) -> bool:
        """Check if the agent is marked as human in its node.

        Returns:
            True if the agent is in a human, False otherwise.
        """
        if self.node_profile is not None:
            return self.node_profile.get_static_profile()["node_type"] == self.HUMAN
        else:
            return False

    def in_world(self) -> bool:
        """Check if the agent is currently operating within a 'world'.

        Returns:
            True if the agent is in a world, False otherwise.
        """
        if self.node_profile is not None:
            return self.ROLE_STR_TO_BITS[self.node_profile.get_dynamic_profile()['connections']['role']] & 1 == 1
        else:
            return False

    def behaving_in_world(self) -> bool:
        """Checks if the agent's world-specific behavior state machine is currently active.

        Returns:
            True if the world behavior is active, False otherwise.
        """
        assert self.behav is not None
        return self.behav.is_enabled()

    async def send_sample_receipt(self, peer_id: str, sample_dict: dict[str, dict],
                                  accepted: list[tuple[str, str]]) -> None:
        """Tells a peer which stream samples of its message were accepted, among those that ask for a receipt (async).

        Args:
            peer_id: The peer that sent the samples.
            sample_dict: The received samples, as given to get_stream_sample.
            accepted: What get_stream_sample returned for them.
        """
        receipt = {}
        for user_hash, uuid in accepted:
            name = DataProps.name_from_user_hash(user_hash)
            if sample_dict[name].get('receipt'):
                receipt[name] = {'data_uuid': uuid, 'data_tag': sample_dict[name]['data_tag']}
        if receipt:
            await self.node_conn.send(peer_id, channel_trail=None, content_type=Msg.STREAM_SAMPLE_RECEIPT,
                                      content=receipt)

    def get_stream_sample(self, net_hash: str,
                          sample_dict: dict[str, dict[str, torch.Tensor | None | int | str]]) \
            -> list[tuple[str, str]]:
        """Receive and process stream samples that were provided by another agent.

        Args:
            net_hash: The network hash identifying the source of the stream samples.
            sample_dict: A dictionary where keys are stream names and values are dictionaries
                         containing 'data', 'data_tag', and 'data_uuid' for each sample.

        Returns:
            The list of tuples (stream user hash, data UUID) for each added data sample.
        """

        # Let's be sure that the net hash is converted from the user's perspective to the one of the code here
        net_hash = DataProps.normalize_net_hash(net_hash)
        added_data = []

        log.misc(f"Got a stream sample from {net_hash}...")
        if sample_dict is None:
            log.error(f"Invalid sample (expected a dictionary, got None)")
            return added_data

        if net_hash in self.known_streams:
            for name, data_and_tag_and_uuid in sample_dict.items():
                if ('data' not in data_and_tag_and_uuid or
                        'data_tag' not in data_and_tag_and_uuid or
                        'data_uuid' not in data_and_tag_and_uuid):
                    log.error(f"Invalid sample in data stream named {name} (missing one or more keys)")
                    continue

                data, data_tag, data_uuid = (data_and_tag_and_uuid['data'],
                                             data_and_tag_and_uuid['data_tag'],
                                             data_and_tag_and_uuid['data_uuid'])

                # - data must be not None
                # - the stream name must be known
                # - if the UUID associated to our local stream is the same of the data, then we check tag order
                # - if the UUID associated to our local stream is the expected one, we don't check tag order
                skip = False
                reason = None
                has_data = False
                if not skip:
                    if data is None:
                        skip = True
                        reason = "Data is None"
                if not skip:
                    if net_hash not in self.known_streams:
                        skip = True
                        reason = f"The net hash {net_hash} is not a known stream hash"
                if not skip:
                    if name not in self.known_streams[net_hash]:
                        skip = True
                        reason = (f"The data stream named {name} is not present for net hash {net_hash} "
                                  f"(names: {list(self.known_streams[net_hash].keys())})")
                if not skip:
                    has_data = self.known_streams[net_hash][name].has_data(data_uuid)
                    has_this_data_tag = self.known_streams[net_hash][name].get_tag(data_uuid)
                    if has_data:
                        assert data_tag is not None
                        assert has_this_data_tag is not None
                        if data_tag <= has_this_data_tag:
                            skip = True
                            reason = (f"The data tag {data_tag} is less or equal to the already present one "
                                      f"for UUID {data_uuid} "
                                      f"({self.known_streams[net_hash][name].get_tag(data_uuid)})")

                # If we sample can be accepted...
                if not skip:
                    log.misc(f"Accepted sample named {name}: tag={data_tag}, uuid={data_uuid}" +
                             (": it is a new UUID" if not has_data else ""))

                    # Saving the data sample on the known stream objects (its owner already paced it: no delta check)
                    self.known_streams[net_hash][name].set(data, data_tag, uuid=data_uuid, check_delta=False)

                    # Data to return
                    added_data.append((DataProps.user_hash_from_net_hash(net_hash, name), data_uuid))

                    # A form somebody sent us is remembered here, because this is the only point every
                    # message goes through: what a person is shown never reaches their processor, and their
                    # answer would otherwise have nothing to be matched against
                    if isinstance(data, str) and has_fence(data):
                        self.uai_remember_form(DataProps.peer_id_from_net_hash(net_hash), data)

                    # Buffering data, if it was requested and if this sample comes from somebody's processor
                    if (self.buffer_generated_by_others != "none" and
                            DataProps.name_or_group_from_net_hash(net_hash) == "processor"):
                        log.debug(f"[get_stream_sample] Buffering others' processor generated data...")

                        # Getting the streams of the processor of the source agent
                        _processor_stream_dict = self.known_streams[net_hash]
                        _peer_id = DataProps.peer_id_from_net_hash(net_hash)

                        # Setting buffered stream counter
                        clear = False
                        if _peer_id in self.last_buffered_peer_id_to_info:
                            if self.buffer_generated_by_others == "one":
                                _buffered_uuid_to_id = self.last_buffered_peer_id_to_info[_peer_id]["uuid_to_id"]
                                if data_uuid not in _buffered_uuid_to_id:
                                    _id = next(iter(_buffered_uuid_to_id.values()))
                                    _buffered_uuid_to_id.clear()
                                    _buffered_uuid_to_id[data_uuid] = _id
                                    clear = True
                        else:
                            self.last_buffered_peer_id_to_info[_peer_id] = {"uuid_to_id": {}, "net_hash": None}
                        _buffered_uuid_to_id = self.last_buffered_peer_id_to_info[_peer_id]["uuid_to_id"]
                        if data_uuid not in _buffered_uuid_to_id:
                            self.last_buffered_id_counter += 1
                            _buffered_uuid_to_id[data_uuid] = self.last_buffered_id_counter
                        _buffered_id = _buffered_uuid_to_id[data_uuid]

                        # Building net hash to retrieve the buffered stream
                        _group = "buffered" + str(_buffered_id)
                        _name = name + "@" + _group
                        _net_hash = DataProps.build_net_hash(
                            _peer_id,
                            pubsub=False,
                            name_or_group=_group)

                        # If the buffered stream was not created before
                        if _net_hash not in self.known_streams:
                            log.debug(f"[get_stream_sample] Adding a new buffered stream to the list of known "
                                      f"streams, hash: {_net_hash}")
                            for stream_obj in _processor_stream_dict.values():

                                # Same properties of the stream of the processor of the source agent
                                props = stream_obj.get_props().clone()
                                props.set_group("buffered" + str(_buffered_id))
                                props.set_name(props.get_name() + "@" + props.get_group())

                                # Adding the newly created stream
                                self.add_stream(BufferedStream(props=props),
                                                owned=False,
                                                net_hash=_net_hash)

                            # Saving hash of the new buffered stream
                            self.last_buffered_peer_id_to_info[_peer_id]["net_hash"] = _net_hash
                        else:
                            if clear:
                                for stream_obj in self.known_streams[_net_hash].values():
                                    stream_obj.clear_buffer()

                        # Saving sample
                        self.known_streams[_net_hash][_name].set(data, data_tag, uuid=data_uuid)
                        if self.known_streams[_net_hash][_name].get_interaction(data_uuid) is None:
                            interaction = self.known_streams[net_hash][name].get_interaction(data_uuid)
                            if interaction is not None:
                                self.im.add_lazy_stream_to_interaction(
                                    DataProps.user_hash_from_net_hash(_net_hash, _name), interaction)

                # If we decided to skip this sample...
                else:
                    log.misc(f"Skipping sample named {name} received in net hash {net_hash}, "
                             f"tag={data_tag}, uuid={data_uuid}: {reason}")

                    if net_hash not in self.known_streams:
                        log.debug(f"[get_stream_sample] "
                                  f"The net hash {net_hash} was not found in the set of known streams")
                    else:
                        if name not in self.known_streams[net_hash]:
                            log.debug(f"[get_stream_sample] The net hash was known, but the data stream "
                                      f"named {name} is not known")
                        else:
                            log.debug(f"[get_stream_sample] "
                                      f"data={self.known_streams[net_hash][name].props.to_text(data)}")
            return added_data

        # If this stream is not known at all...
        else:
            log.misc(f"Skipping sample from {net_hash} (data stream is unknown)")  # Misc
            return added_data

    async def send_stream_samples(self) -> None:
        """Collect and send stream samples from all owned streams to appropriate recipients (async)."""

        # For each owned net hash...
        for net_hash, streams_dict in list(self.owned_streams.items()):  # A copy: the loop awaits

            # Skipping our processor input
            if DataProps.name_or_group_from_net_hash(net_hash) == "processor_in":
                continue

            # Get samples from all the owned streams: taking notes about the recipient and of what to send (contents)
            interactions_by_uuid = {}
            recipients_by_uuid = {}
            contents_by_uuid = {}
            contents_data_by_uuid = {}

            # Preparing content to send
            valid_samples_count = {}

            # For each stream within this net hash...
            for name, stream in streams_dict.items():
                uuids = stream.get_interaction_uuids()  # We send direct messages only if there is an interaction

                # We do not consider UUID not-paired with interaction in the case of BufferedStream's
                if stream.is_pubsub() and not isinstance(stream, BufferedStream):
                    uuids = list(uuids) + [u for u in stream.get_data_uuids() if u is not None and u not in uuids]

                # Set None as last UUID (it is present in pre-built BufferedStreams)
                # since it is sometimes replaced by the last set reference,
                # and we prefer to give priority to the not-None cases
                if stream.is_pubsub() and stream.has_data(None):
                    uuids = list(uuids) + [None]  # We send by PubSub whenever there is some data with None UUID

                # For each agent who triggered the interaction that generated this data (recipient)
                for uuid in uuids:
                    interaction = stream.get_interaction(uuid)
                    recipient = None

                    # Invalid agent? Skip!
                    if not stream.is_pubsub():
                        assert interaction is not None
                        recipient = self.im.get_recipients(interaction)
                        if len(recipient) == 0:
                            continue

                    # Skipping system-triggered interactions
                    if recipient == [Custom.SYSTEM_INTERACTION_LABEL]:
                        continue

                    # Skipping interactions that already provided all the required data
                    if interaction is not None:
                        if interaction.all_samples_streamed():
                            continue

                    # Get data
                    data = stream.get(requested_by="send_stream_samples", uuid=uuid)
                    data_tag = stream.get_tag(uuid=uuid)

                    assert stream.props is not None
                    log.debug(f"[send_stream_sample] data from stream {stream.props.get_name()} = {data}")

                    if data is not None:
                        count_recipients = len(recipient) if recipient is not None else 1

                        # Force the lazy decode now to avoid race condition afterward (PIL loads only when needed)
                        if isinstance(data, Image):
                            data.load()  # Forcing load here, for safety

                        log.debug(f"[send_stream_samples] Found something in stream {stream.props.get_name()} "
                                  f"uuid={uuid}, data_tag={data_tag}, recipient={recipient}")

                        # Prepare data structures the first time we meet a new recipient
                        if uuid not in contents_by_uuid:
                            interactions_by_uuid[uuid] = interaction
                            recipients_by_uuid[uuid] = recipient
                            contents_by_uuid[uuid] = [{name: {'data': None, 'data_tag': None, 'data_uuid': None}
                                                       for name in streams_dict.keys()}
                                                      for _ in range(0, count_recipients)]
                            contents_data_by_uuid[uuid] = {name: None for name in streams_dict.keys()}
                            valid_samples_count[uuid] = 0

                        # Pack into the prepared data structures
                        for i in range(0, count_recipients):
                            contents_by_uuid[uuid][i][name] = {'data': data,
                                                               'data_tag': data_tag,
                                                               'data_uuid': uuid}

                            # Nobody answers a pubsub sample: its owner would hear from every subscriber
                            if self.node_conn.asks_receipts and stream.receipts and not stream.is_pubsub():
                                contents_by_uuid[uuid][i][name]['receipt'] = True
                        contents_data_by_uuid[uuid][name] = data
                        valid_samples_count[uuid] += 1
                    else:
                        log.debug(f"[send_stream_samples] None data in stream {stream.props.get_name()} uuid={uuid}")

            # Remove recipients of not-net-hash-full-of-contents messages
            uuid_to_remove = []
            for uuid, count in valid_samples_count.items():
                if count == 0:
                    uuid_to_remove.append(uuid)
                    log.debug(f"[send_stream_samples] Cannot send data for {net_hash}, uuid {uuid}, "
                              f"since it is incomplete ({valid_samples_count[uuid]} vs {len(streams_dict)})")
            for uuid in uuid_to_remove:
                del interactions_by_uuid[uuid]
                del recipients_by_uuid[uuid]
                del contents_by_uuid[uuid]
                del contents_data_by_uuid[uuid]
                del valid_samples_count[uuid]

            # If direct message...
            if not Stream.is_pubsub_from_net_hash(net_hash):
                name_or_group = DataProps.name_or_group_from_net_hash(net_hash)

                for uuid, recipients in recipients_by_uuid.items():
                    contents = contents_by_uuid[uuid]
                    content_data = contents_data_by_uuid[uuid]
                    interaction = interactions_by_uuid[uuid]

                    for i, recipient in enumerate(recipients):
                        log.debug(f"[send_stream_samples] " 
                                  f"Sending samples of {net_hash} by direct message to {recipient}...")
                        content = contents[i]
                        for name in content.keys():
                            with self.side(public=streams_dict[name].is_public()):
                                content[name]['data'] = self.hook_before_sending_sample(content_data[name],
                                                                                        content[name]['data_tag'],
                                                                                        net_hash, name, recipient)
                            log.debug(f"[send_stream_samples] "
                                      f"(data_tag={content[name]['data_tag']}, data_uuid={uuid}, "
                                      f"data is None?={content[name]['data'] is None})")

                    # One send per recipient, concurrently (one failure does not cancel the others)
                    results = await asyncio.gather(
                        *(self.node_conn.send(recipient, channel_trail=name_or_group,
                                              content_type=Msg.STREAM_SAMPLE, content=contents[i])
                          for i, recipient in enumerate(recipients)),
                        return_exceptions=True)

                    # Checking result of sending
                    for r in results:
                        if isinstance(r, Exception):
                            log.debug(f"[send_stream_samples] Sending failed: {r}")
                        else:
                            log.debug(f"[send_stream_samples] Sending success")

                    # Increase sent-samples-count on the interaction object
                    if interaction is not None:
                        if any(r is True for r in results):
                            interaction.inc_streamed_samples()

            # If pubsub...
            if Stream.is_pubsub_from_net_hash(net_hash):
                for uuid, recipients in recipients_by_uuid.items():
                    log.debug(f"[send_stream_samples] Sending stream samples of the whole {net_hash} by pubsub...")

                    content = contents_by_uuid[uuid][0]
                    content_data = contents_data_by_uuid[uuid]
                    interaction = interactions_by_uuid[uuid]

                    for name in content.keys():
                        with self.side(public=streams_dict[name].is_public()):
                            content[name]['data'] = self.hook_before_sending_sample(content_data[name],
                                                                                    content[name]['data_tag'],
                                                                                    net_hash, name, None)
                        log.debug(
                            f"[send_stream_samples] (data_tag={content[name]['data_tag']}, data_uuid={uuid}, "
                            f"data is None?={content[name]['data'] is None}")

                    peer_id = Stream.peer_id_from_net_hash(net_hash)  # Guessing agent peer ID from the net hash
                    result = await self.node_conn.publish(peer_id, channel=net_hash,
                                                          content_type=Msg.STREAM_SAMPLE,
                                                          content=content)
                    log.debug(f"[send_stream_samples] PubSub sending returned " + str(result))

                    if interaction is not None and result:
                        interaction.inc_streamed_samples()

    def disable_proc_input(self, public: bool) -> None:
        """Disable the processor input stream of this agent.

        Args:
            public: If True, disables the public input stream, otherwise the private one.
        """
        stream_dict = self.owned_streams[self.get_proc_input_net_hash(public=public)]
        for stream_obj in stream_dict.values():
            if stream_obj.is_public() == public:
                stream_obj.disable()

    def enable_proc_input(self, public: bool) -> None:
        """Enable the processor input stream of this agent.

        Args:
            public: If True, enables the public input stream, otherwise the private one.
        """
        stream_dict = self.owned_streams[self.get_proc_input_net_hash(public=public)]
        for stream_obj in stream_dict.values():
            if stream_obj.is_public() == public:
                stream_obj.enable()

    def set_proc_input(self, data: str | Image | torch.Tensor | None, public: bool = False,
                       uuid: str | None = None, data_type: str = "auto", data_tag: int = -1) -> bool:
        """Set the data in the processor input stream.

        Args:
            data: The data to set in the stream (text, image, or tensor).
            public: If True, targets the public input stream, otherwise the private one.
            uuid: Optional UUID to associate with the data sample.
            data_type: The type of data ("text", "img", "tensor", or "auto" to infer from the data).
            data_tag: The tag associated with the sample (default -1).

        Returns:
            True if the data was successfully set, False otherwise.
        """
        peer_id = self.get_peer_ids()[0] if public else self.get_peer_ids()[1]
        proc_in = self.find_streams(peer_id, "processor_in")
        if proc_in is None or len(proc_in) == 0:
            return False
        for net_hash, stream_dict in proc_in.items():
            if not DataProps.is_pubsub_from_net_hash(net_hash):
                for stream_name, stream_obj in stream_dict.items():
                    assert stream_obj.props is not None
                    if stream_obj.props.is_public() == public:
                        if (data is None or
                                ((data_type == "text" or isinstance(data, str)) and stream_obj.props.is_text()) or
                                ((data_type == "img" or isinstance(data, Image)) and stream_obj.props.is_img()) or
                                ((data_type == "tensor" or isinstance(data, torch.Tensor))
                                 and stream_obj.props.is_tensor())):
                            stream_obj.set(data, uuid=uuid)  # This might fail if the stream is disabled
                            stream_obj.set_tag(data_tag, uuid=uuid)
                            return True
        return False

    def get_tag(self, net_hash: str, uuid: str | None = None) -> int:
        """Get the maximum data tag across all streams associated with the given network hash.

        Args:
            net_hash: The network hash identifying the stream group.
            uuid: Optional UUID of the data sample. If None, the latest tag is returned.

        Returns:
            The maximum data tag found, or -1 if the stream is unknown.
        """
        if net_hash in self.known_streams:
            data_tag = -1
            stream_dict = self.known_streams[net_hash]
            for stream_obj in stream_dict.values():
                t = stream_obj.get_tag(uuid)
                if t is not None:
                    data_tag = max(data_tag, t)
            return data_tag
        return -1

    def set_tag(self, net_hash: str, data_tag: int, uuid: str | None = None) -> None:
        """Set the data tag on all streams associated with the given network hash.

        Args:
            net_hash: The network hash identifying the stream group.
            data_tag: The tag value to set.
            uuid: Optional UUID of the data sample to tag. If None, the latest sample is tagged.
        """
        if net_hash in self.known_streams:
            stream_dict = self.known_streams[net_hash]
            for stream_obj in stream_dict.values():
                stream_obj.set_tag(data_tag, uuid=uuid)

    def get_current_interaction(self) -> Interaction | None:
        """Gets the interaction currently being executed.

        Returns:
            The current interaction, or None.
        """
        return self.im.get_current()

    def force_action_step(self, step: int) -> None:
        """Override the current action step index used in the active behavior.

        Args:
            step: The action step index to force. If negative, the override is cleared.
        """
        self.overridden_action_step = step if step >= 0 else None

    def get_action_step(self) -> int | None:
        """Retrieve the current action step from the agent's private/world behavior.

        Returns:
            The current action step object from the HybridStateMachine's active action, or None if no action.
        """
        assert isinstance(self.behav, HybridStateMachine)
        assert isinstance(self.behav_lone_wolf, HybridStateMachine)
        behav = self.behav if self.behav.is_enabled() else self.behav_lone_wolf
        return behav.get_action_step_idx() if self.overridden_action_step is None else self.overridden_action_step

    def is_last_action_step(self) -> bool | None:
        """Check if the agent's current action (private/world behavior) is on its last step.

        Returns:
            True if the current action was its last step, False otherwise. Returns None if there is no active action.
        """
        if self.im.current is not None:
            return self.im.current.was_last_step_done()
        else:
            return None

    def is_multi_steps_action(self) -> bool:
        """Determines if the current action is a multistep action.

        Returns:
            True if the action is multistep, False otherwise.
        """
        if self.im.current is not None:
            return self.im.current.is_multi_steps()
        else:
            return False

    async def set_policy(self,
                         policy_method_name_or_policy_fcn: str | Callable[[list[Action]], [int, Interaction | None]],
                         public: bool = False) -> bool:
        """Sets the policy to be used in selecting what action to perform in the current state (async).

        Args:
            policy_method_name_or_policy_fcn: The name of a method of the Agent class that implements a policy function.
                It is a function that takes a list of `Action` objects that are candidates for execution, and returns
                the index of the selected action and an ActionRequest object with the action-requester details
                (requester, arguments, time, and UUID), or -1 and None if no action is selected.
                By design, every agent implements a basic policy function named "policy_default".
            public: If True, the policy will be applied to the public HSM, otherwise to the private/world one.

        Returns:
            True if the policy was successfully set, False otherwise.
        """
        if isinstance(policy_method_name_or_policy_fcn, str):
            policy_fcn = getattr(self, policy_method_name_or_policy_fcn, None)
            if not callable(policy_fcn):
                return False
            behav = self.behav if not public else self.behav_lone_wolf
            assert isinstance(behav, HybridStateMachine)
            policy_fcn: Callable[[int, Interaction | None, list[Action], dict], tuple[int, Interaction | None]] | None
            behav.set_policy(policy_fcn)
            return True
        elif callable(policy_method_name_or_policy_fcn):
            policy_fcn = policy_method_name_or_policy_fcn
            behav = self.behav if not public else self.behav_lone_wolf
            assert isinstance(behav, HybridStateMachine)
            policy_fcn: Callable[[int, Interaction | None, list[Action], dict], tuple[int, Interaction | None]] | None
            behav.set_policy(policy_fcn)
            return True
        return False

    def set_policy_filter(self,
                          filter_method_name_or_policy_fcn: str | Callable[
                              [int, Interaction | None, list[Action], dict], [int, Interaction | None]] | None,
                          public: bool = False) -> bool:
        """Sets the policy filter function, which overrides the action selected by the policy in the current state.

        Args:
            filter_method_name_or_policy_fcn: The name of a method of the Agent class or a function that implements a
                policy filtering function, overriding what the policy decided.
                It is a function that takes what the policy decided, a list of `Action` objects that are candidates
                for execution, and a dictionary with customizable field (always including the "agent" key, with a ref
                to the current agent) and returns the index of the selected action and an ActionRequest object with the
                action-requester details (requester, arguments, time, and UUID), or -1 and None
                if no action is selected.
                By design, every agent comes with no filtering active.
            public: If True, the filter will be applied to the public HSM, otherwise to the private/world one.

        Returns:
            True if the filter was successfully set, False otherwise.
        """
        if isinstance(filter_method_name_or_policy_fcn, str):
            filter_fcn: Callable | None = getattr(self, filter_method_name_or_policy_fcn, None)
            if not callable(filter_fcn):
                return False
            if public:
                self.policy_filter_lone_wolf = filter_fcn
                assert isinstance(self.behav_lone_wolf, HybridStateMachine)
                self.behav_lone_wolf.set_policy_filter(self.policy_filter_lone_wolf, self.policy_filter_lone_wolf_opts)
                self.policy_filter_lone_wolf_opts['agent'] = self  # Forced (do it *after* set_policy_filter)
                self.policy_filter_lone_wolf_opts['public'] = True
            else:
                self.policy_filter = filter_fcn
                assert isinstance(self.behav, HybridStateMachine)
                self.behav.set_policy_filter(self.policy_filter, self.policy_filter_opts)
                self.policy_filter_opts['agent'] = self  # Forced (do it *after* set_policy_filter)
                self.policy_filter_opts['public'] = False
            return True
        elif callable(filter_method_name_or_policy_fcn):
            if public:
                self.policy_filter_lone_wolf = filter_method_name_or_policy_fcn
                assert isinstance(self.behav_lone_wolf, HybridStateMachine)
                self.behav_lone_wolf.set_policy_filter(self.policy_filter_lone_wolf, self.policy_filter_lone_wolf_opts)
                self.policy_filter_lone_wolf_opts['agent'] = self  # Forced (do it *after* set_policy_filter)
                self.policy_filter_lone_wolf_opts['public'] = True
            else:
                self.policy_filter = filter_method_name_or_policy_fcn
                assert isinstance(self.behav, HybridStateMachine)
                self.behav.set_policy_filter(self.policy_filter, self.policy_filter_opts)
                self.policy_filter_opts['agent'] = self  # Forced (do it *after* set_policy_filter)
                self.policy_filter_opts['public'] = False
            return True
        return False

    # noinspection PyMethodMayBeStatic
    def policy_default(self, actions_list: list[Action]) -> tuple[int, Interaction | None]:
        """This is the default policy for selecting which action to execute from a list of feasible actions.
        It prioritizes actions that have been explicitly requested (i.e., have pending requests) on a first-come,
        first-served basis. If no requested actions are found, it then selects the first action in the list that is
        marked as `ready`.

        Args:
            actions_list: A list of `Action` objects that are candidates for execution.

        Returns:
            The index of the selected action and an ActionRequest object with the requester details (requester,
                arguments, time, and UUID), or -1 and None if no action is selected.
        """
        for i, action in enumerate(actions_list):
            if action.is_high_priority:
                _list_of_requests = action.get_list_of_interactions()
                _selected_action_idx = i
                _selected_interaction = _list_of_requests.get_oldest_interaction() \
                    if len(_list_of_requests) > 0 else None
                return _selected_action_idx, _selected_interaction
        for i, action in enumerate(actions_list):
            _list_of_requests = action.get_list_of_interactions()
            if len(_list_of_requests) > 0:  # The process action has more priority
                _selected_action_idx = i
                _selected_interaction = _list_of_requests.get_oldest_interaction()
                return _selected_action_idx, _selected_interaction
        for i, action in enumerate(actions_list):
            if action.is_ready(consider_interactions=False):
                _selected_action_idx = i
                _selected_interaction = None
                return _selected_action_idx, _selected_interaction
        _selected_action_idx = -1
        _selected_interaction = None
        return _selected_action_idx, _selected_interaction

    def hook_proc_tweak_inputs(self, inputs: Any) -> Any:
        """A callback method that saves the inputs to the processor right before execution.

        Args:
            inputs: The data inputs for the processor.

        Returns:
            The same inputs passed to the function.
        """
        self.proc_last_inputs = inputs
        return inputs

    def hook_proc_tweak_outputs(self, outputs: Any) -> Any:
        """A callback method that saves the outputs from the processor right after execution.

        Args:
            outputs: The data outputs from the processor.

        Returns:
            The same outputs passed to the function.
        """
        self.proc_last_outputs = outputs
        return outputs

    def uai_preprocess(self, text: str) -> tuple[str, dict | None]:
        """A callback method that renders an interactive message for the processor, right before execution.

        It is called by ModuleWrapper.forward on every text input that carries protocol blocks, and only when
        the module is a real processor: a passthrough echoes wire text and is skipped. The stream keeps the
        message as it arrived; what is rewritten here is only what the module is handed.

        Args:
            text: The raw text of the message, blocks included.

        Returns:
            A tuple with the text the module should read (every block replaced by its alternative text) and the
            spec of the form it is being asked, if any, which is what the answer will be matched against.
        """
        parts = parse_message(text)
        return parts_to_model_text(parts), newest_form(parts)

    def uai_merge_reads(self, spec: dict, attempts: list) -> tuple:
        """Reads every attempt of the turn against the form and merges what they gave.

        Later attempts override earlier ones on conflict, so an answer can be built across the corrective
        rounds of one turn: what was already read stays good, and the processor is asked only for what is
        still missing. An attempt whose reading is addressed to a different form contributes nothing.

        Args:
            spec: The form being answered.
            attempts: The texts the processor produced this turn, oldest first.

        Returns:
            A tuple: the merged values when they satisfy the form, meaning nothing required is missing
            AND the latest attempt raised no complaint (else None); the event describing the merged
            reading; and the texts, oldest first, that anything was read from, which is what the raw of
            the encoded block lists (the last attempt alone, when nothing was ever readable).
        """
        merged, contributors, issues, last_via = {}, [], {}, VIA_FREETEXT
        for t in attempts:
            _, e = read_answer(t, spec)
            if e is None or (e.to is not None and e.to != spec.get("id")):
                continue
            if e.values:
                contributors.append(t)
                merged.update(e.values)
            issues = dict(e.issues) if e.issues else {}  # Only the LATEST attempt's complaints stand
            last_via = e.via

        # A field the latest attempt complained about is not "missing" (it was addressed, badly): the
        # correction words the complaint, never a self-contradictory "you said nothing about it"
        missing = [f["name"] for f in interactive_fields(spec)
                   if f.get("required") and f["name"] not in merged and f["name"] not in issues]
        event = ReplyEvent(to=spec.get("id"), name=spec.get("name"), values=merged, missing=missing,
                           issues=issues, raw=attempts[-1] if attempts else "", via=last_via,
                           duplicate=False)

        # Complete only when nothing required is missing AND the latest attempt raised no complaint: a
        # fresh out-of-range value is a retraction being corrected, never something to ship over
        return (merged if not missing and not issues else None), event, (contributors or attempts[-1:])

    def uai_postprocess(self, text: str, spec: dict, attempt: int = 0, asked_now: bool = True,
                             model_view: str | None = None, attempts: list | None = None) -> AnswerOutcome:
        """A callback method that decides what becomes of the processor's answer to a form, after execution.

        A block is a message with a contract on its format, and an answer that does not honour it is not
        sent as it is: a model is asked again within the same turn, with a corrective prompt, until it
        satisfies the form, the retries are spent, or the interaction is about to expire; a person at a
        keyboard is told what is wrong and nothing travels until they answer again. A world that wants its
        own reading of what its agents write (a domain-specific vocabulary, a legacy format) overrides this
        method, or the ones it delegates to, in its role file: the override is inherited by every agent that
        joins.

        Args:
            text: What the processor produced.
            spec: The spec of the form being answered, as returned by uai_preprocess or remembered from
                an earlier message.
            attempt: How many times the processor has already been asked again in this turn.
            asked_now: True when the form was handed to the processor in this very call, False when it was
                remembered from an earlier message (then a free text is ordinary chat, not a refusal).
            model_view: What the processor read the first time, for the corrective prompt.
            attempts: Every text the processor produced this turn, oldest first (the current one last):
                an answer can be completed across the corrective rounds, and the block's raw lists the
                texts its values were read from.

        Returns:
            The outcome: what should travel (a single block carrying its own readable projection, contract
            section 3.6, or None for the words as written), the prompt to ask again with, or a withhold.
        """
        values, event = read_answer(text, spec)
        raw_texts = [text]

        # From the second round on, the attempts are read together: later ones override earlier ones on
        # conflict, so a processor asked only for what was missing does not have to repeat the rest. A
        # block the processor wrote on its own is never merged over: it is theirs, and is handled below
        attempts = [t for t in (attempts or []) if isinstance(t, str) and t.strip()]
        if len(attempts) > 1 and (event is None or event.via != VIA_BLOCK):
            values, event, raw_texts = self.uai_merge_reads(spec, attempts)

        if values is not None:

            # The words the answer was read from travel inside the block, verbatim: transparent for every
            # receiver, there for whoever asks (an audit, a stat, a study of how the answer was phrased)
            answer = encode_reply(spec, values, raw=raw_texts)

            # Whatever leaves here is wire text, and a world may still cut it to its own size limit: an answer
            # that would push the message past what such limits usually are is not worth breaking
            if len(answer.encode("utf-8")) > MAX_OUTPUT_BYTES:
                return AnswerOutcome()
            self.uai_forget_form(spec)
            return AnswerOutcome(text=answer)

        # A block the processor wrote on its own (a widget, a model writing JSON) is theirs and travels as it
        # is; if it answers the form remembered here, that form is over, and what is typed next is not bound
        # to it any more
        if event is not None and event.via == VIA_BLOCK:
            if event.to == spec.get("id"):
                self.uai_forget_form(spec)
            return AnswerOutcome()

        # Nothing to read, or a text that was never an answer while a form was merely pending from before:
        # the words travel as they are. Once the processor has been asked again, though, a free text is a
        # refusal like any other; and so is silence, when the form was handed over in this very turn: an
        # empty answer to a question just asked is a refusal to answer it, not a message (an empty answer
        # to an unrelated turn, with a form merely pending from before, is ordinary silence and travels).
        # A person at a terminal is the exception to the free pass: a form is the last thing they were
        # shown, their next line IS the answer to it, and one that cannot be read is told and withheld
        # rather than delivered as if it were the reply (their form is always "merely pending", since what
        # they are shown never goes through their processor, so without this they would never be held)
        if event is None or (event.via == VIA_FREETEXT and not asked_now and attempt == 0
                             and not self.uai_can_reprompt_person()):
            if not text.strip() and (asked_now or attempt > 0):
                return self.uai_answer_fell_short(text, spec, None, attempt, model_view)
            return AnswerOutcome()
        return self.uai_answer_fell_short(text, spec, event, attempt, model_view, attempts=raw_texts)

    def uai_answer_fell_short(self, text: str, spec: dict, event: Any, attempt: int,
                                   model_view: str | None = None, attempts: list | None = None) -> AnswerOutcome:
        """A callback method for an answer that was meant for a form and does not satisfy it.

        Args:
            text: What was written.
            spec: The form it was meant to answer.
            event: How the text was read, carrying "missing" and "issues" (or nothing at all, for free
                text); after a corrective round it describes the MERGED reading of every attempt.
            attempt: How many times the processor has already been asked again in this turn.
            model_view: What the processor read the first time, if known.
            attempts: The texts, oldest first, the event's values were read from: what the raw of an
                encoded partial lists (the current text alone, when not given).

        Returns:
            The outcome, see uai_postprocess.
        """

        # A person at a terminal is told what is wrong, through the same sink every message to them goes
        # through, and asked to write again: nothing travels, the form stays pending, their next line is read
        # against it. A person in the web application cannot be told (what this node prints never reaches
        # their chat, and their bubble is already on their screen): their words travel as written, and the
        # widget is their way to answer a form.
        if has_human_processor(self):
            if not self.uai_can_reprompt_person():
                return AnswerOutcome()

            # rep=True: two failed attempts in a row often word the SAME complaint, and the screen sink
            # suppresses consecutive identical lines; the person must see the reprompt every single time
            log.user(f"⚠️ {reprompt_person(spec, event)}", rep=True)
            return AnswerOutcome(withhold=True)

        # A module that gives back what it was given is a relay, not the author: there is nobody to ask
        if self.uai_module_echoes():
            return AnswerOutcome()

        # The exchange is about to expire: asking once more would produce an answer nobody is waiting for,
        # and an answer that never honoured the form is discarded rather than sent
        if self.uai_time_left() <= 0.:
            log.misc(f"The answer to '{spec.get('name', spec.get('id'))}' never satisfied it and the "
                     f"interaction is expiring: nothing is sent ({describe_answer(spec, event)})")
            return AnswerOutcome(withhold=True)

        if attempt < self.UAI_MAX_RETRIES:
            return AnswerOutcome(retry=retry_prompt(spec, text, event, model_view))

        # The retries are spent and nothing was ever said: silence has no words to send, and an empty
        # string must not reach whoever asked as if it were an answer, so it is withheld like an
        # expiring one (the form stays pending, the asker times out instead of reading an empty ballot)
        if not text.strip():
            log.misc(f"The answer to '{spec.get('name', spec.get('id'))}' was never given after "
                     f"{attempt} more attempts: nothing is sent")
            return AnswerOutcome(withhold=True)

        # The retries are spent: what travels is one reply block carrying whatever could be read and the
        # words themselves as its raw, so that whoever asked gets the values there are, learns what is
        # missing, and can still read how the answer was phrased. The form is over either way
        log.misc(f"The answer to '{spec.get('name', spec.get('id'))}' still does not satisfy it after "
                 f"{attempt} more attempts, it travels as a reply carrying its words: "
                 f"{describe_answer(spec, event)}")
        partial = encode_partial(spec, attempts if attempts else text, event)
        if partial is not None:
            self.uai_forget_form(spec)
        return AnswerOutcome(text=partial)

    def uai_time_left(self) -> float:
        """Seconds still worth spending on the current turn before the interaction that asked expires.

        An interaction lives at most Custom.DEFAULT_INTER_TIMEOUT seconds, less when it carries its own
        timeout; a margin is kept, since whoever asked created their copy earlier than this agent did.
        A self-driven turn has no asker waiting, and gets the default budget.
        """
        budget = Custom.DEFAULT_INTER_TIMEOUT
        interaction = self.get_current_interaction()
        if interaction is not None and not interaction.is_system():
            if interaction.timeout is not None and interaction.timeout > 0.:
                budget = min(budget, interaction.timeout)
            budget -= self.clock.get_time() - interaction.timestamp_created
        return budget - self.UAI_DEADLINE_MARGIN

    def uai_can_reprompt_person(self) -> bool:
        """Tells whether the person behind this agent can read what this node prints and write again.

        True at a terminal. In the browser the agent runs under Pyodide and what it prints does not reach
        the person's chat, so there is nobody to ask.
        """
        return has_human_processor(self) and sys.platform != "emscripten"

    def uai_module_echoes(self) -> bool:
        """Tells whether the processor gives back what it is handed (a person, a relay), in which case what
        it produces is never rewritten on the way in and is never asked again on the way out."""
        return self.proc is not None and bool(getattr(self.proc.module, "UAI_ECHOES_INPUT", False))

    def uai_peer(self) -> str | None:
        """The peer this processor turn is talking to.

        It is whoever asked, when the turn was requested by somebody. When an agent writes on its own
        initiative, which is what a person at a keyboard does, the turn is a system one: then it is whoever
        that person is writing to, and failing that the partner the behavior is pointing at.
        """
        interaction = self.get_current_interaction()
        if interaction is not None and not interaction.is_system() and interaction.requester is not None:
            return interaction.requester
        if self.uai_writing_to is not None:
            return self.uai_writing_to
        behav = self.behav if self.behaving_in_world() else self.behav_lone_wolf
        wildcards = behav.get_wildcards() if behav is not None else {}
        return wildcards.get(Custom.PARTNER_WILDCARD)

    def uai_remember_form(self, peer_id: str | None, text: str) -> None:
        """A callback method that remembers the last form a peer sent, to match a future answer against it.

        This exists because the two halves of an exchange travel apart: what a person is shown never goes
        through their processor, while their answer does, so without this the answer would have nothing to
        be matched against. A form is remembered for as long as the interaction that asked it can live; a
        world that needs more than the last form per peer (several open at a time, a duplicate flag)
        overrides this together with uai_pending_form, uai_pending_view and uai_forget_form.

        Args:
            peer_id: Who sent the message.
            text: The message, as it arrived.
        """
        if peer_id is None or not isinstance(text, str):
            return
        parts = parse_message(text)
        spec = newest_form(parts)
        if spec is None:
            return
        self.uai_inbox.pop(peer_id, None)  # Re-inserted below, so that the oldest entry stays first

        # The rendered message is kept beside the spec: a corrective prompt built long after the message
        # arrived can then restate the whole question, not only the form's own instruction
        self.uai_inbox[peer_id] = (spec, self.clock.get_time(), parts_to_model_text(parts))
        while len(self.uai_inbox) > MAX_INBOX_PEERS:
            self.uai_inbox.pop(next(iter(self.uai_inbox)))

    def uai_pending_form(self) -> dict | None:
        """A callback method that returns the form this agent is expected to be answering, if any."""
        peer_id = self.uai_peer()
        entry = self.uai_inbox.get(peer_id) if peer_id is not None else None
        if entry is None:
            return None
        spec, remembered_at = entry[0], entry[1]

        # Older than any interaction can be, so nobody is waiting for an answer any more
        if self.clock.get_time() - remembered_at > Custom.DEFAULT_INTER_TIMEOUT:
            del self.uai_inbox[peer_id]
            return None
        return spec

    def uai_pending_view(self) -> str | None:
        """A callback method that returns the message that carried the pending form, as a processor reads
        it (every block replaced by its alternative text), when it is still known. A corrective prompt for
        a form remembered from an earlier message uses it to restate the question that was actually asked,
        instead of repeating the form's instruction alone."""
        if self.uai_pending_form() is None:
            return None
        peer_id = self.uai_peer()
        entry = self.uai_inbox.get(peer_id) if peer_id is not None else None
        return entry[2] if entry is not None else None

    def uai_forget_form(self, spec: dict) -> None:
        """A callback method that forgets a remembered form once an answer to it has travelled.

        A form is answered once: forgetting it keeps a later message, which might well read as another
        answer, from being delivered as a second one to something that is over.
        """
        peer_id = self.uai_peer()
        entry = self.uai_inbox.get(peer_id) if peer_id is not None else None
        if entry is not None and entry[0].get("id") == spec.get("id"):
            del self.uai_inbox[peer_id]

    # noinspection PyUnusedLocal
    # noinspection PyMethodMayBeStatic
    def hook_before_sending_sample(self, data: Any, data_tag: int,
                                   net_hash: str, stream_name: str, recipient: str | None) -> Any:
        """A callback method that handles the steam data right before sending it through the network.

        Args:
            data: The stream data sample.
            data_tag: The tag of the sample.
            stream_name: The name of the data stream.
            net_hash: The net hash of the whole stream.
            recipient: The (planned) recipient of this sample (or None in case of pubsub).

        Returns:
            The same data passed to the function.
        """
        return data

    def remove_peer_from_agent_status_attrs(self, peer_id: str) -> None:
        """Remove a peer ID from the status of the agent, assuming it to be the represented by attributes that start
        with '_'."""
        for attr_name in dir(self):
            if attr_name.startswith("_") and (not attr_name.startswith("__") and not attr_name.startswith("_Agent")
                                              and not attr_name.startswith("_WAgent")):
                try:
                    value = getattr(self, attr_name)
                    if isinstance(value, list):
                        setattr(self, attr_name, [v for v in value if v != peer_id])
                    elif isinstance(value, set):
                        value.discard(peer_id)
                    elif isinstance(value, dict):
                        if peer_id in value:
                            del value[peer_id]
                except AttributeError:
                    continue  # Skip read-only attributes

    def streams_to_str(self) -> str:
        """Return a formatted string listing all known streams, marking owned ones with an asterisk.

        Returns:
            A multi-line string representation of the known streams.
        """
        return "Streams:\n" + "\n".join([(("   @" if user_hash in self.owned_streams_by_user_hash else "   ") +
                                          DataProps.peer_id_from_user_hash(user_hash) + " => " +
                                          str(stream).replace("\n", "\n   "))
                                         for user_hash, stream in self.known_streams_by_user_hash.items()])

    def agent_state_dict(self) -> dict:
        """Returns a dictionary containing an instance of the agent's state that can be saved."""
        save_in_state = ['world_profile', 'world_role_fsms']
        return {k: getattr(self, k) for k in save_in_state}

    def save(self, where: str = "") -> bool:
        """Save the agent's state, including its processor and other attributes, to a specified location.

        Args:
            where: The directory path where the agent's state should be saved. Defaults to "".

        Returns:
            True upon successful saving.

        Raises:
            IOError: If there is an issue with file operations (e.g., directory creation, writing files).
            TypeError, ValueError, RuntimeError: For other potential issues during serialization or saving.
        """
        if not (isinstance(self.proc, ModuleWrapper) and isinstance(self.proc.module, torch.nn.Module)):
            return False

        if where == '':
            if self.node_identity_dir is None or len(self.node_identity_dir) == 0:
                return False
            where = os.path.join(self.node_identity_dir, "agent_state")  # Default save path

        os.makedirs(where, exist_ok=True)

        # Saving the processor
        if self.proc is not None and self.proc_updated_since_last_save:
            assert isinstance(self.proc, ModuleWrapper)
            proc: ModuleWrapper = self.proc
            assert isinstance(proc.module, torch.nn.Module)

            pt_final = os.path.join(where, f"{self.node_name}.pt")
            pt_tmp = pt_final + ".tmp"
            try:
                checkpoint = {
                    'model_state_dict': proc.module.state_dict(),
                }

                # If your agent has an optimizer, save its state too
                assert self.proc_opts is not None
                if self.proc_opts.get('optimizer', None) is not None:
                    checkpoint['optimizer_state_dict'] = self.proc_opts['optimizer'].state_dict()

                torch.save(checkpoint, pt_tmp)
                os.replace(pt_tmp, pt_final)  # Atomic move
                self.proc_updated_since_last_save = False
            except Exception as e:
                if os.path.exists(pt_tmp):
                    os.remove(pt_tmp)
                log.error(f"Error saving processor: {e}")
                raise e

        # Save Agent State
        pkl_final = os.path.join(where, f"{self.node_name}.pkl")
        pkl_tmp = pkl_final + ".tmp"
        try:
            state = self.agent_state_dict()
            with open(pkl_tmp, "wb") as f:
                pickle.dump(state, f)
            os.replace(pkl_tmp, pkl_final)
        except Exception as e:
            log.error(f"Could not save " + ("agent" if not self.is_world else "world") + f": {e}")
            if os.path.exists(pkl_tmp):
                os.remove(pkl_tmp)
            raise e

        return True

    def load(self, where: str = "") -> bool:
        """Load the agent's state from a specified location.

        Args:
            where: The directory path from which the agent's state should be loaded. Defaults to "".

        Returns:
            True if loading succeeded.
        """
        if not (isinstance(self.proc, ModuleWrapper) and isinstance(self.proc.module, torch.nn.Module)):
            return False

        if where == '':
            if self.node_identity_dir is None or len(self.node_identity_dir) == 0:
                return False
            where = os.path.join(self.node_identity_dir, "agent_state")  # Default save path

        # Check if directory exists
        if not os.path.exists(where):
            log.error("No state folder found for " + ("agent" if not self.is_world else "world") +
                      f" {self.node_name}.")
            return False

        # Check if the specific pickle file exists
        pkl_path = os.path.join(where, f"{self.node_name}.pkl")
        if not os.path.exists(pkl_path):
            log.error("No saved state found for " + ("agent" if not self.is_world else "world") +
                      f" {self.node_name}.")
            return False

        # Loading the agent state dictionary
        try:
            with open(pkl_path, "rb") as f:
                agent_state_dict = pickle.load(f)
        except Exception as e:
            raise Exception(f"Error loading pickle file at {pkl_path}: {e}")

        # Update self's attributes with the loaded object's attributes
        self.__dict__.update(agent_state_dict)

        # Check if we also need to load the processor state
        pt_path = os.path.join(where, f"{self.node_name}.pt")
        load_proc = self.proc is not None and os.path.exists(pt_path)
        if load_proc:
            try:
                assert self.proc is not None
                assert self.proc_opts is not None
                proc: ModuleWrapper = self.proc
                assert isinstance(proc.module, torch.nn.Module)
                checkpoint = torch.load(pt_path)
                if isinstance(checkpoint, dict) and 'model_state_dict' in checkpoint:
                    proc.module.load_state_dict(checkpoint['model_state_dict'])

                    # Restore Optimizer to proc_opts
                    if 'optimizer_state_dict' in checkpoint and self.proc_opts.get('optimizer') is not None:
                        self.proc_opts['optimizer'].load_state_dict(checkpoint['optimizer_state_dict'])
                else:
                    proc.module.load_state_dict(checkpoint)
            except Exception as e:
                raise Exception(f"Error loading processor state: {e}")

        return True

    def get_last_sent_interaction(self) -> Interaction:
        """Gets the last interaction this agent sent.

        Returns:
            The last sent interaction.
        """
        return self.last_sent_interaction

    def __str__(self) -> str:
        """String representation of an agent.

        Returns:
            A formatted string describing the agent's current state and relationships.
        """
        s = ("[" + ("Agent" if not self.is_world else "World") + "]"
             + f" {self.node_name} (role: {self.node_profile.get_dynamic_profile()['connections']['role']})")
        if len(self.world_masters) > 0:
            s += "\n\t- known world masters:"
            for _s in self.world_masters.keys():
                s += "\n\t\t" + str(_s)
        if len(self.world_agents) > 0:
            s += "\n\t- known agents living in the same world (non-world-masters):"
            for _s in self.world_agents.keys():
                s += "\n\t\t" + str(_s)
        if len(self.public_agents) > 0:
            s += "\n\t- known lone wolves:"
            for _s in self.public_agents.keys():
                s += "\n\t\t" + str(_s)
        if len(self.known_streams) > 0:
            s += "\n\t- known_streams:"
            for _s in self.known_streams:
                s += "\n\t\t" + str(_s)
        s += "\n\t- behaviour (public):"
        s += "\n\t\t" + (str(self.behav_lone_wolf).replace("\n", "\n\t\t")
                         if self.behav_lone_wolf is not None else "none")
        s += "\n\t- behaviour (private):"
        s += "\n\t\t" + (str(self.behav).replace("\n", "\n\t\t") if self.behav is not None else "none")
        s += "\n\t- processor:"
        s += "\n\t\t" + (str(self.proc).replace("\n", "\n\t\t") if self.proc is not None else "none")
        return s

    async def on_send_event(self, peer_id: str, event: dict) -> None:
        """Reacts to an event of the send queue of a peer: override it in an agent or world (async).

        Called at the tick boundary (never inside behave()), after send_status was updated. Event types: "written"
        (messages up to event["seq"] left on the stream), "write_failed" (kept for a retry), "recovered", "refused"
        (a full queue refused event["count"] messages), "queue_dropped" (event["count"] messages lost, with
        event["reason"]: max_attempts, max_age or explicit). The default does nothing. Never fires in the browser.

        Args:
            peer_id: The peer.
            event: The event (see P2P.pop_send_events for its fields).
        """
        pass

    def on_input_read(self, uuid: str, data_tag: int) -> None:
        """Reacts to the processor taking its input: override it in an agent. The default does nothing.

        In the browser the node sets this hook on the agent itself, for the marks of the chat.

        Args:
            uuid: The UUID of the interaction the input belongs to.
            data_tag: The tag of the input (the output of the processor gets the same UUID and tag).
        """
        pass

    def on_sample_copied(self, from_uuid: str, from_tag: int, to_uuid: str, to_tag: int) -> None:
        """Reacts to a sample being copied under the UUID of a new interaction, which is how it leaves: override it in
        an agent. The default does nothing.

        In the browser the node sets this hook on the agent itself, for the marks of the chat.

        Args:
            from_uuid: The UUID the sample had.
            from_tag: The tag the sample had.
            to_uuid: The UUID of its copy.
            to_tag: The tag of its copy.
        """
        pass

    async def on_sample_receipt(self, peer_id: str, receipt: dict[str, dict[str, int | str]]) -> None:
        """Reacts to the receipt of a stream sample that this agent sent: override it in an agent (async).

        It comes only to a node created with ask_receipts=True, and only for the direct samples (not pubsub) accepted
        by a peer that knows the receipts. A stream can opt out (Stream.disable_receipts). A missing receipt does not
        say that the sample is lost, and nothing is sent again. The default does nothing.

        Args:
            peer_id: The peer that accepted the sample.
            receipt: For the name of each accepted stream, the 'data_uuid' and 'data_tag' of its sample.
        """
        pass

    async def on_transfer_progress(self, peer_id: str, direction: str, seq: int, done: int, total: int,
                                   files: list[str], reason: str | None) -> None:
        """Reacts to the progress of a message larger than a chunk (a chunked message, or a file message): override
        it in an agent or world, e.g. to show a percentage (async).

        Called at the tick boundary, throttled (at the first and last chunk, and in between at most every half second
        and every 1%), after transfers was updated. A restart from the first chunk (a broken stream) reports a smaller
        done again. A dropped received message reports its reason. Never fires in the browser.

        Args:
            peer_id: The peer.
            direction: "send" (bytes written to the transport, at most a chunk ahead of the peer) or "receive" (bytes
                received).
            seq: The sequence number of the message in the queue of the sender (for "send", the one of its ticket).
            done: Bytes so far.
            total: Bytes of the whole message (for a file message, the files and the message together).
            files: The names of the files of a file message (empty for a chunked message).
            reason: None, or why a received message was dropped (e.g. "timeout", "hash_mismatch", "too_large").
        """
        pass

    async def _handle_transfer_event(self, ev: dict) -> None:
        """Keeps transfers current for one progress or receive-drop event, then runs on_transfer_progress (async).

        Framework-internal, called by the node at the tick boundary. A raising hook is logged.

        Args:
            ev: The event (type "progress", "receive_progress" or "receive_dropped"; see P2P.pop_send_events).
        """
        peer_id, ev_type = ev.get("peer_id"), ev.get("type")
        if peer_id is None:
            return
        direction = "send" if ev_type == "progress" else "receive"
        key = (peer_id, direction, int(ev.get("seq", 0)))
        done, total = int(ev.get("bytes", 0)), int(ev.get("total", 0))
        reason = ev.get("reason") if ev_type == "receive_dropped" else None
        if reason is not None or done >= total:
            self.transfers.pop(key, None)
        else:
            self.transfers[key] = {"done": done, "total": total, "kind": ev.get("kind"), "files": ev.get("files") or [],
                                   "attempt": ev.get("attempt", 0), "time": ev.get("time")}
        try:
            await self.on_transfer_progress(peer_id, direction, key[2], done, total, ev.get("files") or [], reason)
        except Exception as e:
            log.error(f"on_transfer_progress raised for {peer_id} ({ev_type}): {e}")

    async def _handle_send_event(self, ev: dict) -> None:
        """Keeps send_status current for one event of the send queues, then runs the on_send_event hook (async).

        Framework-internal, called by the node at the tick boundary. A raising hook is logged and does not break the
        bookkeeping or the tick.

        Args:
            ev: The event (see P2P.pop_send_events for its fields).
        """
        peer_id = ev.get("peer_id")
        if peer_id is None:
            return  # events_lost: nothing per peer
        st = self.send_status.setdefault(peer_id, {"state": "ok", "refused": 0, "dropped": 0, "last_written_seq": 0,
                                                   "last_error": None, "last_change": None})
        ev_type = ev.get("type")
        if ev_type == "written":
            st["last_written_seq"] = ev.get("seq", st["last_written_seq"])
            st["state"] = "ok"  # After a drop the failures start from zero: a write is the recovery
        elif ev_type == "write_failed":
            st["state"], st["last_error"] = "failing", ev.get("error")
        elif ev_type == "recovered":
            st["state"] = "ok"
        elif ev_type == "refused":
            st["refused"] += ev.get("count", 1)
        elif ev_type == "queue_dropped":
            st["state"] = "dropped"
            st["dropped"] += ev.get("count", 0)
            st["last_error"] = ev.get("error") or st["last_error"]
        st["last_change"] = ev.get("time")
        try:
            await self.on_send_event(peer_id, ev)
        except Exception as e:
            log.error(f"on_send_event raised for {peer_id} ({ev_type}): {e}")

    def _finish_stepwise(self, interaction: Interaction, healthy: bool) -> None:
        """Terminal cleanup of a stepwise run: clear the mark and hand back the pedantic
        grant (same restore dance as send(wait_completion=True)). On a healthy completion
        inside a multi-step interaction the framework-forced default is kept, so the
        remaining steps retain their retry semantics; on errors and give-ups the strip is
        unconditional, so the failure is a single discard and cannot loop."""
        interaction.clear_mark()
        action_ref = interaction.action_ref
        assert isinstance(action_ref, Action)
        if not action_ref.is_pedantic_by_default():
            if not healthy or not interaction.is_multi_steps():
                action_ref.set_timeout(-1.)

    async def _send(self, interaction: Interaction | None = None,
                    action_name: str | None = None,
                    target: str | list[str] | None = None,
                    action_kwargs: dict | None = None,
                    streams: dict[str, str | list[str]] | list[str] | None = None,
                    data_samples: list | dict[str, torch.Tensor | Image | str] | None = None,
                    num_steps: int = -1,
                    timeout: float = -1.,
                    from_state: str | None = None,
                    to_state: str | None = None,
                    callback: str | None = None,
                    forced_uuid: str | None = "do_not_force",
                    id: str | None = "random",
                    copy_sys: bool = False,
                    volatile: bool = False,
                    num_samples_to_stream: int = -1) -> Interaction | None:
        """Send an interaction request to one or more target agents (async).

        Accepts either a pre-built :class:`Interaction` object *or* raw arguments from which one will be created.

        Args:
            interaction: A pre-built Interaction.
            action_name: The action name (str) if building one from raw args.
                Ignored when a pre-built Interaction is provided.
            target: Peer ID (or wildcard such as ``"<valid_cmp>"``) of the target
                agent. It can be a list of agents. Ignored when a pre-built Interaction is provided.
            action_kwargs: Action arguments dict.  Ignored when a pre-built Interaction
                is provided.
            streams: List of ``(stream_hash, num_samples)`` tuples (or just stream_hash if num_samples = 1).
                Ignored when a pre-built Interaction is provided. A lot of freedom here: stream_hash can be a net hash
                or a user hash. It is also fine to specify just the stream name or the stream
                group, then the user hash or the net hash will be automatically estimated.
            data_samples: List of actual data samples. Ignored when a pre-built Interaction is provided. It can also be
                a dictionary mapping one or more stream user hashes to data samples that will be artificially loaded on
                such streams, so that the 'streams' argument above is actually automatically populated.
                It can also be a string representing the payload that encodes a list of samples, if it was received
                from the net.
            num_steps: Number of steps the interaction spans (used when building from raw args).
                Ignored when a pre-built Interaction is provided.
            timeout: Maximum time for the interaction. Ignored when a pre-built Interaction is provided.
            from_state: Optional source state. Ignored when a pre-built Interaction provided.
            to_state: Optional destination state. Ignored when a pre-built Interaction provided.
            callback: Callback action.
            forced_uuid: A very custom option to force a specific UUID, that is by default a mixture of the id (below)
                and the target fields. To be used only in very special cases. Defaults to "do_not_force".
            id: Optional ID of the interaction. Ignored when a pre-built Interaction is provided.
            copy_sys: True if the interaction must copy the last added stream data (with system UUID)
                to prepare initial data form the current interaction.
            volatile: If True, it is marked so that the recipient is asked to not
                send back any status about its completion.
            num_samples_to_stream: The maximum number of samples to stream. By default, no limits (the nun_steps is on
                the consumer side, the origin keeps streaming until timeout or completion). Default: -1 (no limits)

        Returns:
            The Interaction on success, ``None`` on failure.
        """

        # Build Interaction from raw args if needed
        self.last_sent_interaction = None
        if interaction is None:
            interaction = Interaction(action_name=action_name, action_kwargs=action_kwargs,
                                      streams=streams, data_samples=data_samples,
                                      num_steps=num_steps,
                                      requester=self.get_peer_id(), target=target,
                                      from_state=from_state, to_state=to_state,
                                      timeout=timeout, callback=callback, forced_uuid=forced_uuid, id=id,
                                      volatile=volatile, num_samples_to_stream=num_samples_to_stream)

        # Resolve target agent(s)
        if len(interaction.target) == 0:
            return None

        # Ensure requester is set
        if interaction.requester is None:
            interaction.requester = self.get_peer_id()

        # Registering
        if not self.im.register_sent(interaction, public=not self.behaving_in_world()):
            return None

        # Build the content for the interaction message
        content = interaction.to_dict()
        at_least_one_completed = False
        correctly_contacted = []
        for _peer_id in interaction.target:
            inspector_events.add_message("msg_out", _peer_id, Msg.INTERACTION, content)
            ret = await self.node_conn.send(_peer_id, channel_trail=None,
                                            content=content, content_type=Msg.INTERACTION)
            if ret:
                correctly_contacted.append(_peer_id)
                at_least_one_completed = at_least_one_completed or ret
                log.debug(f"[send] Sent interaction {interaction.uuid} "
                          f"(action={interaction.action_name}) to {_peer_id}, result={ret}")

        if at_least_one_completed:

            # Updating targets with the list of actually contacted agents
            interaction.update_target(correctly_contacted)

            # If we asked to copy the last-added stream data by a system interaction,
            # then we copy it using the current interaction UUID
            if copy_sys:
                for stream in interaction.owned_streams.values():
                    last_stream_data = stream.get(uuid=Custom.SYSTEM_INTERACTION_UUID)
                    if last_stream_data is not None:
                        tag = stream.get_tag(Custom.SYSTEM_INTERACTION_UUID)
                        copied = stream.set(last_stream_data, uuid=interaction.uuid)
                        if copied is not None:
                            self.on_sample_copied(Custom.SYSTEM_INTERACTION_UUID, tag, interaction.uuid,
                                                  copied.data_tag)

            self.last_sent_interaction = interaction
            return interaction
        else:
            self.im.unregister(interaction)
            return None

    def __set_empty_world_behavior(self) -> None:
        """The behavior in the private/world net before joining a world: a machine with nothing to do."""
        self.behav = HybridStateMachine(self, policy=self.policy_default)
        self.behav.add_state("empty")

    def __keep_attributes(self, names: frozenset) -> None:
        """Deletes the attributes of this agent that are not in the given names.

        Args:
            names: The names of the attributes to keep.
        """
        for name in set(vars(self)) - names:
            del vars(self)[name]

    def __set_side(self, public: bool) -> None:
        """Changes the class of this agent, if it is in a world (see side).

        Args:
            public: True for its own class, False for the one of the world.
        """
        self.__on_public_side = public
        if self.__world_class is not None:
            self.__class__ = self.__own_class if public else self.__world_class

    async def __remove_all_world_related_agents(self) -> None:
        """Remove all world-related agents (masters and regular agents) from the agent's known lists (async)."""

        to_remove = list(self.world_masters.keys())
        for peer_id in to_remove:
            await self.remove_agent(peer_id)

        to_remove = list(self.world_agents.keys())
        for peer_id in to_remove:
            await self.remove_agent(peer_id)

    async def __remove_all_world_private_streams(self) -> None:
        """Remove all known streams that are flagged as not-public and are not owned by this agent (async)."""

        # Find what to remove
        to_remove = []
        for net_hash, stream_dict in self.known_streams.items():
            for name, stream_obj in stream_dict.items():
                if not stream_obj.get_props().is_public() and net_hash not in self.owned_streams:
                    to_remove.append((DataProps.peer_id_from_net_hash(net_hash), name))

        # Remove it
        for (peer_id, name) in to_remove:
            await self.remove_streams(peer_id, name)
