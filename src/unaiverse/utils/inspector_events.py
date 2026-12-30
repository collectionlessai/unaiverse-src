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
import threading
from typing import Any
from collections import deque
from unaiverse.clock import clock
from contextvars import ContextVar
from unaiverse.utils.logger import log, Ch, ALWAYS_ON_CHANNELS


class InspectorEvents:
    """The timeline that the inspector of a node shows: log lines, messages, actions, transitions and the ends of
    interactions, each entry once and with an id.

    It keeps the last MAX_KEPT entries and drops the oldest. It records only while an inspector is open (start() and
    stop()), so a node without an inspector pays only one test per hook. Each status takes at most MAX_PER_STATUS
    entries. A status that is lost on the way shows in the inspector as a gap in the ids.

    An action that fails again and again in the same way (an idle agent tries "process" at every tick) gives one
    action_end entry with "count" and "t_last" instead of a pair of entries per attempt. A failure with another cause
    ("reason") starts a new entry, up to MAX_CAUSES: the last one then counts every other failure of the run and carries
    the latest cause. The failures without a cause have a run of their own. Each action of each machine has its own run,
    since an idle machine tries its actions in turn and an agent in a world ticks two machines. Any other entry (a log
    line, a message, a transition) ends every run so that it stays visible in its place. The error lines do not, because
    an action that raises writes them at every attempt: those of an attempt that is only counted are left out. A counted
    entry that a status already took travels again with the same id and the inspector updates its row.

    One object serves the whole process (inspector_events below), like the logger, because the hooks sit in classes
    that do not know the node: the machine, the interaction manager and the agent. For this reason the inspection
    supports one node per process: with more nodes the timeline mixes their entries.
    """
    MAX_KEPT = 1000
    MAX_PER_STATUS = 100

    # The longest cause of a failure, so that the text of an exception does not fill a status
    MAX_REASON_CHARS = 200

    # The entries of one run of failures: an error whose text changes at every attempt would fill the timeline
    MAX_CAUSES = 5

    # The short reason of interaction_end for the completion reasons that are a failure (the others keep their value)
    INTERACTION_REASONS = {"retry_timeout": "timeout", "rejected": "refused", "disconnected": "peer_gone"}

    # Whether an action is running in the current asyncio task. The network of the node runs in other tasks, where this
    # stays False: its errors are told apart from the ones of the action
    in_action = ContextVar("in_action", default=False)

    def __init__(self) -> None:
        """Creates an empty timeline that does not record."""

        # The logger calls on_log_record from any thread (a ModuleWrapper logs from its worker), while the hooks and
        # take() run on the event loop: without this lock a log line could land in the middle of take() or of the
        # bookkeeping of a run of failures. It is reentrant because add_action() and add_message() call add(). It is
        # never held while calling the logger, which holds its own lock when it calls on_log_record
        self.lock = threading.RLock()
        self.recording = False
        self.entries = deque(maxlen=InspectorEvents.MAX_KEPT)
        self.next_id = 0
        self.dropped = 0
        self.failure_reason = None
        self.forget_runs()

        # The channels that the owner asked for (the command "log" of the inspector), besides the always-on ones
        self.extra_channels = frozenset()

    def forget_runs(self) -> None:
        """Forgets the runs of failures, which the next entry that is not about an action would end anyway."""
        self.starts = {}  # Machine name -> the fields of its last action_start

        # An idle machine tries its actions in turn, so each action has a run of its own. The web app hides
        # the attempts without a cause: they have another run and cannot hide the real errors. The keys are
        # (machine name, action id, whether the failure has a cause)
        self.failures = {}  # The failed action_end of each action, which may get a count
        self.failure_starts = {}  # The fields of the action_start of that failure
        self.failure_causes = {}  # How many entries, one per cause, the run of each action has
        self.held_starts = {}  # Machine name -> an action_start held until its end says whether it failed again
        self.held_errors = []  # The error lines written meanwhile, held with it
        self.taken_failures = set()  # The actions whose failure entry a status already took

    def start(self) -> None:
        """Starts recording from an empty timeline (at each INSPECT_ON), with the log lines among the entries."""
        with self.lock:
            self.entries.clear()
            self.next_id = 0  # The first entry of a session is 0, so the inspector also sees a lost first status
            self.dropped = 0
            self.failure_reason = None
            self.forget_runs()
            self.recording = True
        log.add_record_sink(self.on_log_record)

    def stop(self) -> None:
        """Stops recording and forgets the entries (the inspector left)."""
        log.remove_record_sink(self.on_log_record)
        with self.lock:
            self.recording = False
            self.entries.clear()
            self.forget_runs()

    def add(self, kind: str, **fields: Any) -> None:
        """Adds an entry with its id, its time and its kind, if an inspector is open.

        Args:
            kind: The kind of the entry (log, msg_in, msg_out, action_start, action_end, transition, interaction_end).
            **fields: What the entry says, which depends on the kind.
        """
        with self.lock:
            if not self.recording:
                return

            # Something else happened: the runs of failures end here, and the held starts go before this entry
            self.add_held_starts()
            self.forget_runs()
            self.append(kind, fields)

    def append(self, kind: str, fields: dict) -> dict:
        """Puts a new entry at the end of the timeline.

        Args:
            kind: The kind of the entry.
            fields: What the entry says.

        Returns:
            The entry.
        """
        entry = {'id': self.next_id, 't': clock.get_time(), 'kind': kind}
        entry.update(fields)
        self.next_id += 1
        self.push(entry)
        return entry

    def push(self, entry: dict) -> None:
        """Puts an entry at the end of the deque, counting the oldest one that falls off.

        Args:
            entry: The entry.
        """

        # The deque drops the oldest entry by itself when full: count it, the inspector shows the loss
        if len(self.entries) == InspectorEvents.MAX_KEPT:
            self.dropped += 1
        self.entries.append(entry)

    def add_held_starts(self) -> None:
        """Adds the action_start entries that were held, since their action did not fail again (yet)."""
        for fields in self.held_starts.values():
            self.append("action_start", fields)
        self.held_starts = {}
        self.add_held_errors()

    def add_held_errors(self) -> None:
        """Adds the error lines that were held, each with the time when it was written."""
        for fields in self.held_errors:
            self.append("log", fields)
        self.held_errors = []

    def add_message(self, kind: str, peer: str, content_type: str, content: Any) -> None:
        """Adds an interaction or an interaction status that goes to a peer or comes from it.

        Args:
            kind: msg_in or msg_out.
            peer: The peer on the other side.
            content_type: The content type of the message.
            content: The content of the message (the dict of an interaction or of its status).
        """
        if not self.recording:
            return
        if not isinstance(content, dict):
            content = {}
        self.add(kind, peer=peer, content_type=content_type, uuid=content.get('uuid'),
                 action=content.get('action_name'), reason=content.get('completion_reason'))

    def add_action(self, kind: str, machine: Any, action: Any, **fields: Any) -> None:
        """Adds an entry about an action of a machine, named as in the status of the inspector.

        Args:
            kind: action_start, action_end or transition.
            machine: The HybridStateMachine of the action.
            action: The Action, whose id is the one of to_dict(with_ids=True).
            **fields: What the entry says besides the machine and the action.
        """
        if not self.recording:
            return

        # An agent has the lone-wolf machine and the world one: the inspector tells them apart by this name
        machine_name = "world"
        if machine is getattr(machine.agent, "behav_lone_wolf", None):
            machine_name = "lone_wolf"
        fields = {'machine': machine_name, 'action': action.id, 'name': action.name, **fields}
        with self.lock:
            if kind == "action_start":
                self.add_action_start(machine_name, fields)
            elif kind == "action_end":
                self.add_action_end(machine_name, fields)
            else:
                self.add(kind, **fields)

    def note_failure(self, reason: str) -> None:
        """Keeps why the running action is failing, which the next action_end that fails carries as its reason.

        Args:
            reason: "timeout", or the text of the exception that the action or its processor raised.
        """
        with self.lock:
            if self.recording:
                self.failure_reason = reason[:InspectorEvents.MAX_REASON_CHARS]

    def add_action_start(self, machine_name: str, fields: dict) -> None:
        """Adds the start of an action, or holds it when it starts again just as the attempt that failed last.

        Args:
            machine_name: The name of the machine.
            fields: The fields of the entry.
        """

        # A new attempt: a cause noted for the previous one does not belong to it
        self.failure_reason = None
        InspectorEvents.in_action.set(True)
        action = (machine_name, fields['action'])
        if any(key[:2] == action and self.failure_starts[key] == fields for key in self.failures):
            self.held_starts[machine_name] = fields
            return
        self.append("action_start", fields)
        self.starts[machine_name] = fields

    def add_action_end(self, machine_name: str, fields: dict) -> None:
        """Adds the end of an action, or counts it in the last failure when the held attempt failed again.

        Args:
            machine_name: The name of the machine.
            fields: The fields of the entry.
        """

        # A failure carries its cause when the action or its processor told it (an action that only returns False
        # gives none)
        if fields['outcome'] == "failed" and self.failure_reason is not None:
            fields['reason'] = self.failure_reason
        self.failure_reason = None
        InspectorEvents.in_action.set(False)
        key = (machine_name, fields['action'], 'reason' in fields)
        held = self.held_starts.pop(machine_name, None)
        same_run = held is not None and key in self.failures and self.failure_starts[key] == held

        # Another cause gets an entry of its own, so that a count holds only the failures with that cause. The last
        # entry that a run may have counts all the others
        if same_run and fields['outcome'] == "failed" and (
                fields.get('reason') == self.failures[key].get('reason') or
                self.failure_causes[key] == InspectorEvents.MAX_CAUSES):
            self.held_errors = []
            entry = self.failures[key]
            if 'reason' in fields:
                entry['reason'] = fields['reason']
            entry['count'] = entry.get('count', 1) + 1
            entry['t_last'] = clock.get_time()

            # The inspector already has this entry: it gets it again with the same id and the new count
            if key in self.taken_failures:
                self.taken_failures.discard(key)
                self.push(entry)
            return

        # Not a repetition: the held start goes in after all, then this end, which may begin a new run. An action that
        # succeeded ends the runs of its whole machine
        if held is not None:
            self.append("action_start", held)
            self.add_held_errors()
            self.starts[machine_name] = held
        entry = self.append("action_end", fields)
        if fields['outcome'] == "failed":
            self.taken_failures.discard(key)
            if not same_run:
                self.failure_causes[key] = 0  # A new run
            self.failures[key] = entry
            self.failure_causes[key] += 1
            self.failure_starts[key] = self.starts.get(machine_name)
        else:
            for other in [k for k in self.failures if k[0] == machine_name]:
                del self.failures[other]
                self.taken_failures.discard(other)

    def add_interaction_end(self, interaction: Any, reason: Any) -> None:
        """Adds the end of an interaction that a peer asked or that this agent asked to a peer.

        Args:
            interaction: The Interaction that completed.
            reason: Its CompletionReason.
        """

        # The system interaction ends with every action the agent does by itself, and action_end already says it
        if not self.recording or interaction.is_system():
            return

        # Nobody waits for the end of a message without an action or of a volatile one: the manager closes it at once
        # as a timeout, although it arrived
        if reason.value == "retry_timeout" and (interaction.action_name is None or interaction.volatile):
            return
        self.add("interaction_end", uuid=interaction.uuid, action=interaction.action_name,
                 requester=interaction.requester,
                 reason=InspectorEvents.INTERACTION_REASONS.get(reason.value, reason.value),
                 state=interaction.destination_state)

    def on_log_record(self, channel: str, record: dict) -> None:
        """Adds a log line of the channels that the console of the inspector shows (the sink of the logger).

        Args:
            channel: The name of the channel.
            record: The record of the logger.
        """
        if Ch(channel) is Ch.ERROR:

            # An action that raises writes its error at every attempt: it must not end the run of its failures
            with self.lock:
                if self.recording:
                    fields = {'t': clock.get_time(), 'ch': channel, 'msg': str(record['msg'])}
                    if self.held_starts and InspectorEvents.in_action.get():
                        self.held_errors.append(fields)
                    else:
                        self.append("log", fields)
        elif Ch(channel) in ALWAYS_ON_CHANNELS:
            self.add("log", ch=channel, msg=str(record['msg']))
        elif Ch(channel) in self.extra_channels:

            # Unlike the lines above, these do not end the runs of failures: a channel that logs at each tick would
            # otherwise turn the collapsed failures of an idle agent into one entry per attempt
            with self.lock:
                if self.recording:
                    self.append("log", {'ch': channel, 'msg': str(record['msg'])})

    def take(self) -> list[dict]:
        """Takes the oldest entries that the next status carries, at most MAX_PER_STATUS.

        Returns:
            The entries, from the oldest.
        """

        with self.lock:

            # An action that runs over several ticks is not a repetition: the inspector sees its start now
            self.add_held_starts()
            taken = []
            while len(self.entries) > 0 and len(taken) < InspectorEvents.MAX_PER_STATUS:
                entry = self.entries.popleft()
                for key, failure in self.failures.items():
                    if failure is entry:
                        self.taken_failures.add(key)
                taken.append(entry)
            return taken


# The one timeline of the process, which the hooks import
inspector_events = InspectorEvents()
