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
from typing import Any
from collections import deque
from unaiverse.clock import clock
from unaiverse.utils.logger import log, Ch, ALWAYS_ON_CHANNELS


class InspectorEvents:
    """The timeline that the inspector of a node shows: log lines, messages, actions, transitions and the ends of
    interactions, each entry once and with an id.

    It keeps the last MAX_KEPT entries and drops the oldest. It records only while an inspector is open (start() and
    stop()), so a node without an inspector pays only one test per hook. Each status takes at most MAX_PER_STATUS
    entries. A status that is lost on the way shows in the inspector as a gap in the ids.

    One object serves the whole process (inspector_events below), like the logger, because the hooks sit in classes
    that do not know the node: the machine, the interaction manager and the agent.
    """
    MAX_KEPT = 1000
    MAX_PER_STATUS = 100

    def __init__(self) -> None:
        """Creates an empty timeline that does not record."""
        self.recording = False
        self.entries = deque(maxlen=InspectorEvents.MAX_KEPT)
        self.next_id = 0
        self.dropped = 0

    def start(self) -> None:
        """Starts recording from an empty timeline (at each INSPECT_ON), with the log lines among the entries."""
        self.entries.clear()
        self.next_id = 0  # The first entry of a session is 0, so the inspector also sees a first status that was lost
        self.dropped = 0
        self.recording = True
        log.add_record_sink(self.on_log_record)

    def stop(self) -> None:
        """Stops recording and forgets the entries (the inspector left)."""
        log.remove_record_sink(self.on_log_record)
        self.recording = False
        self.entries.clear()

    def add(self, kind: str, **fields: Any) -> None:
        """Adds an entry with its id, its time and its kind, if an inspector is open.

        Args:
            kind: The kind of the entry (log, msg_in, msg_out, action_start, action_end, transition, interaction_end).
            **fields: What the entry says, which depends on the kind.
        """
        if not self.recording:
            return

        # The deque drops the oldest entry by itself when full: count it, the inspector shows the loss
        if len(self.entries) == InspectorEvents.MAX_KEPT:
            self.dropped += 1
        entry = {'id': self.next_id, 't': clock.get_time(), 'kind': kind}
        entry.update(fields)
        self.entries.append(entry)
        self.next_id += 1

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
        self.add(kind, machine=machine_name, action=action.id, name=action.name, **fields)

    def add_interaction_end(self, interaction: Any, reason: Any) -> None:
        """Adds the end of an interaction that a peer asked or that this agent asked to a peer.

        Args:
            interaction: The Interaction that completed.
            reason: Its CompletionReason.
        """

        # The system interaction ends with every action the agent does by itself, and action_end already says it
        if not self.recording or interaction.is_system():
            return
        self.add("interaction_end", uuid=interaction.uuid, action=interaction.action_name,
                 requester=interaction.requester, reason=reason.value, state=interaction.destination_state)

    def on_log_record(self, channel: str, record: dict) -> None:
        """Adds a log line of the channels that the console of the inspector shows (the sink of the logger).

        Args:
            channel: The name of the channel.
            record: The record of the logger.
        """
        if Ch(channel) in ALWAYS_ON_CHANNELS:
            self.add("log", ch=channel, msg=str(record['msg']))

    def take(self) -> list[dict]:
        """Takes the oldest entries that the next status carries, at most MAX_PER_STATUS.

        Returns:
            The entries, from the oldest.
        """
        taken = []
        while len(self.entries) > 0 and len(taken) < InspectorEvents.MAX_PER_STATUS:
            taken.append(self.entries.popleft())
        return taken


# The one timeline of the process, which the hooks import
inspector_events = InspectorEvents()
