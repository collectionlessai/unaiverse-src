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
import zlib
from typing import Any
from collections import namedtuple
from unaiverse.custom import Custom
from dataclasses import dataclass, field


# Session protocol IDs (libp2p stream protocols that carry a SessMsg)
# Single source of truth, imported by session.py, session_manager.py, connpool.py
# and p2p.py (the inbound/outbound codec). Keep in sync with unailib/types.go.
SESSION_HELLO_PROTOCOL = "/unaiverse/session/hello/1.0.0"
SESSION_PROFILE_PROTOCOL = "/unaiverse/session/profile/1.0.0"
SESSION_WORLD_PROTOCOL = "/unaiverse/session/world/1.0.0"
SESSION_CONTROL_PROTOCOL = "/unaiverse/session/control/1.0.0"

# Capability bits of HELLO / HELLO_ACK (session.proto): what the transport of this end can do. A peer that sends 0
# (any node or browser older than them) gets the legacy behavior: messages up to the legacy size, one frame each
CAP_CHUNKED_FRAMES = 1 << 0  # Chat messages larger than the chunk size, as chunked frames on the same stream
CAP_FILE_STREAM = 1 << 1  # FILE data streamed from disk in chunks
CAP_STOP_SENDING = 1 << 2  # Takes STOP_SENDING: stops sending a large message that its receiver no longer wants
CAP_COMPRESSED_SESSION = 1 << 3  # Reads the Session messages that are compressed

# A compressed Session message is this tag (no kind has it) and the zlib of the usual bytes. The short ones stay as they
# are: they would not get shorter
_COMPRESSED_TAG = 0x7F
_COMPRESS_FROM_BYTES = 512

SESSION_PROTOCOL_IDS = frozenset({
    SESSION_HELLO_PROTOCOL,
    SESSION_PROFILE_PROTOCOL,
    SESSION_WORLD_PROTOCOL,
    SESSION_CONTROL_PROTOCOL,
})

# A SessionInbound is a per-stage Session message lifted off the inbound queue and
# decoded by SessMsg.from_bytes, carrying the transport-verified sender peer_id and the
# protocol_id that SessionManager.deliver needs (the SessMsg payload itself has neither).
# It is the inbound mirror of send_session(peer_id, protocol_id, sess_msg); the Session
# FSM only ever sees the decoded SessMsg, never protobuf.
SessionInbound = namedtuple("SessionInbound", ["peer_id", "protocol_id", "sess_msg"])

# ReasonCode (verbatim from session.proto enum ReasonCode)
OK = 0
VERSION_UNSUPPORTED = 1
OVERLOADED = 2
NOT_AUTHORIZED = 3
NOT_IN_ALLOW_LIST = 4
CV_HASH_MISMATCH = 5
ROLE_INCOMPATIBLE = 6
WORLD_BUSY = 7
HOSTED_REJECTED = 8
GRACEFUL_SHUTDOWN = 9
WORLD_DISENGAGEMENT = 10
WORLD_HANDOFF_COMPLETE = 11
ROLE_REVOKED = 12
TOKEN_REVOKED = 13
KICKED_BY_HOST = 14
LOCAL_ERROR = 15
GRANT_EXPIRED = 16
SIMULTANEOUS_OPEN_LOSS = 17
SESSION_UNKNOWN = 18  # Liveness: peer holds no Session for this session_id
TOKEN_EXPIRED = 19  # Peer's root token lapsed past the grace window
PERIMETER_CUT = 20  # World perimeter: peer is not (no longer) a member

REASON_NAME: dict[int, str] = {
    OK: "OK",
    VERSION_UNSUPPORTED: "VERSION_UNSUPPORTED",
    OVERLOADED: "OVERLOADED",
    NOT_AUTHORIZED: "NOT_AUTHORIZED",
    NOT_IN_ALLOW_LIST: "NOT_IN_ALLOW_LIST",
    CV_HASH_MISMATCH: "CV_HASH_MISMATCH",
    ROLE_INCOMPATIBLE: "ROLE_INCOMPATIBLE",
    WORLD_BUSY: "WORLD_BUSY",
    HOSTED_REJECTED: "HOSTED_REJECTED",
    GRACEFUL_SHUTDOWN: "GRACEFUL_SHUTDOWN",
    WORLD_DISENGAGEMENT: "WORLD_DISENGAGEMENT",
    WORLD_HANDOFF_COMPLETE: "WORLD_HANDOFF_COMPLETE",
    ROLE_REVOKED: "ROLE_REVOKED",
    TOKEN_REVOKED: "TOKEN_REVOKED",
    KICKED_BY_HOST: "KICKED_BY_HOST",
    LOCAL_ERROR: "LOCAL_ERROR",
    GRANT_EXPIRED: "GRANT_EXPIRED",
    SIMULTANEOUS_OPEN_LOSS: "SIMULTANEOUS_OPEN_LOSS",
    SESSION_UNKNOWN: "SESSION_UNKNOWN",
    TOKEN_EXPIRED: "TOKEN_EXPIRED",
    PERIMETER_CUT: "PERIMETER_CUT",
}


def reason_name(code: int) -> str:
    """Gets the name of a reason code (replacement of ``spb.ReasonCode.Name``).

    Args:
        code: The reason code.

    Returns:
        The name of the reason code, or the code itself as a string when it is unknown.
    """
    return REASON_NAME.get(int(code), str(code))


# SessMsg: the value object of a Session message, with its own wire codec
@dataclass
class SessMsg:
    """A single Session handshake message as a portable value object.

    ``kind`` is one of the ``KIND_*`` constants below; ``fields`` holds the
    message fields keyed by the exact ``session.proto`` field names. ``bytes``
    fields stay ``bytes`` and ints stay ints — the conn-layer codec handles the
    wire encoding (protobuf in CPython, protobuf-js in the browser).
    """
    kind: str
    fields: dict[str, Any] = field(default_factory=dict)

    # Message kinds — one per session.proto message type
    KIND_HELLO_REQ = "hello_request"
    KIND_HELLO_RESP = "hello_response"
    KIND_PROFILE_OFFER = "profile_offer"
    KIND_PROFILE_DECISION = "profile_decision"
    KIND_WORLD_GRANT = "world_grant"
    KIND_WORLD_GRANT_ACK = "world_grant_ack"
    KIND_GOAWAY = "goaway"
    KIND_GOAWAY_ACK = "goaway_ack"

    # Liveness / resume control messages (post-date session.proto; the transport-layer
    # codec encodes these as a small JSON control envelope rather than protobuf,
    # see P2P.send_session. They ride SESSION_CONTROL_PROTOCOL like GOAWAY).
    KIND_PING = "ping"  # {session_id: bytes, nonce: bytes}
    KIND_PONG = "pong"  # {session_id: bytes, nonce: bytes, ok: bool}
    KIND_RESUME = "resume"  # {session_id: bytes, nonce: bytes}
    KIND_RESUME_ACK = "resume_ack"  # {session_id, nonce, accepted: bool, reason_code: int}
    KIND_TOKEN_UPDATE = "token_update"  # {session_id: bytes, token: str} refreshed root token
    KIND_STOP_SENDING = "stop_sending"  # {session_id: bytes, seq: int} the receiver no longer wants message seq

    def get(self, key: str, default: Any = None) -> Any:
        """Gets a field of the message, with a default for a missing one.

        Args:
            key: The field name (as in session.proto).
            default: The value to return when the field is missing (default: None).

        Returns:
            The value of the field, or the default.
        """
        return self.fields.get(key, default)

    def __getitem__(self, key: str) -> Any:
        """Gets a field of the message.

        Args:
            key: The field name (as in session.proto).

        Returns:
            The value of the field.

        Raises:
            KeyError: If the field is missing.
        """
        return self.fields[key]

    # Wire (de)serialization
    # SessMsg is self-contained: it owns its own codec, like p2p/messages.py's Msg.
    # The protobuf runtime is imported lazily inside these two methods (never at
    # module top) so importing SessMsg stays protobuf-free — the FSM constructs and
    # reads SessMsg but never serializes, so these run only in the CPython conn layer
    # and protobuf never reaches the Pyodide import graph.
    def to_bytes(self, compress: bool = False) -> bytes:
        """Serializes the message to ``[1-byte kind tag] || payload`` wire bytes.

        The payload is protobuf for the handshake messages and a small JSON envelope for the
        liveness/resume control messages (which carry no protobuf at all).

        Args:
            compress: Whether to compress a long message: only for a peer that said CAP_COMPRESSED_SESSION
                (default: False).

        Returns:
            The wire bytes of the message.

        Raises:
            ValueError: If the kind of the message is unknown.
        """
        if compress:
            payload = self.to_bytes()
            if len(payload) < _COMPRESS_FROM_BYTES:
                return payload
            return bytes([_COMPRESSED_TAG]) + zlib.compress(payload)

        json_tag = _JSON_KIND_TO_TAG.get(self.kind)
        if json_tag is not None:
            spec = _JSON_KIND_FIELDS[self.kind]
            obj = {}
            for fn, is_bytes in spec.items():
                val = self.fields.get(fn)
                if val is None:
                    continue
                obj[fn] = bytes(val).hex() if is_bytes else val
            return bytes([json_tag]) + json.dumps(obj).encode("utf-8")

        spec = _KIND_SPEC.get(self.kind)
        if spec is None:
            raise ValueError(f"SessMsg.to_bytes: unknown SessMsg kind '{self.kind}'")
        from . import session_pb2 as _spb  # Lazy: CPython conn layer only, never under Pyodide
        tag, cls_name, field_names = spec
        msg = getattr(_spb, cls_name)()
        for fn in field_names:
            if fn not in self.fields or self.fields[fn] is None:
                continue
            val = self.fields[fn]
            if fn in _REPEATED_FIELDS:
                getattr(msg, fn).extend(list(val))
            else:
                setattr(msg, fn, val)
        return bytes([tag]) + msg.SerializeToString()

    @classmethod
    def from_bytes(cls, payload: bytes, protocol_id: str | None = None) -> 'SessMsg':
        """Decodes ``[1-byte kind tag] || payload`` wire bytes into a SessMsg (inverse of :meth:`to_bytes`).

        Args:
            payload: The wire bytes.
            protocol_id: The protocol the bytes arrived on, only used in error messages (default: None).

        Returns:
            The decoded message.

        Raises:
            ValueError: If the payload is empty, its kind tag is unknown, or it is compressed and cut or too large.
        """
        if not payload:
            raise ValueError("SessMsg.from_bytes: empty payload")
        if payload[0] == _COMPRESSED_TAG:

            # A few bytes could unpack to a huge message: never beyond what an uncompressed one can be
            unpacker = zlib.decompressobj()
            payload = unpacker.decompress(payload[1:], Custom.LEGACY_MAX_MESSAGE_SIZE)
            if not unpacker.eof:
                raise ValueError(f"SessMsg.from_bytes: compressed message cut or too large on {protocol_id}")
        json_kind = _JSON_TAG_TO_KIND.get(payload[0])
        if json_kind is not None:
            spec = _JSON_KIND_FIELDS[json_kind]
            obj = json.loads(payload[1:].decode("utf-8")) if len(payload) > 1 else {}
            fields = {}
            for fn, is_bytes in spec.items():
                if fn not in obj:
                    fields[fn] = b"" if is_bytes else _JSON_FIELD_DEFAULTS.get(fn, 0)
                    continue
                fields[fn] = bytes.fromhex(obj[fn]) if is_bytes else obj[fn]
            return cls(kind=json_kind, fields=fields)

        kind = _TAG_TO_KIND.get(payload[0])
        if kind is None:
            raise ValueError(f"SessMsg.from_bytes: unknown kind tag {payload[0]} on {protocol_id}")
        from . import session_pb2 as _spb  # Lazy: CPython conn layer only, never under Pyodide
        _tag, cls_name, field_names = _KIND_SPEC[kind]
        msg = getattr(_spb, cls_name)()
        msg.ParseFromString(payload[1:])
        fields = {}
        for fn in field_names:
            val = getattr(msg, fn)
            fields[fn] = list(val) if fn in _REPEATED_FIELDS else val
        return cls(kind=kind, fields=fields)


# SessMsg ↔ wire codec tables
#
# Wire bytes are ``[1-byte kind tag] || payload``. Handshake messages encode with
# protobuf (session_pb2); the liveness/resume control messages ride a small JSON
# envelope instead, to avoid a protoc regen for their handful of fields. The Go
# layer is a pure pipe (it never parses these bytes), so the wire format is owned
# entirely by these tables + SessMsg.to_bytes/from_bytes and their JS mirror. The
# explicit kind tag means no direction/field heuristic is needed to tell which
# message a stream carries.
#
# kind -> (tag_byte, pb_class_name, [field names in proto order])
_KIND_SPEC = {
    SessMsg.KIND_HELLO_REQ: (0x01, "HelloRequest",
                             ["session_id", "nonce_a", "protocol_versions", "capabilities", "client_id"]),
    SessMsg.KIND_HELLO_RESP: (0x02, "HelloResponse",
                              ["chosen_version", "capabilities", "nonce_b", "sig_b", "reason_code"]),
    SessMsg.KIND_PROFILE_OFFER: (0x03, "ProfileOffer",
                                 ["profile", "sig_a", "session_id", "token"]),
    SessMsg.KIND_PROFILE_DECISION: (0x04, "ProfileDecision",
                                    ["accepted", "profile_b", "reason_code", "hint_addrs", "retry_after_ms",
                                     "session_id", "token"]),
    SessMsg.KIND_WORLD_GRANT: (0x05, "WorldGrant",
                               ["grant_id", "expiry_unix_ms", "world_profile",
                                "role", "code_bundle", "initial_stats",
                                "rendezvous_tag"]),
    SessMsg.KIND_WORLD_GRANT_ACK: (0x06, "WorldGrantAck", ["received"]),
    SessMsg.KIND_GOAWAY: (0x09, "Goaway", ["reason", "drain_window_ms", "session_id"]),
    SessMsg.KIND_GOAWAY_ACK: (0x0A, "GoawayAck", ["received"]),
}
_TAG_TO_KIND = {tag: kind for kind, (tag, _cls, _f) in _KIND_SPEC.items()}
_REPEATED_FIELDS = frozenset({"protocol_versions", "hint_addrs"})

# JSON-envelope codec (protobuf-free): the liveness/resume control messages ride a
# small JSON envelope rather than protobuf. `bytes` fields are hex-encoded so they
# survive JSON; the codec restores them to `bytes` on decode so the FSM sees the same
# value types as for protobuf messages.
_JSON_KIND_TO_TAG = {
    SessMsg.KIND_PING: 0x0B,
    SessMsg.KIND_PONG: 0x0C,
    SessMsg.KIND_RESUME: 0x0D,
    SessMsg.KIND_RESUME_ACK: 0x0E,
    SessMsg.KIND_TOKEN_UPDATE: 0x0F,
    SessMsg.KIND_STOP_SENDING: 0x10,
}
_JSON_TAG_TO_KIND = {tag: kind for kind, tag in _JSON_KIND_TO_TAG.items()}

# Field name -> True if it is a `bytes` field (hex-encoded in the JSON envelope)
_JSON_KIND_FIELDS = {
    SessMsg.KIND_PING: {"session_id": True, "nonce": True},
    SessMsg.KIND_PONG: {"session_id": True, "nonce": True, "ok": False},
    SessMsg.KIND_RESUME: {"session_id": True, "nonce": True},
    SessMsg.KIND_RESUME_ACK: {"session_id": True, "nonce": True,
                              "accepted": False, "reason_code": False},
    SessMsg.KIND_TOKEN_UPDATE: {"session_id": True, "token": False},
    SessMsg.KIND_STOP_SENDING: {"session_id": True, "seq": False},
}

# Decode defaults for missing non-bytes JSON fields (bytes default to b"")
_JSON_FIELD_DEFAULTS = {"ok": False, "accepted": False, "token": "", "seq": 0}


# Application decision types (returned by the responder decision hook)
@dataclass
class WorldGrantSpec:
    """What a world host returns from its decision hook when it accepts a joiner on its PUBLIC Session.

    The Session uses this to build a ``WorldGrant`` message; ``*_bytes`` fields are already serialized
    payloads. ``code_bundle`` carries the application's agent code + stats code (the host packs them
    however it likes — e.g. a JSON blob — and the joiner unpacks it); the proto has no separate
    agent-stats field, so anything beyond the named fields rides in ``code_bundle``.
    """
    role: int
    world_profile_bytes: bytes
    rendezvous_tag: int
    code_bundle: bytes = b""
    initial_stats: bytes = b""
    grant_ttl_ms: int = 30000


@dataclass
class ProfileDecisionResult:
    """Return value of the responder decision hook (see SessionManager).

    * ``world_grant`` set ⇒ responder is a world host on its PUBLIC instance: mint
      and send a WorldGrant; the joiner redeems it on a separate world Session.
    On the world instance the world host just accepts and ESTABLISHes (the extra
    PRIVATE_JOIN round-trip was removed); the agent is registered on that ESTABLISHED.
    """
    accepted: bool
    reason_code: int = OK
    world_grant: WorldGrantSpec | None = None


@dataclass(frozen=True)
class VerifiedTokenClaims:
    """Root-attested claims from a verified node token (RT).

    The responder builds this after verifying an inbound token against the transport peer-id, then passes
    it to the decision hook, which trusts these over the self-asserted profile: ``node_id`` for the
    allow-list, ``cv_hash`` for the profile-CV integrity check, ``p2p_peers`` (the root-attested [public,
    world] peer-ids) for the public<->world binding, ``exp`` (JWT expiry, unix seconds) for the in-session
    refresh, and ``code_hash`` (the root-attested hash of a world's stored code definition, None when the
    token carries no such claim) for the joiner's code-integrity check.
    """
    node_id: str
    cv_hash: str
    p2p_peers: tuple = ()
    exp: int = 0
    code_hash: str | None = None
