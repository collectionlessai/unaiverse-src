"""The long messages of a handshake (profiles, the code of a world) are compressed for a peer that reads them so."""
import zlib
import pytest
import asyncio
from unaiverse.custom import Custom
from unaiverse.networking.node.connpool import NodeConn
from unaiverse.networking.session.session import Session, SessionRole
from unaiverse.networking.session.sess_msg import SessMsg, SESSION_PROFILE_PROTOCOL, CAP_COMPRESSED_SESSION

OFFER = SessMsg(SessMsg.KIND_PROFILE_OFFER, {"profile": b'{"node_name": "Bob"}' * 300, "session_id": b"\x01" * 16})


def test_a_long_message_is_compressed_and_read_back():
    wire = OFFER.to_bytes(compress=True)
    assert len(wire) < len(OFFER.to_bytes()) / 3
    back = SessMsg.from_bytes(wire, SESSION_PROFILE_PROTOCOL)
    assert back.kind == OFFER.kind
    assert back["profile"] == OFFER["profile"] and back["session_id"] == OFFER["session_id"]


def test_a_short_message_stays_as_it_is():
    ping = SessMsg(SessMsg.KIND_PING, {"session_id": b"\x01" * 16, "nonce": b"\x02" * 16})
    assert ping.to_bytes(compress=True) == ping.to_bytes()


def test_a_compressed_message_that_is_cut_or_too_large_is_refused(monkeypatch):
    wire = OFFER.to_bytes(compress=True)
    with pytest.raises(ValueError):
        SessMsg.from_bytes(wire[:-10], SESSION_PROFILE_PROTOCOL)
    monkeypatch.setattr(Custom, "LEGACY_MAX_MESSAGE_SIZE", 1000)
    with pytest.raises(ValueError):
        SessMsg.from_bytes(wire, SESSION_PROFILE_PROTOCOL)


@pytest.mark.parametrize("ours, theirs, compressed", [(True, True, True), (True, False, False), (False, True, False)])
def test_only_two_ends_that_can_do_it_compress(ours, theirs, compressed):
    """An older peer gets the usual bytes, and an older transport is not asked to compress."""
    sent = []

    class Transport:
        supports_compressed_session = ours

        async def send_session(self, peer_id, protocol_id, sess_msg, **options):
            sent.append(options)
            return True

    session = Session(peer_id="bob", role=SessionRole.INITIATOR, p2p=Transport(), p2p_name=NodeConn.P2P_PUBLIC,
                      local_peer_id="anna", local_node_id="node", local_profile_factory=lambda peer_id: {})
    session.peer_capabilities = CAP_COMPRESSED_SESSION if theirs else 0
    asyncio.run(session._send_payload(SESSION_PROFILE_PROTOCOL, OFFER))
    assert sent == ([{"compress": True}] if compressed else [{}])


def test_the_wire_is_the_one_of_the_browser():
    """A tag, then the zlib of the usual bytes: SessMsg.js reads and writes the same."""
    wire = OFFER.to_bytes(compress=True)
    assert wire[0] == 0x7F and zlib.decompress(wire[1:]) == OFFER.to_bytes()
