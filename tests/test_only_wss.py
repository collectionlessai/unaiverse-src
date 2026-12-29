"""NODE_ONLY_WSS=1: the node reaches the others only on secure WebSocket, for the networks that cut the plain
connections. The Go library gives it the WebSocket transport only, and a gater on its dials (only_wss.go)."""

import asyncio

import pytest

from unaiverse.custom import Custom
from unaiverse.utils.logger import log
from unaiverse.networking.p2p.p2p import P2P, P2PError

PLAIN = "/ip4/10.0.0.1/tcp/34000/p2p/peer"


@pytest.mark.unit
def test_a_failed_connect_tells_the_person_about_the_flag(monkeypatch):
    """The logger of the P2P module is silent by default: with the flag, the reason reaches the person."""
    def connect_to(self, addresses):
        raise P2PError("Failed to connect to peer 'peer': no good addresses")
    monkeypatch.setattr(P2P, "connect_to", connect_to)
    shown = []
    monkeypatch.setattr(log, "error", lambda msg, *args, **kwargs: shown.append(msg))
    p2p = P2P.__new__(P2P)

    monkeypatch.setattr(Custom, "ENV_ONLY_WSS", False)
    assert asyncio.run(p2p.connect([PLAIN])) == (None, False)
    assert shown == []

    monkeypatch.setattr(Custom, "ENV_ONLY_WSS", True)
    assert asyncio.run(p2p.connect([PLAIN])) == (None, False)
    assert len(shown) == 1 and "NODE_ONLY_WSS=1" in shown[0] and "no good addresses" in shown[0], shown


@pytest.mark.p2p
def test_the_flag_installs_the_gater(real_nodes, monkeypatch):
    """Bob has no certificate, so no secure WebSocket address: Alice, with the flag, dials none of his addresses (his
    plain /ws is the one her gater refuses), Carol, without it, does. The spellings are tested in only_wss_test.go."""
    monkeypatch.setattr(Custom, "ENV_ONLY_WSS", False)
    bob, _, _ = real_nodes.node("bob")
    carol, _, _ = real_nodes.node("carol")
    monkeypatch.setattr(Custom, "ENV_ONLY_WSS", True)
    alice, _, _ = real_nodes.node("alice")
    addresses = [a for a in bob.addresses if "127.0.0.1" not in a]
    if not addresses:
        pytest.skip("no non-loopback address available (no usable NIC)")

    assert asyncio.run(alice.connect(addresses)) == (None, False)
    monkeypatch.setattr(Custom, "ENV_ONLY_WSS", False)
    assert asyncio.run(carol.connect(addresses))[0] == bob.peer_id


@pytest.mark.p2p
def test_the_node_has_no_other_transport(real_nodes, monkeypatch):
    """The library must not know the other transports: it would go back to them when it dials a peer again."""
    monkeypatch.setattr(Custom, "ENV_ONLY_WSS", True)
    p2p, _, _ = real_nodes.node("alice")
    assert p2p.addresses
    assert all("/ws" in a for a in p2p.addresses), p2p.addresses


@pytest.mark.p2p
def test_the_node_has_no_webrtc_transport(real_nodes, monkeypatch):
    """The connections of /webrtc run on UDP: with the flag the node makes none and answers no offer. A peer knows it
    from the protocols that the node announces, among which there is no signalling."""
    monkeypatch.setattr(Custom, "ENV_ONLY_WSS", False)
    bob, _, _ = real_nodes.node("bob", webrtc_enabled=True)
    carol, _, _ = real_nodes.node("carol")
    monkeypatch.setattr(Custom, "ENV_ONLY_WSS", True)
    alice, _, _ = real_nodes.node("alice", webrtc_enabled=True)

    def signalling_of(node):
        carol.connect_to([a for a in node.addresses if "/ws/" in a])
        return carol.send_on_protocol(node.peer_id, "/webrtc-signaling/0.0.1", b"not an offer")

    assert signalling_of(bob)
    assert not signalling_of(alice)
