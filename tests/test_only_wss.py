"""NODE_ONLY_WSS=1: the node reaches the others only on secure WebSocket, for the networks that cut the plain
connections."""

import asyncio

import pytest

from unaiverse.custom import Custom
from unaiverse.networking.p2p.p2p import P2P

PLAIN = "/ip4/10.0.0.1/tcp/34000/p2p/peer"
WSS = "/dns4/world.example/tcp/34000/tls/ws/p2p/peer"


@pytest.fixture
def dialed(monkeypatch):
    """The addresses that connect() hands to the library, for each dial."""
    dials = []

    def connect_to(self, addresses):
        dials.append(addresses)
        return {"ID": "peer", "Addrs": [addresses[0]]}
    monkeypatch.setattr(P2P, "connect_to", connect_to)
    return dials


@pytest.mark.unit
def test_only_the_secure_websocket_addresses_are_dialed(dialed, monkeypatch):
    p2p = P2P.__new__(P2P)
    monkeypatch.setattr(Custom, "ENV_ONLY_WSS", False)
    asyncio.run(p2p.connect([PLAIN, WSS]))
    monkeypatch.setattr(Custom, "ENV_ONLY_WSS", True)
    asyncio.run(p2p.connect([PLAIN, WSS]))
    assert dialed == [[PLAIN, WSS], [WSS]]

    # A peer without such an address is not dialed at all
    assert asyncio.run(p2p.connect([PLAIN])) == (None, False)
    assert len(dialed) == 2


@pytest.mark.p2p
def test_the_node_has_no_other_transport(real_nodes, monkeypatch):
    """The library must not know the other transports: it would go back to them when it dials a peer again."""
    monkeypatch.setattr(Custom, "ENV_ONLY_WSS", True)
    p2p, _, _ = real_nodes.node("alice")
    assert p2p.addresses
    assert all("/ws" in a for a in p2p.addresses), p2p.addresses
