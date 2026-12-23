"""Real-libp2p: the /webrtc transport of a node (opt-in: ``-m p2p``).

Two nodes that reach each other through a relay make a direct WebRTC connection, with the signalling on the relayed
one. A browser that wants to make the offer needs an address of its own form, ``<circuit>/webrtc``.

Run with:  ``pytest -m p2p -k webrtc_realnet -v``
"""

import time

import pytest

from realnet_helpers import pick_dialable_addr

pytestmark = pytest.mark.p2p


def test_the_node_announces_its_circuits_for_webrtc(_libp2p_setup, tmp_path):
    """The circuits are those of a slot that the member reserved, as after a join. The bare /webrtc on which the
    transport listens is no address for a peer: neither node may show it."""
    P2P = _libp2p_setup
    created = []

    def instance(name, relay_service):
        # Forced public: a private node would look for the infrastructure relays, which a test must not touch
        created.append(P2P(identity_dir=str(tmp_path / name), ips=["0.0.0.0"], enable_relay_service=relay_service,
                           use_broad_limits=relay_service, knows_is_public=True, probe_peers=[]))
        return created[-1]

    try:
        world, member = instance("world", True), instance("member", False)
        for node in (world, member):
            assert not [a for a in node.addresses if "/webrtc/" in a], node.addresses

        member.connect_to([pick_dialable_addr(world)])
        member.reserve_on_relay(world.peer_id)
        circuits = {a for a in member.addresses if "/p2p-circuit/p2p/" in a}
        assert circuits, member.addresses
        assert ({a for a in member.addresses if "/webrtc/" in a}
                == {a.replace("/p2p-circuit/", "/p2p-circuit/webrtc/") for a in circuits})
    finally:
        for p2p in created:
            p2p.close()


def test_a_relayed_peer_gets_a_direct_connection_from_the_first_offer(_libp2p_setup, tmp_path):
    """The one that dialled the circuit offers 3 s after the identification, with 5 s to connect. The addresses of the
    peer that do not answer, as those of a node behind a NAT, must not use up that time: the other side would then offer
    at 10 s, with the peers still on the relay."""
    P2P = _libp2p_setup
    created = []

    def instance(name, ip, relay_service=False):
        # The STUN server is one that does not answer: a test must not touch the public ones
        created.append(P2P(identity_dir=str(tmp_path / name), ips=[ip], enable_relay_service=relay_service,
                           use_broad_limits=relay_service, knows_is_public=True, probe_peers=[],
                           ice_stun_servers=["stun:127.0.0.1:9"]))
        return created[-1]

    try:
        # The relay is not dialled on the loopback, so the two nodes do not tell each other their loopback addresses
        relay, caller, peer = instance("relay", "0.0.0.0", True), instance("caller", "127.0.0.1"), instance("peer", "127.0.0.1")
        relay_addr = pick_dialable_addr(relay)
        peer.connect_to([relay_addr])
        peer.reserve_on_relay(relay.peer_id)
        caller.connect_to([relay_addr])
        caller.connect_to([f"{relay_addr}/p2p-circuit/p2p/{peer.peer_id}"])
        start = time.monotonic()
        assert not caller.get_node_addresses(peer.peer_id)
        caller.connect_to([f"/ip4/192.0.2.1/tcp/{1000 + i}/p2p/{peer.peer_id}" for i in range(10)])

        # Go lists a peer from the first message on
        caller.send_message_to_peer(f"{caller.peer_id}::dm:{peer.peer_id}-misc", b"hello")

        def relayed():
            return [p["relayed"] for p in caller.get_connected_peers_info() if p["id"] == peer.peer_id]

        while relayed() != [True]:
            assert time.monotonic() - start < 3, relayed()
            time.sleep(0.05)
        while relayed() != [False]:
            assert time.monotonic() - start < 9, relayed()
            time.sleep(0.05)
    finally:
        for p2p in created:
            p2p.close()
