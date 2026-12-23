"""Real-libp2p: the /webrtc transport of a node (opt-in: ``-m p2p``).

Two nodes that reach each other through a relay make a direct WebRTC connection, with the signalling on the relayed
one. A browser that wants to make the offer needs an address of its own form, ``<circuit>/webrtc``.

Run with:  ``pytest -m p2p -k webrtc_realnet -v``
"""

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
