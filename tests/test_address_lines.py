"""The addresses that a node prints when it starts: one line for each different text, the direct ones first."""
import pytest

from unaiverse.networking.node.node import Node

pytestmark = pytest.mark.unit

ME = "/p2p/12D3KooWGoN3kmx1sCCMkX31q4goWdv2HfCFMDCpxZAa1Harvkrb"
CIRCUIT = "/p2p/12D3KooWEXse6zf6g6rsFckJqXA6SWWrENNB3oN8tG5qPEPWV5do/p2p-circuit" + ME

# The circuits of a private node, recorded in a run of 2026-12-12: the relay is known with two certificate hashes.
CIRCUITS = [
    "/dns4/misc.unaiverse.io/tcp/30060/tls/ws" + CIRCUIT,
    "/ip4/159.195.197.171/tcp/30060" + CIRCUIT,
    "/ip4/159.195.197.171/udp/30061/quic-v1" + CIRCUIT,
    "/ip4/159.195.197.171/udp/30062/quic-v1/webtransport/certhash/uEiBnNxE1gxYn1gm0QazN_XFKZyJgXER26XTh5zj8tNeJqw"
    "/certhash/uEiDvDT_0OZ0Zxo5gmvbNqXy7Gmg18M4e51cVWSEDKNRJWQ" + CIRCUIT,
    "/ip4/159.195.197.171/udp/30062/quic-v1/webtransport/certhash/uEiBuVF4QTu9uol6wi74VK38HSxD_5rPzrEcsbmbx37FgtA"
    "/certhash/uEiC-GeECSEsihYKqMddWlJ5JHauy1KyJuHBB-011xqYG0Q" + CIRCUIT,
    "/ip4/159.195.197.171/udp/30063/webrtc-direct/certhash/uEiAw84TI2XbmyZuDpSoEm0aagNwYtfh49VOyzS4tafv6ww" + CIRCUIT,
    "/ip4/159.195.197.171/udp/30063/webrtc-direct/certhash/uEiD1gsqDNT0MGDAzjprI3It_WQddXuXJKK9OYjya1VyMHw" + CIRCUIT,
]
CIRCUIT_LINES = [
    "@159.195.197.171/tcp/30060",
    "@159.195.197.171/udp/30061/quic-v1",
    "@159.195.197.171/udp/30062/quic-v1/webtransport",
    "@159.195.197.171/udp/30063/webrtc-direct",
    "@misc.unaiverse.io/tcp/30060/tls/ws",
]


def lines(addresses):
    return Node._format_addresses(addresses, base_indent=2).split(",\n  ")


def test_circuits_that_differ_only_in_the_certificate_hash_are_one_line():
    assert lines(CIRCUITS) == CIRCUIT_LINES


def test_the_webrtc_form_of_a_circuit_is_left_out():
    webrtc_forms = [a.replace("/p2p-circuit", "/p2p-circuit/webrtc") for a in CIRCUITS]

    assert lines(CIRCUITS + webrtc_forms) == CIRCUIT_LINES


def test_direct_addresses_come_first_and_the_loopback_is_left_out():
    addresses = CIRCUITS[:1] + ["/ip4/127.0.0.1/tcp/35000" + ME, "/ip4/192.168.1.14/tcp/35000" + ME]

    assert lines(addresses) == ["192.168.1.14/tcp/35000", "@misc.unaiverse.io/tcp/30060/tls/ws"]


def test_a_node_with_the_loopback_alone_has_no_line():
    assert Node._format_addresses(["/ip4/127.0.0.1/tcp/35000" + ME]) == ""
