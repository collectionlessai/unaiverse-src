"""The start of a libp2p instance, with the real Go library."""
import os
import sys
import pytest
import subprocess

START = """
import sys
from unaiverse.networking.p2p import P2P
P2P.setup_library()
P2P(identity_dir=sys.argv[1], probe_peers=[], enable_relay_client=False).close()
"""


@pytest.mark.p2p
def test_a_node_without_probe_peers_knows_its_addresses(tmp_path):
    """On one processor the goroutines of Go start late: the node must know its addresses without waiting for them."""
    done = subprocess.run([sys.executable, "-c", START, str(tmp_path)], env=os.environ | {"GOMAXPROCS": "1"},
                          capture_output=True, text=True, timeout=60)
    assert done.returncode == 0, done.stderr
