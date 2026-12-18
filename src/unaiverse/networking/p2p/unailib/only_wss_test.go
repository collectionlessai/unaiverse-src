package main

import (
	"testing"

	ma "github.com/multiformats/go-multiaddr"
)

const onlyWSSRelay = "12D3KooWEXse6zf6g6rsFckJqXA6SWWrENNB3oN8tG5qPEPWV5do"

// A node with NODE_ONLY_WSS=1 dials every spelling of a secure WebSocket and the relay
// circuits, and nothing else.
func TestOnlyWSSDialsOnlySecureWebSocket(t *testing.T) {
	cases := map[string]bool{
		"/dns4/world.example/tcp/443/tls/ws":                                 true,
		"/ip4/1.2.3.4/tcp/443/tls/sni/1-2-3-4.k51qzi5uqu5d.libp2p.direct/ws": true,
		"/dns4/world.example/tcp/443/wss":                                    true,
		"/ip4/1.2.3.4/tcp/4001/p2p/" + onlyWSSRelay + "/p2p-circuit":         true,
		"/ip4/1.2.3.4/tcp/4001/ws":                                           false,
		"/ip4/1.2.3.4/tcp/4001":                                              false,
		"/ip4/1.2.3.4/udp/4001/quic-v1":                                      false,
		"/ip4/1.2.3.4/udp/4001/quic-v1/webtransport":                         false,
		"/ip4/1.2.3.4/udp/4001/webrtc-direct":                                false,
	}
	for addr, want := range cases {
		if got := (onlyWSSGater{}).InterceptAddrDial("", ma.StringCast(addr)); got != want {
			t.Errorf("dial %s: allowed %v, want %v", addr, got, want)
		}
	}
}
