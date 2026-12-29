package main

import (
	"context"
	"fmt"
	"maps"
	"testing"
	"time"

	"github.com/libp2p/go-libp2p"
	"github.com/libp2p/go-libp2p/core/host"
	"github.com/libp2p/go-libp2p/core/network"
	"github.com/libp2p/go-libp2p/core/peer"
	"github.com/libp2p/go-libp2p/p2p/net/swarm"
	"github.com/libp2p/go-libp2p/p2p/protocol/circuitv2/client"
	ma "github.com/multiformats/go-multiaddr"

	libp2pwebrtc "unailib/webrtc"
)

// The circuits of a peer behind a NAT: two through a relay of ours and two through its world.
var (
	ourQUIC   = defaultRelays[2] + "/p2p-circuit"
	ourTCP    = defaultRelays[0] + "/p2p-circuit"
	worldQUIC = "/ip4/1.2.3.4/udp/34005/quic-v1/p2p/12D3KooWPxgYrRUenTW4wP1NNXBsrMEJmodx56g1FCDm4R2HY2mD/p2p-circuit"
	worldTCP  = "/ip4/1.2.3.4/tcp/34004/p2p/12D3KooWPxgYrRUenTW4wP1NNXBsrMEJmodx56g1FCDm4R2HY2mD/p2p-circuit"
)

// delaysWith returns the delay that a ranker gives to each address.
func delaysWith(ranker network.DialRanker, addrs ...string) map[string]time.Duration {
	var list []ma.Multiaddr
	for _, a := range addrs {
		list = append(list, ma.StringCast(a))
	}
	delays := make(map[string]time.Duration)
	for _, r := range ranker(list) {
		delays[r.Addr.String()] = r.Delay
	}
	return delays
}

// Our circuits start after the last one of the world, which keeps the delays of the default
// ranker. A private address, which every peer behind a NAT publishes, changes nothing.
func TestCircuitsOfDefaultRelaysStartLast(t *testing.T) {
	private := "/ip4/10.1.0.116/tcp/43931"
	want := map[string]time.Duration{
		private:   0,
		worldQUIC: 0,
		worldTCP:  250 * time.Millisecond,
		ourQUIC:   260 * time.Millisecond,
		ourTCP:    510 * time.Millisecond,
	}
	if got := delaysWith(rankDefaultRelaysLast, ourQUIC, ourTCP, private, worldTCP, worldQUIC); !maps.Equal(got, want) {
		t.Errorf("delays %v, want %v", got, want)
	}
}

// Without a circuit through another relay the delays are the ones of the default ranker.
func TestDialRankerChangesNothingWithoutAnotherRelay(t *testing.T) {
	cases := map[string][]string{
		"our circuits only":                  {ourTCP, ourQUIC},
		"our circuits and a private address": {ourTCP, ourQUIC, "/ip4/10.1.0.116/tcp/43931"},
		"our circuits and a public address":  {ourTCP, ourQUIC, "/ip4/1.2.3.4/tcp/4001"},
		"no circuits":                        {"/ip4/1.2.3.4/tcp/4001", "/ip4/1.2.3.4/udp/4001/quic-v1"},
	}
	for name, addrs := range cases {
		got, want := delaysWith(rankDefaultRelaysLast, addrs...), delaysWith(swarm.DefaultDialRanker, addrs...)
		if !maps.Equal(got, want) {
			t.Errorf("%s: delays %v, want %v", name, got, want)
		}
	}
}

// With /webrtc the bare address starts at once, and our circuits still start after the ones of the world, which
// come in two forms.
func TestOurCircuitsStartLastWithWebRTC(t *testing.T) {
	delays := delaysWith(libp2pwebrtc.DialRanker(rankDefaultRelaysLast),
		ourQUIC, "/webrtc", worldQUIC, worldQUIC+"/webrtc", worldTCP, worldTCP+"/webrtc")
	if d := delays["/webrtc"]; d != 0 {
		t.Errorf("/webrtc starts after %v, want at once", d)
	}
	if d, want := delays[ourQUIC], 760*time.Millisecond; d != want {
		t.Errorf("our circuit starts after %v, want %v", d, want)
	}
}

// A peer that reserved on a relay of ours and on the one of its world is reached through the
// second, on a connection without limits.
func TestPeerIsReachedThroughTheRelayWithoutLimits(t *testing.T) {
	ours, world := newChatRelay(t, true), newChatRelay(t, false)
	saved := defaultRelays
	t.Cleanup(func() { defaultRelays = saved })
	defaultRelays = []string{fmt.Sprintf("%s/p2p/%s", ours.Addrs()[0], ours.ID())}

	target := newLoopbackHost(t)
	reader, err := libp2p.New(libp2p.NoListenAddrs, libp2p.EnableRelay(),
		libp2p.SwarmOpts(swarm.WithDialRanker(rankDefaultRelaysLast)))
	if err != nil {
		t.Fatalf("reader: %v", err)
	}
	t.Cleanup(func() { reader.Close() })

	ctx, cancel := context.WithTimeout(context.Background(), 10*time.Second)
	defer cancel()
	peerInfo := peer.AddrInfo{ID: target.ID()}
	// The reader is connected to the relays, so the port of a circuit is not dialled and only
	// ranks: ours has the lowest one, as in production.
	for i, relay := range []host.Host{ours, world} {
		relayInfo := peer.AddrInfo{ID: relay.ID(), Addrs: relay.Addrs()}
		for _, h := range []host.Host{target, reader} {
			if err := h.Connect(ctx, relayInfo); err != nil {
				t.Fatalf("connect to a relay: %v", err)
			}
		}
		if _, err := client.Reserve(ctx, target, relayInfo); err != nil {
			t.Fatalf("reservation: %v", err)
		}
		circuit := fmt.Sprintf("/ip4/127.0.0.1/tcp/%d/p2p/%s/p2p-circuit", i+1, relay.ID())
		peerInfo.Addrs = append(peerInfo.Addrs, ma.StringCast(circuit))
	}

	if err := reader.Connect(ctx, peerInfo); err != nil {
		t.Fatalf("connect to the peer: %v", err)
	}
	if conn := reader.Network().ConnsToPeer(target.ID())[0]; conn.Stat().Limited {
		t.Errorf("the peer was reached on a limited connection, via %s", conn.RemoteMultiaddr())
	}
}
