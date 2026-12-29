// The dial ranker of our hosts, which dials the circuits of the infrastructure relays last.
//
// Those relays (defaultRelays) limit their circuits, and pubsub does not run on a limited
// connection: a peer reached there never sends us its topics. The relay of a world has no
// limits. The default ranker of go-libp2p cannot tell the two apart and starts from the lowest
// port, which is the one of our relays.
package main

import (
	"slices"
	"strings"
	"time"

	"github.com/libp2p/go-libp2p/core/network"
	"github.com/libp2p/go-libp2p/p2p/net/swarm"
	ma "github.com/multiformats/go-multiaddr"
)

// defaultRelayDelay is how long after the last circuit of another relay the ones of
// defaultRelays start. go-libp2p opens one circuit to a peer at a time, and a circuit that
// comes while another is opening is dropped when that one succeeds. So a short delay is enough,
// and a long one is worse: a circuit that comes later, during the security handshake of a slow
// one, can overtake it.
const defaultRelayDelay = 10 * time.Millisecond

// rankDefaultRelaysLast is a network.DialRanker. It is the default one of go-libp2p, except
// that the circuits of defaultRelays start after the ones of any other relay. When there is no
// other relay nothing changes, since there is no better circuit to wait for.
//
// A node with /webrtc announces each circuit in two forms, so the ones of another relay are four
// and not two: the first of defaultRelays starts after 760 ms and not 260.
func rankDefaultRelaysLast(addrs []ma.Multiaddr) []network.AddrDelay {
	var ours, others []ma.Multiaddr
	for _, a := range addrs {
		if isDefaultRelayCircuit(a) {
			ours = append(ours, a)
		} else {
			others = append(others, a)
		}
	}
	if !slices.ContainsFunc(others, isCircuit) {
		return swarm.DefaultDialRanker(addrs)
	}

	ranked := swarm.DefaultDialRanker(others)
	var start time.Duration
	for _, r := range ranked {
		if isCircuit(r.Addr) {
			start = max(start, r.Delay+defaultRelayDelay)
		}
	}
	for _, r := range swarm.DefaultDialRanker(ours) {
		ranked = append(ranked, network.AddrDelay{Addr: r.Addr, Delay: start + r.Delay})
	}
	return ranked
}

// isDefaultRelayCircuit tells whether an address is a circuit through one of defaultRelays.
func isDefaultRelayCircuit(a ma.Multiaddr) bool {
	// The first peer ID of a circuit is the one of the relay.
	relay, err := a.ValueForProtocol(ma.P_P2P)
	return err == nil && isCircuit(a) && slices.ContainsFunc(defaultRelays, func(r string) bool {
		return strings.HasSuffix(r, "/p2p/"+relay)
	})
}
