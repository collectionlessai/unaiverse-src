// The direct WebRTC connection to a peer that is reached only through relay circuits: when it is tried, and by whom.
package main

import (
	"context"
	"slices"
	"sync"
	"time"

	"github.com/libp2p/go-libp2p/core/event"
	"github.com/libp2p/go-libp2p/core/network"
	"github.com/libp2p/go-libp2p/core/peer"

	libp2pwebrtc "unailib/webrtc"
)

// offerFunc makes one offer to a peer and returns when it is connected or the attempt has failed.
type offerFunc func(ctx context.Context, pid peer.ID, turn bool) error

// upgradeRelayedPeers watches for the peers that speak the WebRTC signalling and are reached only through circuits, and
// tries to make a direct connection to each.
func upgradeRelayedPeers(ni *NodeInstance, offer offerFunc) error {
	sub, err := ni.host.EventBus().Subscribe(new(event.EvtPeerIdentificationCompleted))
	if err != nil {
		return err
	}
	go func() {
		defer recoverGoroutine("upgradeRelayedPeers")
		defer sub.Close()
		// A peer is identified again on each new connection and whenever its addresses or protocols change.
		var upgrading sync.Map
		for {
			select {
			case <-ni.ctx.Done():
				return
			case evt, ok := <-sub.Out():
				if !ok {
					return
				}
				identified := evt.(event.EvtPeerIdentificationCompleted)
				pid := identified.Peer
				if !slices.Contains(identified.Protocols, libp2pwebrtc.SignalingProtocol) || !onlyThroughCircuits(ni, pid) {
					continue
				}
				if _, running := upgrading.LoadOrStore(pid, true); running {
					continue
				}
				go func() {
					defer recoverGoroutine("upgradeRelayedPeer")
					defer upgrading.Delete(pid)
					upgradeRelayedPeer(ni, pid, identified.AgentVersion == UnaiverseBrowserAgent, offer)
				}()
			}
		}
	}()
	return nil
}

// upgradeRelayedPeer makes the offers of this node to a peer just identified, as long as it has no direct connection.
// The two sides offer in turn, since the direction of the offer can decide whether a direct path is found, and TURN
// comes last, since it would win over a direct path that takes a little longer. Neither side is told that an offer of
// the other one has failed, so both go by the time since the identification, which is about the same for the two.
func upgradeRelayedPeer(ni *NodeInstance, pid peer.ID, browser bool, offer offerFunc) {
	start := time.Now()
	stillRelayedAfter := func(wait time.Duration) bool {
		select {
		case <-time.After(time.Until(start.Add(wait))):
			return onlyThroughCircuits(ni, pid)
		case <-ni.ctx.Done():
			return false
		}
	}

	if !stillRelayedAfter(WebRTCUpgradeWait) {
		return
	}
	if !offersFirst(ni, pid, browser) {
		if stillRelayedAfter(WebRTCOppositeOfferWait) {
			offerWebRTCConnection(ni, pid, false, offer)
		}
		return
	}
	offerWebRTCConnection(ni, pid, false, offer)
	// Toward a browser the offer with TURN is not ours: the browser makes it, after its own one without.
	if !browser && stillRelayedAfter(WebRTCOppositeOfferWait+WebRTCDirectStageTimeout+WebRTCStagePause) {
		offerWebRTCConnection(ni, pid, true, offer)
	}
}

// offersFirst reports whether the first offer to a relayed peer is ours. It always is toward a browser. Between two
// nodes of this library it belongs to the one that dialled the circuit and, when each has dialled one, to the lower ID.
func offersFirst(ni *NodeInstance, pid peer.ID, browser bool) bool {
	if browser {
		return true
	}
	var dialled, accepted bool
	for _, c := range ni.host.Network().ConnsToPeer(pid) {
		if c.Stat().Direction == network.DirOutbound {
			dialled = true
		} else {
			accepted = true
		}
	}
	if dialled && accepted {
		return ni.host.ID() < pid
	}
	return dialled
}

// onlyThroughCircuits reports whether the peer is connected, and by no direct connection.
func onlyThroughCircuits(ni *NodeInstance, pid peer.ID) bool {
	rank := bestConnRank(ni, pid)
	return rank != -1 && rank != connRankDirect
}

func offerWebRTCConnection(ni *NodeInstance, pid peer.ID, turn bool, offer offerFunc) {
	ctx := ni.ctx
	if !turn { // the attempt with TURN has the 15 s that the swarm gives to every dial
		var cancel context.CancelFunc
		ctx, cancel = context.WithTimeout(ctx, WebRTCDirectStageTimeout)
		defer cancel()
	}
	logger.Infof("[GO] ↪️ Instance %d: %s is reached only through a relay. Offering a WebRTC connection (TURN: %t)...", ni.instanceIndex, pid, turn)
	if err := offer(ctx, pid, turn); err != nil {
		logger.Infof("[GO] ⚠️ Instance %d: The WebRTC offer to %s gave no connection (TURN: %t): %v", ni.instanceIndex, pid, turn, err)
		return
	}
	logger.Infof("[GO] ✅ Instance %d: %s is connected without the relay after a WebRTC offer (TURN: %t).", ni.instanceIndex, pid, turn)
}
