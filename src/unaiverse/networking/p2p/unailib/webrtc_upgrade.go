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
	"github.com/libp2p/go-libp2p/core/protocol"
	"github.com/libp2p/go-libp2p/p2p/protocol/identify"
	identifypb "github.com/libp2p/go-libp2p/p2p/protocol/identify/pb"
	"github.com/libp2p/go-msgio/pbio"

	libp2pwebrtc "unailib/webrtc"
)

// offerFunc makes one offer to a peer and returns when it is connected or the attempt has failed.
type offerFunc func(ctx context.Context, pid peer.ID, turn bool) error

// upgradeRelayedPeers watches for the peers that speak the WebRTC signalling and are reached only through circuits, and
// tries to make a direct connection to each.
func upgradeRelayedPeers(ni *NodeInstance, offer offerFunc) error {
	sub, err := ni.host.EventBus().Subscribe([]any{
		new(event.EvtPeerIdentificationCompleted), new(event.EvtPeerIdentificationFailed),
	})
	if err != nil {
		return err
	}
	// A peer is identified again on each new connection and whenever its addresses or protocols change.
	var upgrading, asking sync.Map
	upgrade := func(pid peer.ID, protocols []protocol.ID, agent string) {
		if !slices.Contains(protocols, libp2pwebrtc.SignalingProtocol) || !onlyThroughCircuits(ni, pid) {
			return
		}
		if _, running := upgrading.LoadOrStore(pid, true); running {
			return
		}
		defer upgrading.Delete(pid)
		upgradeRelayedPeer(ni, pid, agent == UnaiverseBrowserAgent, offer)
	}
	askAgain := func(pid peer.ID) {
		if _, running := asking.LoadOrStore(pid, true); running {
			return
		}
		answer := identifyRelayedPeer(ni, pid)
		asking.Delete(pid)
		if answer != nil {
			upgrade(pid, protocol.ConvertFromStrings(answer.GetProtocols()), answer.GetAgentVersion())
		}
	}
	go func() {
		defer recoverGoroutine("upgradeRelayedPeers")
		defer sub.Close()
		for {
			select {
			case <-ni.ctx.Done():
				return
			case evt, ok := <-sub.Out():
				if !ok {
					return
				}
				go func() {
					defer recoverGoroutine("upgradeRelayedPeer")
					switch evt := evt.(type) {
					case event.EvtPeerIdentificationCompleted:
						upgrade(evt.Peer, evt.Protocols, evt.AgentVersion)
					case event.EvtPeerIdentificationFailed:
						askAgain(evt.Peer)
					}
				}()
			}
		}
	}()
	return nil
}

// identifyRelayedPeer asks a peer whose identify has failed who it is, until it answers. It returns nil when the peer is
// no longer reached only through circuits. go-libp2p asks once on each connection, and on a slow line that can fail.
func identifyRelayedPeer(ni *NodeInstance, pid peer.ID) *identifypb.Identify {
	for onlyThroughCircuits(ni, pid) {
		next := time.After(IdentifyRetryInterval)
		answer, err := askIdentify(ni, pid)
		if err == nil {
			return answer
		}
		logger.Debugf("[GO] ⏳ Instance %d: %s was asked again who it is and did not answer: %v", ni.instanceIndex, pid, err)
		select {
		case <-next:
		case <-ni.ctx.Done():
			return nil
		}
	}
	return nil
}

// askIdentify makes one identify request, with the time that go-libp2p gives to its own.
func askIdentify(ni *NodeInstance, pid peer.ID) (*identifypb.Identify, error) {
	ctx, cancel := context.WithTimeout(ni.ctx, identify.DefaultTimeout)
	defer cancel()
	s, err := ni.host.NewStream(network.WithNoDial(network.WithAllowLimitedConn(ctx, "identify"), "identify"), pid, identify.ID)
	if err != nil {
		return nil, err
	}
	defer s.Reset()
	deadline, _ := ctx.Deadline()
	s.SetReadDeadline(deadline)
	// The protocols and the agent are in the first message. A second one can follow, with the signed addresses alone.
	answer := new(identifypb.Identify)
	if err := pbio.NewDelimitedReader(s, 8<<10).ReadMsg(answer); err != nil {
		return nil, err
	}
	return answer, nil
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
