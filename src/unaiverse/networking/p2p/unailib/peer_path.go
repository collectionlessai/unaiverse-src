// What the messages with a peer pass through, as GetConnectedPeers tells it.
package main

import (
	"github.com/libp2p/go-libp2p/core/network"
	"github.com/libp2p/go-libp2p/core/peer"
	pwebrtc "github.com/pion/webrtc/v4"
)

const (
	peerPathDirect = "direct"
	peerPathTURN   = "turn"
	peerPathRelay  = "relay"
)

// peerPath returns the path of the best connection to the peer: direct, through a TURN server or through a relay of
// libp2p. A peer that has just lost its last connection counts as relayed until it is back or forgotten.
func peerPath(ni *NodeInstance, pid peer.ID) string {
	path := peerPathRelay
	for _, c := range ni.host.Network().ConnsToPeer(pid) {
		if c.IsClosed() || connRank(c) != connRankDirect {
			continue
		}
		if !throughTURN(c) {
			return peerPathDirect
		}
		path = peerPathTURN
	}
	return path
}

// throughTURN reports whether a WebRTC connection passes through a TURN server, of this node or of the peer.
func throughTURN(c network.Conn) bool {
	var pc *pwebrtc.PeerConnection
	if !c.As(&pc) {
		return false
	}
	pair, err := pc.SCTP().Transport().ICETransport().GetSelectedCandidatePair()
	if err != nil || pair == nil {
		return false
	}
	if pair.Local.Typ == pwebrtc.ICECandidateTypeRelay || pair.Remote.Typ == pwebrtc.ICECandidateTypeRelay {
		return true
	}
	if pair.Remote.Typ != pwebrtc.ICECandidateTypePrflx {
		return false
	}
	// A packet through the TURN server of the peer can come before the candidate that names the server. pion then keeps
	// the pair with the address it saw, and lists the candidate apart.
	for _, s := range pc.GetStats() {
		candidate, ok := s.(pwebrtc.ICECandidateStats)
		if ok && candidate.Type == pwebrtc.StatsTypeRemoteCandidate &&
			candidate.CandidateType == pwebrtc.ICECandidateTypeRelay && candidate.IP == pair.Remote.Address {
			return true
		}
	}
	return false
}
