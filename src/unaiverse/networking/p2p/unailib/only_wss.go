// The gater of a node started with NODE_ONLY_WSS=1, for the networks whose firewall lets a
// plain connection open and then drops it in silence, but leaves the secure WebSocket alone.
//
// Such a node has the WebSocket transport only (see CreateNode), which still dials a plain
// /ws address. A filter on the addresses that Python dials is not enough: libp2p learns the
// other addresses of a peer once connected and dials them by itself (a redial, a Session frame
// to a peer with no connection, AutoRelay). The gater sees every dial.
package main

import (
	"github.com/libp2p/go-libp2p/core/control"
	"github.com/libp2p/go-libp2p/core/network"
	"github.com/libp2p/go-libp2p/core/peer"
	ma "github.com/multiformats/go-multiaddr"
)

// onlyWSSGater lets a node dial the others only on secure WebSocket.
type onlyWSSGater struct{}

// InterceptAddrDial allows a secure WebSocket address and a relay circuit: the dial to the
// relay of a circuit passes through the gater on its own.
func (onlyWSSGater) InterceptAddrDial(_ peer.ID, a ma.Multiaddr) bool {
	return isSecureWebSocket(a) || isCircuit(a)
}

// What arrives needs no check: the WebSocket listener is the only one the node has.

func (onlyWSSGater) InterceptPeerDial(peer.ID) bool { return true }

func (onlyWSSGater) InterceptAccept(network.ConnMultiaddrs) bool { return true }

func (onlyWSSGater) InterceptSecured(network.Direction, peer.ID, network.ConnMultiaddrs) bool {
	return true
}

func (onlyWSSGater) InterceptUpgraded(network.Conn) (bool, control.DisconnectReason) {
	return true, 0
}

// isSecureWebSocket tells whether an address is a WebSocket over TLS, in any of the spellings
// that go-libp2p accepts: /wss, /tls/ws and /tls/sni/<host>/ws (the one of AutoTLS).
func isSecureWebSocket(a ma.Multiaddr) bool {
	tls := false
	for _, c := range a {
		switch c.Protocol().Code {
		case ma.P_WSS:
			return true
		case ma.P_TLS:
			tls = true
		case ma.P_WS:
			return tls
		}
	}
	return false
}

// isCircuit tells whether an address goes through a relay.
func isCircuit(a ma.Multiaddr) bool {
	_, err := a.ValueForProtocol(ma.P_CIRCUIT)
	return err == nil
}
