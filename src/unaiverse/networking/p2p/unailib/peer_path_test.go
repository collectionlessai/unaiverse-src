// Tests of the path of a peer, as GetConnectedPeers tells it.
package main

import (
	"context"
	"net"
	"testing"
	"time"

	"github.com/libp2p/go-libp2p"
	"github.com/pion/turn/v4"
	pwebrtc "github.com/pion/webrtc/v4"

	libp2pwebrtc "unailib/webrtc"
)

func checkPath(t *testing.T, a, b *NodeInstance, want string) {
	t.Helper()
	for _, way := range [][2]*NodeInstance{{a, b}, {b, a}} {
		if got := peerPath(way[0], way[1].host.ID()); got != want {
			t.Errorf("path %q, want %q", got, want)
		}
	}
}

func TestPathIsTheRelayUntilADirectConnectionAppears(t *testing.T) {
	useSessionTestSettings(t, 8<<20)
	a, b := newChatNode(t), newChatNode(t)
	checkPath(t, a, b, peerPathRelay) // no connection, as after the loss of the last one
	relayedLink(t, newChatRelay(t, false), a.host, b.host)
	checkPath(t, a, b, peerPathRelay)
	directLink(t, a.host, b.host)
	checkPath(t, a, b, peerPathDirect)
}

// newTestTURNServer starts a TURN server on the loopback and returns its entry of an ICE config.
func newTestTURNServer(t *testing.T) pwebrtc.ICEServer {
	t.Helper()
	conn, err := net.ListenPacket("udp4", "127.0.0.1:0")
	if err != nil {
		t.Fatal(err)
	}
	server, err := turn.NewServer(turn.ServerConfig{
		Realm: "test",
		AuthHandler: func(user, realm string, _ net.Addr) ([]byte, bool) {
			return turn.GenerateAuthKey(user, realm, "secret"), true
		},
		PacketConnConfigs: []turn.PacketConnConfig{{
			PacketConn: conn,
			RelayAddressGenerator: &turn.RelayAddressGeneratorStatic{
				RelayAddress: net.IPv4(127, 0, 0, 1), Address: "127.0.0.1",
			},
		}},
	})
	if err != nil {
		t.Fatal(err)
	}
	t.Cleanup(func() { server.Close() })
	return pwebrtc.ICEServer{URLs: []string{"turn:" + conn.LocalAddr().String()}, Username: "user", Credential: "secret"}
}

// Only one of the two sides has a TURN server, and both must say that the link passes through it. When the other side
// offers, it sees the address of the server before the candidate that names it.
func TestPathThroughTURNIsToldByBothSides(t *testing.T) {
	for name, turnSideOffers := range map[string]bool{"the side with TURN offers": true, "the other side offers": false} {
		t.Run(name, func(t *testing.T) {
			useSessionTestSettings(t, 8<<20)
			newNode := func(config pwebrtc.Configuration) (*NodeInstance, *libp2pwebrtc.Transport) {
				ni := newChatNode(t, libp2p.NoListenAddrs, libp2p.EnableRelay())
				transport, err := libp2pwebrtc.New(ni.host, func(bool) pwebrtc.Configuration { return config })
				if err != nil {
					t.Fatal(err)
				}
				return ni, transport
			}
			withTURN, turnTransport := newNode(pwebrtc.Configuration{
				ICEServers: []pwebrtc.ICEServer{newTestTURNServer(t)}, ICETransportPolicy: pwebrtc.ICETransportPolicyRelay,
			})
			other, otherTransport := newNode(pwebrtc.Configuration{})
			relayedLink(t, newChatRelay(t, true), withTURN.host, other.host)

			offerer, answerer := turnTransport, other
			if !turnSideOffers {
				offerer, answerer = otherTransport, withTURN
			}
			ctx, cancel := context.WithTimeout(context.Background(), 10*time.Second)
			defer cancel()
			if err := offerer.Connect(ctx, answerer.host.ID(), true); err != nil {
				t.Fatal(err)
			}
			waitUntil(t, "the connection on the two sides", func() bool {
				return bestConnRank(withTURN, other.host.ID()) == connRankDirect &&
					bestConnRank(other, withTURN.host.ID()) == connRankDirect
			})
			checkPath(t, withTURN, other, peerPathTURN)
		})
	}
}
