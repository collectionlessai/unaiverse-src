// Tests of the addresses that a node with the /webrtc transport announces.
package main

import (
	"context"
	"fmt"
	"slices"
	"strings"
	"testing"

	"github.com/libp2p/go-libp2p"
	"github.com/libp2p/go-libp2p/core/peer"
	ma "github.com/multiformats/go-multiaddr"
	pwebrtc "github.com/pion/webrtc/v4"

	libp2pwebrtc "unailib/webrtc"
)

// checkWebRTCForms fails unless every circuit of addrs is there in both forms, the bare /webrtc in none.
func checkWebRTCForms(t *testing.T, whose string, addrs []ma.Multiaddr) {
	t.Helper()
	var list []string
	for _, addr := range addrs {
		transportAddr, _ := peer.SplitAddr(addr)
		list = append(list, transportAddr.String())
	}
	circuits, forms := 0, 0
	for _, addr := range list {
		if strings.HasSuffix(addr, "/p2p-circuit") {
			circuits++
			if !slices.Contains(list, addr+"/webrtc") {
				t.Errorf("%s: no /webrtc form of %s", whose, addr)
			}
		} else if strings.HasSuffix(addr, "/webrtc") {
			forms++
		}
	}
	if circuits == 0 || forms != circuits {
		t.Errorf("%s: %d circuits and %d /webrtc addresses in %v", whose, circuits, forms, list)
	}
}

func TestPrivateNodeAnnouncesItsCircuitsForWebRTC(t *testing.T) {
	var static []peer.AddrInfo
	for i := 0; i < 2; i++ {
		relay := newTestRelay(t)
		static = append(static, peer.AddrInfo{ID: relay.ID(), Addrs: relay.Network().ListenAddresses()})
	}
	node, err := libp2p.New(
		libp2p.ListenAddrStrings("/ip4/127.0.0.1/tcp/0"),
		libp2p.ForceReachabilityPrivate(),
		libp2p.EnableAutoRelayWithStaticRelays(static, autoRelayOptions()...),
		libp2p.AddrsFactory(libp2pwebrtc.AddrsFactory(func(addrs []ma.Multiaddr) []ma.Multiaddr { return addrs })),
	)
	if err != nil {
		t.Fatalf("node: %v", err)
	}
	t.Cleanup(func() { node.Close() })
	transport, err := libp2pwebrtc.New(node, func(bool) pwebrtc.Configuration { return pwebrtc.Configuration{} })
	if err != nil {
		t.Fatalf("transport: %v", err)
	}
	waitForRelayState(t, node, "a relay", func(relay peer.ID) bool { return relay != "" })
	checkWebRTCForms(t, "the host", node.Addrs())

	// The peer dials the direct address alone, so it has the circuits from identify.
	other := newLoopbackHost(t)
	direct := slices.DeleteFunc(node.Addrs(), isCircuit)
	if err := other.Connect(context.Background(), peer.AddrInfo{ID: node.ID(), Addrs: direct}); err != nil {
		t.Fatalf("connect: %v", err)
	}
	checkWebRTCForms(t, "a peer, after identify", other.Peerstore().Addrs(node.ID()))

	// The circuit of a slot that the node reserved by hand does not pass through the host.
	byHand := ma.StringCast(fmt.Sprintf("/ip4/192.0.0.201/tcp/4001/p2p/%s/p2p-circuit", static[0].ID))
	ni := &NodeInstance{host: node, webrtcTransport: transport, privateRelayAddrs: []ma.Multiaddr{byHand}}
	announced, err := goGetNodeAddresses(ni, "")
	if err != nil {
		t.Fatal(err)
	}
	checkWebRTCForms(t, "a slot reserved by hand", announced)

	ni.webrtcTransport = nil
	if announced, _ = goGetNodeAddresses(ni, ""); len(announced) != 1 {
		t.Errorf("a node with no /webrtc transport announces %v", announced)
	}
}
