// Helpers shared by the tests.
package main

import (
	"context"
	"testing"
	"time"

	"github.com/libp2p/go-libp2p/core/host"
	"github.com/libp2p/go-libp2p/core/peer"
)

// useSessionTestSettings sets what is package-level and normally comes from InitializeLibrary
// (the size limit, the limits of the store) and removes the ICE servers, so that the WebRTC
// connections of a test meet on the host candidates. To be called before any node exists:
// the goroutines of the nodes read these variables.
func useSessionTestSettings(t *testing.T, maxMessageSize uint32) {
	t.Helper()
	prevMax, prevQueueLen, prevChannels, prevSTUN := MaxMessageSize, maxChannelQueueLen, maxUniqueChannels, defaultSTUNServers
	MaxMessageSize, maxChannelQueueLen, maxUniqueChannels, defaultSTUNServers = maxMessageSize, 64, 64, nil
	t.Cleanup(func() {
		MaxMessageSize, maxChannelQueueLen, maxUniqueChannels, defaultSTUNServers = prevMax, prevQueueLen, prevChannels, prevSTUN
	})
}

func connectNodes(t *testing.T, from, to host.Host) {
	t.Helper()
	if err := from.Connect(context.Background(), peer.AddrInfo{ID: to.ID(), Addrs: to.Addrs()}); err != nil {
		t.Fatalf("connect: %v", err)
	}
}

func waitUntil(t *testing.T, what string, ok func() bool) {
	t.Helper()
	deadline := time.Now().Add(10 * time.Second)
	for time.Now().Before(deadline) {
		if ok() {
			return
		}
		time.Sleep(10 * time.Millisecond)
	}
	t.Fatalf("timed out waiting for %s", what)
}
