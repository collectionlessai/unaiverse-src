// Tests of the turns of the two sides in the offers to a relayed peer. They run on the clock of synctest.
package main

import (
	"context"
	"errors"
	"slices"
	"sync"
	"testing"
	"testing/synctest"
	"time"

	"github.com/libp2p/go-libp2p/core/event"
	"github.com/libp2p/go-libp2p/core/host"
	"github.com/libp2p/go-libp2p/core/network"
	"github.com/libp2p/go-libp2p/core/peer"
	"github.com/libp2p/go-libp2p/core/protocol"
	"github.com/libp2p/go-libp2p/p2p/host/eventbus"
	ma "github.com/multiformats/go-multiaddr"

	libp2pwebrtc "unailib/webrtc"
)

// upgradeHost is a host whose connections to its one peer are what the test says.
type upgradeHost struct {
	host.Host
	id      peer.ID
	bus     event.Bus
	network *upgradeNetwork
}

func (h *upgradeHost) ID() peer.ID              { return h.id }
func (h *upgradeHost) Network() network.Network { return h.network }
func (h *upgradeHost) EventBus() event.Bus      { return h.bus }

type upgradeNetwork struct {
	network.Network
	mu    sync.Mutex
	conns []network.Conn
}

func (n *upgradeNetwork) ConnsToPeer(peer.ID) []network.Conn {
	n.mu.Lock()
	defer n.mu.Unlock()
	return n.conns
}

func (n *upgradeNetwork) change(conns []network.Conn) {
	n.mu.Lock()
	defer n.mu.Unlock()
	n.conns = conns
}

type upgradeConn struct {
	network.Conn
	addr string
	stat network.ConnStats
}

func (c upgradeConn) IsClosed() bool                { return false }
func (c upgradeConn) RemoteMultiaddr() ma.Multiaddr { return ma.StringCast(c.addr) }
func (c upgradeConn) Stat() network.ConnStats       { return c.stat }

func upgradeCircuit(dir network.Direction, limited bool) network.Conn {
	return upgradeConn{
		addr: "/ip4/203.0.113.7/tcp/4001/p2p/12D3KooWGoN3kmx1sCCMkX31q4goWdv2HfCFMDCpxZAa1Harvkrb/p2p-circuit",
		stat: network.ConnStats{Stats: network.Stats{Direction: dir, Limited: limited}},
	}
}

// madeOffer is one call of the fake transport, at a time counted from the identification of the peer.
type madeOffer struct {
	at   time.Duration
	turn bool
	took time.Duration
}

func TestOffersToARelayedPeer(t *testing.T) {
	const self, remote = peer.ID("m"), peer.ID("p")
	dialled, accepted := upgradeCircuit(network.DirOutbound, true), upgradeCircuit(network.DirInbound, true)
	direct := upgradeConn{addr: "/ip4/203.0.113.8/udp/5000/webrtc"}
	const s = time.Second
	turnAt := 15*s + 750*time.Millisecond

	first := []madeOffer{{3 * s, false, 5 * s}, {turnAt, true, 15 * s}}
	opposite := []madeOffer{{10 * s, false, 5 * s}}
	toBrowser := []madeOffer{{3 * s, false, 5 * s}}

	for _, tc := range []struct {
		name  string
		self  peer.ID
		agent string
		conns []network.Conn
		after time.Duration  // when the connections become the ones of then
		then  []network.Conn // nil for a peer that is gone
		want  []madeOffer
	}{
		{name: "the dialler of the circuit", conns: []network.Conn{dialled}, want: first},
		{name: "the other side", conns: []network.Conn{accepted}, want: opposite},
		{name: "the dialler of a circuit with no limits", conns: []network.Conn{upgradeCircuit(network.DirOutbound, false)}, want: first},
		{name: "a circuit from each side, the lower ID", conns: []network.Conn{dialled, accepted}, want: first},
		{name: "a circuit from each side, the higher ID", self: "z", conns: []network.Conn{dialled, accepted}, want: opposite},
		{name: "a browser that we dialled", agent: UnaiverseBrowserAgent, conns: []network.Conn{dialled}, want: toBrowser},
		{name: "a browser that dialled us", agent: UnaiverseBrowserAgent, conns: []network.Conn{accepted}, want: toBrowser},
		{name: "a peer with a direct connection", conns: []network.Conn{dialled, direct}},
		{name: "a direct connection before the first offer", conns: []network.Conn{dialled},
			after: 2 * s, then: []network.Conn{dialled, direct}},
		{name: "a direct connection from the offer of the other side", conns: []network.Conn{dialled},
			after: 11 * s, then: []network.Conn{dialled, direct}, want: first[:1]},
		{name: "a direct connection before the opposite offer", conns: []network.Conn{accepted},
			after: 9 * s, then: []network.Conn{accepted, direct}},
		{name: "a peer that is gone", conns: []network.Conn{dialled}, after: 2 * s},
	} {
		t.Run(tc.name, func(t *testing.T) {
			synctest.Test(t, func(t *testing.T) {
				if tc.self == "" {
					tc.self = self
				}
				if tc.agent == "" {
					tc.agent = UnaiverseIdentifyAgent
				}
				u := newUpgradeTest(t, tc.self, tc.conns)
				u.identify(remote, tc.agent, libp2pwebrtc.SignalingProtocol)
				if tc.after > 0 {
					time.Sleep(tc.after)
					u.host.network.change(tc.then)
				}
				time.Sleep(time.Minute)
				synctest.Wait()
				if !slices.Equal(u.offers, tc.want) {
					t.Errorf("offers %v, want %v", u.offers, tc.want)
				}
			})
		})
	}
}

// The identify that comes again while the offers to a peer are going on starts nothing, the one that comes after does.
func TestOneRunOfOffersPerPeer(t *testing.T) {
	synctest.Test(t, func(t *testing.T) {
		u := newUpgradeTest(t, "m", []network.Conn{upgradeCircuit(network.DirInbound, true)})
		for range 3 {
			u.identify("p", UnaiverseIdentifyAgent, libp2pwebrtc.SignalingProtocol)
			time.Sleep(4 * time.Second)
		}
		time.Sleep(time.Minute)
		synctest.Wait()
		if len(u.offers) != 1 {
			t.Fatalf("offers %v, want one", u.offers)
		}
		u.identify("p", UnaiverseIdentifyAgent, libp2pwebrtc.SignalingProtocol)
		time.Sleep(time.Minute)
		synctest.Wait()
		if len(u.offers) != 2 {
			t.Fatalf("offers %v, want one more", u.offers)
		}
	})
}

func TestNoOfferToAPeerWithoutTheSignalling(t *testing.T) {
	synctest.Test(t, func(t *testing.T) {
		u := newUpgradeTest(t, "m", []network.Conn{upgradeCircuit(network.DirOutbound, true)})
		u.identify("p", UnaiverseIdentifyAgent, UnaiverseWebRTCSignalProtocol)
		time.Sleep(time.Minute)
		synctest.Wait()
		if len(u.offers) != 0 {
			t.Fatalf("offers %v, want none", u.offers)
		}
	})
}

// upgradeTest is the service on a fake host, with a transport that never connects. As the swarm does, the transport
// ends an attempt after 15 s.
type upgradeTest struct {
	t      *testing.T
	host   *upgradeHost
	start  time.Time
	offers []madeOffer
}

func newUpgradeTest(t *testing.T, self peer.ID, conns []network.Conn) *upgradeTest {
	t.Helper()
	ctx, cancel := context.WithCancel(context.Background())
	t.Cleanup(cancel)
	u := &upgradeTest{t: t, start: time.Now(), host: &upgradeHost{
		id: self, bus: eventbus.NewBus(), network: &upgradeNetwork{conns: conns},
	}}
	err := upgradeRelayedPeers(&NodeInstance{host: u.host, ctx: ctx}, func(ctx context.Context, _ peer.ID, turn bool) error {
		began := time.Now()
		select {
		case <-ctx.Done():
		case <-time.After(15 * time.Second):
		}
		u.offers = append(u.offers, madeOffer{began.Sub(u.start), turn, time.Since(began)})
		return errors.New("no path")
	})
	if err != nil {
		t.Fatal(err)
	}
	return u
}

func (u *upgradeTest) identify(pid peer.ID, agent string, protocols ...protocol.ID) {
	u.t.Helper()
	emitter, err := u.host.bus.Emitter(new(event.EvtPeerIdentificationCompleted))
	if err != nil {
		u.t.Fatal(err)
	}
	defer emitter.Close()
	if err := emitter.Emit(event.EvtPeerIdentificationCompleted{Peer: pid, AgentVersion: agent, Protocols: protocols}); err != nil {
		u.t.Fatal(err)
	}
}
