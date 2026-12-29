// Tests of the turns of the two sides in the offers to a relayed peer. They run on the clock of synctest.
package main

import (
	"bytes"
	"context"
	"errors"
	"slices"
	"sync"
	"testing"
	"testing/synctest"
	"time"

	"github.com/libp2p/go-libp2p"
	"github.com/libp2p/go-libp2p/core/event"
	"github.com/libp2p/go-libp2p/core/host"
	"github.com/libp2p/go-libp2p/core/network"
	"github.com/libp2p/go-libp2p/core/peer"
	"github.com/libp2p/go-libp2p/core/protocol"
	"github.com/libp2p/go-libp2p/p2p/host/eventbus"
	identifypb "github.com/libp2p/go-libp2p/p2p/protocol/identify/pb"
	"github.com/libp2p/go-msgio/pbio"
	ma "github.com/multiformats/go-multiaddr"
	pwebrtc "github.com/pion/webrtc/v4"

	libp2pwebrtc "unailib/webrtc"
)

// upgradeHost is a host whose connections to its one peer are what the test says.
type upgradeHost struct {
	host.Host
	id      peer.ID
	bus     event.Bus
	network *upgradeNetwork

	start  time.Time
	asked  []time.Duration // the identify requests to the peer, at a time counted from start
	silent int             // how many of them get no answer
	agent  string          // what the others get
}

func (h *upgradeHost) ID() peer.ID              { return h.id }
func (h *upgradeHost) Network() network.Network { return h.network }
func (h *upgradeHost) EventBus() event.Bus      { return h.bus }

// NewStream is an identify request: the only stream that the upgrade opens by itself.
func (h *upgradeHost) NewStream(ctx context.Context, _ peer.ID, _ ...protocol.ID) (network.Stream, error) {
	h.asked = append(h.asked, time.Since(h.start))
	if len(h.asked) <= h.silent {
		<-ctx.Done()
		return nil, ctx.Err()
	}
	var answer bytes.Buffer
	err := pbio.NewDelimitedWriter(&answer).WriteMsg(&identifypb.Identify{
		AgentVersion: &h.agent, Protocols: []string{libp2pwebrtc.SignalingProtocol},
	})
	return identifyStream{answer: &answer}, err
}

type identifyStream struct {
	network.Stream
	answer *bytes.Buffer
}

func (s identifyStream) Read(b []byte) (int, error)      { return s.answer.Read(b) }
func (s identifyStream) SetReadDeadline(time.Time) error { return nil }
func (s identifyStream) Reset() error                    { return nil }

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
		u.identify("p", UnaiverseIdentifyAgent, UnaiverseChatProtocol)
		time.Sleep(time.Minute)
		synctest.Wait()
		if len(u.offers) != 0 {
			t.Fatalf("offers %v, want none", u.offers)
		}
	})
}

// A peer whose identify has failed is asked again until it answers, and the offers go by the time of its answer.
func TestFailedIdentifyIsAskedAgain(t *testing.T) {
	dialled, accepted := upgradeCircuit(network.DirOutbound, true), upgradeCircuit(network.DirInbound, true)
	direct := upgradeConn{addr: "/ip4/203.0.113.8/udp/5000/webrtc"}
	const s = time.Second

	for _, tc := range []struct {
		name   string
		conns  []network.Conn
		agent  string
		silent int            // the requests that get no answer
		after  time.Duration  // when the connections become the ones of then
		then   []network.Conn // nil for a peer that is gone
		asked  []time.Duration
		offers []madeOffer
	}{
		{name: "a node that answers the third request", conns: []network.Conn{dialled}, agent: UnaiverseIdentifyAgent, silent: 2,
			asked:  []time.Duration{0, 15 * s, 30 * s},
			offers: []madeOffer{{33 * s, false, 5 * s}, {45*s + 750*time.Millisecond, true, 15 * s}}},
		{name: "a browser", conns: []network.Conn{accepted}, agent: UnaiverseBrowserAgent,
			asked: []time.Duration{0}, offers: []madeOffer{{3 * s, false, 5 * s}}},
		{name: "a peer with a direct connection", conns: []network.Conn{dialled, direct}},
		{name: "a direct connection between two requests", conns: []network.Conn{dialled}, silent: 100,
			after: 10 * s, then: []network.Conn{dialled, direct}, asked: []time.Duration{0}},
		{name: "a peer that is gone", conns: []network.Conn{dialled}, silent: 100, after: 10 * s, asked: []time.Duration{0}},
	} {
		t.Run(tc.name, func(t *testing.T) {
			synctest.Test(t, func(t *testing.T) {
				u := newUpgradeTest(t, "m", tc.conns)
				u.host.agent, u.host.silent = tc.agent, tc.silent
				u.failIdentify("p")
				if tc.after > 0 {
					time.Sleep(tc.after)
					u.host.network.change(tc.then)
				}
				time.Sleep(2 * time.Minute)
				synctest.Wait()
				if !slices.Equal(u.host.asked, tc.asked) {
					t.Errorf("asked at %v, want %v", u.host.asked, tc.asked)
				}
				if !slices.Equal(u.offers, tc.offers) {
					t.Errorf("offers %v, want %v", u.offers, tc.offers)
				}
			})
		})
	}
}

// The identify of a second connection fails while the peer is being asked, and that of a third works: there is one round
// of requests and one of offers, which does not wait for the answer.
func TestOneRoundOfRequestsPerPeer(t *testing.T) {
	synctest.Test(t, func(t *testing.T) {
		u := newUpgradeTest(t, "m", []network.Conn{upgradeCircuit(network.DirOutbound, true)})
		u.host.agent, u.host.silent = UnaiverseIdentifyAgent, 1
		u.failIdentify("p")
		time.Sleep(time.Second)
		u.failIdentify("p")
		time.Sleep(time.Second)
		u.identify("p", UnaiverseIdentifyAgent, libp2pwebrtc.SignalingProtocol)
		time.Sleep(time.Minute)
		synctest.Wait()
		if want := []time.Duration{0, 15 * time.Second}; !slices.Equal(u.host.asked, want) {
			t.Errorf("asked at %v, want %v", u.host.asked, want)
		}
		if len(u.offers) != 2 || u.offers[0].at != 5*time.Second {
			t.Errorf("offers %v, want two, the first after 5 s", u.offers)
		}
	})
}

// The answer of go-libp2p, on a circuit with the limits of our relays.
func TestAskIdentifyThroughACircuit(t *testing.T) {
	a := newChatNode(t, libp2p.NoListenAddrs, libp2p.EnableRelay())
	b := newChatNode(t, libp2p.NoListenAddrs, libp2p.EnableRelay(), libp2p.UserAgent(UnaiverseIdentifyAgent))
	relayedLink(t, newChatRelay(t, true), a.host, b.host)
	answer, err := askIdentify(a, b.host.ID())
	if err != nil {
		t.Fatal(err)
	}
	if !slices.Contains(answer.GetProtocols(), UnaiverseChatProtocol) || answer.GetAgentVersion() != UnaiverseIdentifyAgent {
		t.Errorf("agent %q, protocols %v", answer.GetAgentVersion(), answer.GetProtocols())
	}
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
		id: self, bus: eventbus.NewBus(), network: &upgradeNetwork{conns: conns}, start: time.Now(),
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
	u.emit(new(event.EvtPeerIdentificationCompleted),
		event.EvtPeerIdentificationCompleted{Peer: pid, AgentVersion: agent, Protocols: protocols})
}

func (u *upgradeTest) failIdentify(pid peer.ID) {
	u.t.Helper()
	u.emit(new(event.EvtPeerIdentificationFailed), event.EvtPeerIdentificationFailed{Peer: pid})
}

func (u *upgradeTest) emit(eventType, evt any) {
	u.t.Helper()
	emitter, err := u.host.bus.Emitter(eventType)
	if err != nil {
		u.t.Fatal(err)
	}
	defer emitter.Close()
	if err := emitter.Emit(evt); err != nil {
		u.t.Fatal(err)
	}
}

// newRelayedNode is a node that a peer reaches only through a relay, with the transport and the service of the upgrade.
func newRelayedNode(t *testing.T) *NodeInstance {
	t.Helper()
	ni := newChatNode(t, libp2p.NoListenAddrs, libp2p.EnableRelay())
	ni.disconnectionTimers = make(map[peer.ID]context.CancelFunc)
	setupNotifiers(ni)
	transport, err := libp2pwebrtc.New(ni.host, func(bool) pwebrtc.Configuration { return pwebrtc.Configuration{} })
	if err != nil {
		t.Fatal(err)
	}
	if err := upgradeRelayedPeers(ni, transport.Connect); err != nil {
		t.Fatal(err)
	}
	return ni
}

// The chat stream and the Session of two peers begin on the circuit. After the upgrade they go on the new connection, in
// the two directions and with no message lost or out of order, and they do not need the relay any more.
func TestChatAndSessionLeaveTheCircuitAfterTheUpgrade(t *testing.T) {
	for name, limited := range map[string]bool{"an infrastructure relay": true, "a world host": false} {
		t.Run(name, func(t *testing.T) {
			useSessionTestSettings(t, 8<<20)
			relay := newChatRelay(t, limited)
			a, b := newRelayedNode(t), newRelayedNode(t)
			relayedLink(t, relay, a.host, b.host)

			var sent []string
			talk := func(text string, wantRank int) {
				t.Helper()
				sent = append(sent, text)
				for _, way := range [][2]*NodeInstance{{a, b}, {b, a}} {
					from, to := way[0], way[1]
					sendChat(t, from, to.host.ID(), chatTestChannel, text)
					waitQueued(t, to, chatTestChannel, sent...)
					if got := chatEntry(from, to.host.ID()).rank; got != wantRank {
						t.Errorf("chat %q on a %s connection, want %s", text, connRankName(got), connRankName(wantRank))
					}
					if err := sendSessionFrame(from, to.host.ID(), SessionControlProtocol, []byte(text)); err != nil {
						t.Fatalf("Session frame %q: %v", text, err)
					}
					waitQueued(t, to, SessionControlProtocol, sent...)
					arrivedOn, _ := to.sessionConns.Load(from.host.ID())
					if got := connRank(arrivedOn.(network.Conn)); got != wantRank {
						t.Errorf("Session frame %q on a %s connection, want %s", text, connRankName(got), connRankName(wantRank))
					}
				}
			}

			talk("on the circuit", bestConnRank(a, b.host.ID()))
			waitUntil(t, "the upgrade on the two sides", func() bool {
				return bestConnRank(a, b.host.ID()) == connRankDirect && bestConnRank(b, a.host.ID()) == connRankDirect
			})
			talk("after the upgrade", connRankDirect)
			relay.Close()
			waitUntil(t, "the end of the circuit", func() bool {
				return len(a.host.Network().ConnsToPeer(b.host.ID())) == 1 && len(b.host.Network().ConnsToPeer(a.host.ID())) == 1
			})
			talk("without the relay", connRankDirect)
		})
	}
}
