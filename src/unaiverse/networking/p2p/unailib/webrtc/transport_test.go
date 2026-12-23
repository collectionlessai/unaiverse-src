package libp2pwebrtc

import (
	"bytes"
	"context"
	"encoding/json"
	"fmt"
	"io"
	"log/slog"
	"regexp"
	"slices"
	"strings"
	"sync"
	"testing"
	"time"

	"github.com/libp2p/go-libp2p"
	"github.com/libp2p/go-libp2p/core/host"
	"github.com/libp2p/go-libp2p/core/network"
	"github.com/libp2p/go-libp2p/core/peer"
	"github.com/libp2p/go-libp2p/gologshim"
	"github.com/libp2p/go-libp2p/p2p/net/swarm"
	"github.com/libp2p/go-libp2p/p2p/protocol/circuitv2/client"
	"github.com/libp2p/go-msgio/pbio"
	ma "github.com/multiformats/go-multiaddr"
	"github.com/pion/webrtc/v4"
	"google.golang.org/protobuf/proto"
)

const echoProtocol = "/test/echo/1.0.0"

// testNode is a host that listens on no address, so that it is reached through a relay only.
type testNode struct {
	host.Host
	transport *Transport
	config    webrtc.Configuration

	mu    sync.Mutex
	turns []bool // what the transport asked iceConfig, in order
}

func newTestHost(t *testing.T, opts ...libp2p.Option) host.Host {
	t.Helper()
	h, err := libp2p.New(opts...)
	if err != nil {
		t.Fatal(err)
	}
	t.Cleanup(func() { h.Close() })
	return h
}

func newTestNode(t *testing.T) *testNode {
	t.Helper()
	n := &testNode{Host: newTestHost(t, libp2p.NoListenAddrs, libp2p.EnableRelay(),
		libp2p.SwarmOpts(swarm.WithDialRanker(DialRanker(swarm.DefaultDialRanker))))}
	transport, err := New(n.Host, func(turn bool) webrtc.Configuration {
		n.mu.Lock()
		defer n.mu.Unlock()
		n.turns = append(n.turns, turn)
		return n.config
	})
	if err != nil {
		t.Fatal(err)
	}
	n.transport = transport
	n.SetStreamHandler(echoProtocol, func(s network.Stream) {
		io.Copy(s, s)
		s.Close()
	})
	return n
}

func (n *testNode) askedTURN() []bool {
	n.mu.Lock()
	defer n.mu.Unlock()
	return slices.Clone(n.turns)
}

// relayLink connects from to target through a relay on the loopback.
func relayLink(t *testing.T, from, target host.Host) {
	t.Helper()
	ctx, cancel := context.WithTimeout(context.Background(), 10*time.Second)
	defer cancel()
	relay := newTestHost(t, libp2p.ListenAddrStrings("/ip4/127.0.0.1/tcp/0"), libp2p.ForceReachabilityPublic(),
		libp2p.EnableRelayService())
	relayInfo := peer.AddrInfo{ID: relay.ID(), Addrs: relay.Addrs()}
	if err := target.Connect(ctx, relayInfo); err != nil {
		t.Fatal(err)
	}
	if _, err := client.Reserve(ctx, target, relayInfo); err != nil {
		t.Fatal(err)
	}
	circuit := relay.Addrs()[0].Encapsulate(ma.StringCast("/p2p/" + relay.ID().String() + "/p2p-circuit"))
	if err := from.Connect(ctx, peer.AddrInfo{ID: target.ID(), Addrs: []ma.Multiaddr{circuit}}); err != nil {
		t.Fatal(err)
	}
}

// webrtcConns gives the connections of h to p that are not through the relay.
func webrtcConns(h host.Host, p peer.ID) []network.Conn {
	var out []network.Conn
	for _, c := range h.Network().ConnsToPeer(p) {
		if !c.Stat().Limited {
			out = append(out, c)
		}
	}
	return out
}

func waitFor(t *testing.T, what string, within time.Duration, done func() bool) {
	t.Helper()
	for end := time.Now().Add(within); !done(); time.Sleep(5 * time.Millisecond) {
		if time.Now().After(end) {
			t.Fatalf("no %s within %s", what, within)
		}
	}
}

// openConns counts the connections that the resource manager holds for a peer.
func openConns(h host.Host, p peer.ID) int {
	var n int
	h.Network().ResourceManager().ViewPeer(p, func(s network.PeerScope) error {
		stat := s.Stat()
		n = stat.NumConnsInbound + stat.NumConnsOutbound
		return nil
	})
	return n
}

// checkEcho sends a message on a stream that takes no relayed connection.
func checkEcho(t *testing.T, from, to host.Host) {
	t.Helper()
	ctx, cancel := context.WithTimeout(context.Background(), 10*time.Second)
	defer cancel()
	s, err := from.NewStream(ctx, to.ID(), echoProtocol)
	if err != nil {
		t.Fatal(err)
	}
	defer s.Close()
	if transport := s.Conn().ConnState().Transport; transport != "webrtc" {
		t.Fatalf("the stream is on %q", transport)
	}
	if _, err := s.Write([]byte("hello")); err != nil {
		t.Fatal(err)
	}
	s.CloseWrite()
	if got, err := io.ReadAll(s); err != nil || string(got) != "hello" {
		t.Fatalf("got %q, %v", got, err)
	}
}

// Either side of the relayed connection may make the offer.
func TestConnectThroughARelay(t *testing.T) {
	for _, tc := range []struct {
		name         string
		dialerOffers bool
		turn         bool
	}{
		{"the dialler of the circuit offers", true, false},
		{"the listener of the circuit offers", false, false},
		{"the offer has TURN", true, true},
	} {
		t.Run(tc.name, func(t *testing.T) {
			dialer, target := newTestNode(t), newTestNode(t)
			relayLink(t, dialer, target)
			offerer, answerer := dialer, target
			if !tc.dialerOffers {
				offerer, answerer = target, dialer
			}

			ctx, cancel := context.WithTimeout(context.Background(), 10*time.Second)
			defer cancel()
			if err := offerer.transport.Connect(ctx, answerer.ID(), tc.turn); err != nil {
				t.Fatal(err)
			}
			waitFor(t, "connection on the answerer", 5*time.Second, func() bool {
				return len(webrtcConns(answerer, offerer.ID())) == 1
			})

			for _, side := range []struct {
				local, remote *testNode
				dir           network.Direction
				turn          bool
			}{
				{offerer, answerer, network.DirOutbound, tc.turn},
				{answerer, offerer, network.DirInbound, false},
			} {
				conns := webrtcConns(side.local, side.remote.ID())
				if len(conns) != 1 {
					t.Fatalf("%d connections, want 1", len(conns))
				}
				c := conns[0]
				if c.Stat().Direction != side.dir {
					t.Errorf("direction %s, want %s", c.Stat().Direction, side.dir)
				}
				if !c.RemotePublicKey().Equals(side.remote.Peerstore().PubKey(side.remote.ID())) {
					t.Error("the key is not the one of the peer")
				}
				for _, a := range []ma.Multiaddr{c.LocalMultiaddr(), c.RemoteMultiaddr()} {
					if !strings.HasPrefix(a.String(), "/ip") || !strings.HasSuffix(a.String(), "/webrtc") {
						t.Errorf("address %s", a)
					}
				}
				if got := side.local.askedTURN(); !slices.Equal(got, []bool{side.turn}) {
					t.Errorf("asked for TURN %v, want [%v]", got, side.turn)
				}
				checkEcho(t, side.local, side.remote)
			}
		})
	}
}

// js-libp2p wants the type in the offer and no candidate before it, and a browser refuses a candidate that names no
// part of the SDP.
func TestMessagesOfTheOfferer(t *testing.T) {
	offerer, target := newTestNode(t), newTestNode(t)
	relayLink(t, offerer, target)

	messages := make(chan *SignalingMessage, 2)
	target.SetStreamHandler(SignalingProtocol, func(s network.Stream) {
		defer s.Reset()
		r := pbio.NewDelimitedReader(s, maxSignalingMessage)
		for range 2 {
			msg := &SignalingMessage{}
			if r.ReadMsg(msg) != nil {
				return
			}
			messages <- msg
		}
	})
	ctx, cancel := context.WithTimeout(context.Background(), 5*time.Second)
	defer cancel()
	if err := offerer.transport.Connect(ctx, target.ID(), false); err == nil {
		t.Fatal("connected with no answer")
	}
	if len(messages) != 2 {
		t.Fatalf("%d messages, want 2", len(messages))
	}
	first, second := <-messages, <-messages
	if first.Type == nil || *first.Type != SignalingMessage_SDP_OFFER || strings.Contains(first.GetData(), "a=candidate") {
		t.Fatalf("the first message is %s", first)
	}
	var c webrtc.ICECandidateInit
	if err := json.Unmarshal([]byte(second.GetData()), &c); err != nil || second.GetType() != SignalingMessage_ICE_CANDIDATE {
		t.Fatalf("the second message is %s, %v", second, err)
	}
	if c.SDPMid == nil || c.SDPMLineIndex == nil {
		t.Fatalf("the candidate is %s", second.GetData())
	}
}

// A candidate must not overtake the description, so the gathering starts after the description has left.
func TestDescriptionLeavesBeforeTheGathering(t *testing.T) {
	offerer, answerer := newTestConnection(t, "offerer", "answerer"), newTestConnection(t, "answerer", "offerer")
	var offers, answers bytes.Buffer
	messages := func(pc *webrtc.PeerConnection, in, out *bytes.Buffer) signalingStream {
		return signalingStream{r: pbio.NewDelimitedReader(in, maxSignalingMessage), w: writerFunc(func(msg proto.Message) error {
			if state := pc.ICEGatheringState(); state != webrtc.ICEGatheringStateNew {
				t.Errorf("a description left with the gathering %s", state)
			}
			return pbio.NewDelimitedWriter(out).WriteMsg(msg)
		})}
	}
	if err := offer(offerer.pc, messages(offerer.pc, &answers, &offers)); err != io.EOF {
		t.Fatalf("offer: %v, want the end of the stream since there is no answer", err)
	}
	if err := answer(answerer.pc, messages(answerer.pc, &offers, &answers)); err != nil {
		t.Fatal(err)
	}
	if answers.Len() == 0 {
		t.Fatal("no answer")
	}
}

type writerFunc func(proto.Message) error

func (f writerFunc) WriteMsg(msg proto.Message) error { return f(msg) }

// A browser gives no address that we can use: we see it only in its packets. Its signalling stream may also end before
// our side is connected.
func TestPeerWithNoCandidate(t *testing.T) {
	offerer, target := newTestNode(t), newTestNode(t)
	relayLink(t, offerer, target)

	w, err := newWebRTCConnection(&network.NullScope{}, webrtc.Configuration{})
	if err != nil {
		t.Fatal(err)
	}
	pc := w.PeerConnection
	defer pc.Close()
	target.SetStreamHandler(SignalingProtocol, func(s network.Stream) {
		messages := signalingStream{r: pbio.NewDelimitedReader(s, maxSignalingMessage), w: pbio.NewDelimitedWriter(s)}
		if answer(pc, messages) != nil {
			return
		}
		s.CloseWrite()
		for {
			data, err := messages.receive(SignalingMessage_ICE_CANDIDATE)
			if err != nil {
				return
			}
			var c webrtc.ICECandidateInit
			json.Unmarshal([]byte(data), &c)
			pc.AddICECandidate(c)
		}
	})
	ctx, cancel := context.WithTimeout(context.Background(), 5*time.Second)
	defer cancel()
	// The target speaks no libp2p on the connection, so Connect waits for identify until ctx ends.
	go offerer.transport.Connect(ctx, target.ID(), false)
	waitFor(t, "connection", 800*time.Millisecond, func() bool { return len(webrtcConns(offerer, target.ID())) == 1 })
}

// The addresses that a peer behind a NAT announces do not answer, and must not hold /webrtc back.
func TestPeerWithDeadAddresses(t *testing.T) {
	offerer, target := newTestNode(t), newTestNode(t)
	relayLink(t, offerer, target)
	for port := range 10 {
		dead := ma.StringCast(fmt.Sprintf("/ip4/192.0.2.1/tcp/%d", 1000+port))
		offerer.Peerstore().AddAddrs(target.ID(), []ma.Multiaddr{dead}, time.Hour)
	}
	ctx, cancel := context.WithTimeout(context.Background(), 800*time.Millisecond)
	defer cancel()
	if err := offerer.transport.Connect(ctx, target.ID(), false); err != nil {
		t.Fatal(err)
	}
}

// Each side gives back what it took when the other one gives up.
func TestAttemptThatFails(t *testing.T) {
	t.Run("no answer", func(t *testing.T) {
		offerer, target := newTestNode(t), newTestNode(t)
		relayLink(t, offerer, target)
		ended := make(chan error, 1)
		target.SetStreamHandler(SignalingProtocol, func(s network.Stream) {
			_, err := io.Copy(io.Discard, s)
			ended <- err
		})
		ctx, cancel := context.WithTimeout(context.Background(), 500*time.Millisecond)
		defer cancel()
		start := time.Now()
		if err := offerer.transport.Connect(ctx, target.ID(), false); err == nil {
			t.Fatal("connected with no answer")
		}
		if took := time.Since(start); took > 2*time.Second {
			t.Fatalf("gave up after %s", took)
		}
		if addrs := offerer.Peerstore().Addrs(target.ID()); slices.ContainsFunc(addrs, webrtcAddr.Equal) {
			t.Errorf("another dial of the peer would make an offer: it has %v", addrs)
		}
		select {
		case err := <-ended:
			if err == nil {
				t.Fatal("the answerer saw the stream close, want a reset")
			}
		case <-time.After(2 * time.Second):
			t.Fatal("the answerer still has the stream")
		}
		waitFor(t, "end of the attempt", 2*time.Second, func() bool { return openConns(offerer, target.ID()) == 1 })
	})

	t.Run("the offerer gives up", func(t *testing.T) {
		offerer, target := newTestNode(t), newTestNode(t)
		relayLink(t, offerer, target)
		ctx, cancel := context.WithTimeout(context.Background(), 10*time.Second)
		defer cancel()
		s, err := offerer.NewStream(network.WithAllowLimitedConn(ctx, "test"), target.ID(), SignalingProtocol)
		if err != nil {
			t.Fatal(err)
		}
		w, err := newWebRTCConnection(&network.NullScope{}, webrtc.Configuration{})
		if err != nil {
			t.Fatal(err)
		}
		defer w.PeerConnection.Close()
		// The offer has no candidates, so the target cannot connect.
		messages := signalingStream{r: pbio.NewDelimitedReader(s, maxSignalingMessage), w: pbio.NewDelimitedWriter(s)}
		if err := offer(w.PeerConnection, messages); err != nil {
			t.Fatal(err)
		}
		if n := openConns(target, offerer.ID()); n != 2 {
			t.Fatalf("%d connections during the attempt, want 2", n)
		}
		s.Reset()
		waitFor(t, "end of the attempt", 2*time.Second, func() bool { return openConns(target, offerer.ID()) == 1 })
	})

	t.Run("the answerer cannot answer", func(t *testing.T) {
		offerer, target := newTestNode(t), newTestNode(t)
		relayLink(t, offerer, target)
		target.config = webrtc.Configuration{ICEServers: []webrtc.ICEServer{{URLs: []string{"not a server"}}}}
		ctx, cancel := context.WithTimeout(context.Background(), 10*time.Second)
		defer cancel()
		start := time.Now()
		if err := offerer.transport.Connect(ctx, target.ID(), false); err == nil {
			t.Fatal("connected with no answer")
		}
		if took := time.Since(start); took > 2*time.Second {
			t.Fatalf("gave up after %s", took)
		}
	})

	t.Run("no connection to signal on", func(t *testing.T) {
		offerer, target := newTestNode(t), newTestNode(t)
		ctx, cancel := context.WithTimeout(context.Background(), 10*time.Second)
		defer cancel()
		start := time.Now()
		if err := offerer.transport.Connect(ctx, target.ID(), false); err == nil {
			t.Fatal("connected to a peer that nothing reaches")
		}
		if took := time.Since(start); took > time.Second {
			t.Fatalf("gave up after %s", took)
		}
	})
}

// testLog keeps the lines of the package.
var testLog lockedBuffer

func init() { gologshim.SetDefaultHandler(slog.NewTextHandler(&testLog, nil)) }

type lockedBuffer struct {
	mu  sync.Mutex
	buf bytes.Buffer
}

func (b *lockedBuffer) Write(p []byte) (int, error) {
	b.mu.Lock()
	defer b.mu.Unlock()
	return b.buf.Write(p)
}

func (b *lockedBuffer) String() string {
	b.mu.Lock()
	defer b.mu.Unlock()
	return b.buf.String()
}

// Which paths were tried, and how far each one went, is all there is to understand why an attempt failed.
func TestAttemptThatFailsLogsItsCandidatePairs(t *testing.T) {
	offerer, target := newTestNode(t), newTestNode(t)
	relayLink(t, offerer, target)
	w, err := newWebRTCConnection(&network.NullScope{}, webrtc.Configuration{})
	if err != nil {
		t.Fatal(err)
	}
	defer w.PeerConnection.Close()
	target.SetStreamHandler(SignalingProtocol, func(s network.Stream) {
		messages := signalingStream{r: pbio.NewDelimitedReader(s, maxSignalingMessage), w: pbio.NewDelimitedWriter(s)}
		if answer(w.PeerConnection, messages) == nil {
			messages.send(SignalingMessage_ICE_CANDIDATE,
				`{"candidate":"candidate:1 1 udp 2130706431 192.0.2.1 5000 typ host","sdpMid":"0","sdpMLineIndex":0}`)
		}
	})
	ctx, cancel := context.WithTimeout(context.Background(), time.Second)
	defer cancel()
	if err := offerer.transport.Connect(ctx, target.ID(), false); err == nil {
		t.Fatal("connected to an address that does not answer")
	}
	line := regexp.MustCompile(`no WebRTC connection.* peer=` + target.ID().String() +
		`.* error=".+" pairs=.*host [0-9a-f.:]+ -> host 192\.0\.2\.1:5000 in-progress`)
	waitFor(t, "line with the pairs", 2*time.Second, func() bool { return line.MatchString(testLog.String()) })
}

func TestDialRankerChangesOnlyTheBareWebRTC(t *testing.T) {
	inner := func(addrs []ma.Multiaddr) []network.AddrDelay {
		var ranked []network.AddrDelay
		for i, a := range addrs {
			ranked = append(ranked, network.AddrDelay{Addr: a, Delay: time.Duration(i+1) * time.Second})
		}
		return ranked
	}
	circuit := "/ip4/203.0.113.7/tcp/4001/p2p/12D3KooWGoN3kmx1sCCMkX31q4goWdv2HfCFMDCpxZAa1Harvkrb/p2p-circuit"
	var got []time.Duration
	for _, r := range DialRanker(inner)([]ma.Multiaddr{ma.StringCast(circuit), webrtcAddr, ma.StringCast(circuit + "/webrtc")}) {
		got = append(got, r.Delay)
	}
	if want := []time.Duration{time.Second, 0, 3 * time.Second}; !slices.Equal(got, want) {
		t.Errorf("delays %v, want %v", got, want)
	}
}

func TestAddrsFactory(t *testing.T) {
	const (
		direct  = "/ip4/203.0.113.7/tcp/4001"
		circuit = "/dns4/relay.test/tcp/443/tls/ws/p2p/12D3KooWGoN3kmx1sCCMkX31q4goWdv2HfCFMDCpxZAa1Harvkrb/p2p-circuit"
	)
	same := func(addrs []ma.Multiaddr) []ma.Multiaddr { return addrs }
	for _, tc := range []struct {
		name     string
		inner    func([]ma.Multiaddr) []ma.Multiaddr
		in, want []string
	}{
		{"a private node", same, []string{direct, "/webrtc", circuit}, []string{direct, circuit, circuit + "/webrtc"}},
		{"the answer to a hole punch", same, []string{direct, "/webrtc"}, []string{direct}},
		{"an inner factory that rewrites the circuit", func([]ma.Multiaddr) []ma.Multiaddr {
			return []ma.Multiaddr{ma.StringCast(direct)}
		}, []string{circuit}, []string{direct, circuit + "/webrtc"}},
	} {
		var in []ma.Multiaddr
		for _, a := range tc.in {
			in = append(in, ma.StringCast(a))
		}
		var got []string
		for _, a := range AddrsFactory(tc.inner)(in) {
			got = append(got, a.String())
		}
		if !slices.Equal(got, tc.want) {
			t.Errorf("%s: got %v, want %v", tc.name, got, tc.want)
		}
	}
}
