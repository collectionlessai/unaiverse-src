// Tests of the send of a Session frame: what it delivers and how long it may take.
package main

import (
	"context"
	"encoding/binary"
	"io"
	"net"
	"sync/atomic"
	"testing"
	"time"

	"github.com/libp2p/go-libp2p"
	"github.com/libp2p/go-libp2p/core/host"
	"github.com/libp2p/go-libp2p/core/network"
	"github.com/libp2p/go-libp2p/core/peer"
	"github.com/libp2p/go-libp2p/core/peerstore"
	libp2pproto "github.com/libp2p/go-libp2p/core/protocol"
	"github.com/libp2p/go-libp2p/core/test"
	basichost "github.com/libp2p/go-libp2p/p2p/host/basic"
	ma "github.com/multiformats/go-multiaddr"
	manet "github.com/multiformats/go-multiaddr/net"
)

// How far past SessionSendTimeout a send may return: the time the library takes to notice
// the deadline and unwind.
const sessionSendSlack = time.Second

func newLoopbackHost(t *testing.T) host.Host {
	t.Helper()
	h, err := libp2p.New(libp2p.ListenAddrStrings("/ip4/127.0.0.1/tcp/0"))
	if err != nil {
		t.Fatalf("host: %v", err)
	}
	t.Cleanup(func() { h.Close() })
	return h
}

// newSendingInstance returns an instance that can send Session frames from a host of its own
// (the size limit is package-level and normally set by InitializeLibrary).
func newSendingInstance(t *testing.T) *NodeInstance {
	t.Helper()
	prevMax := MaxMessageSize
	MaxMessageSize = 8 << 20
	t.Cleanup(func() { MaxMessageSize = prevMax })
	return &NodeInstance{
		host:          newLoopbackHost(t),
		ctx:           context.Background(),
		friendlyPeers: make(map[peer.ID]ExtendedPeerInfo),
	}
}

// timedSend runs sendSessionFrame and fails the test if it is still waiting well after
// the limit, so that a send with no bound fails here instead of hanging the suite.
func timedSend(t *testing.T, ni *NodeInstance, pid peer.ID, payload []byte) (time.Duration, error) {
	t.Helper()
	start := time.Now()
	done := make(chan error, 1)
	go func() { done <- sendSessionFrame(ni, pid, SessionControlProtocol, payload) }()
	select {
	case err := <-done:
		return time.Since(start), err
	case <-time.After(SessionSendTimeout + 5*sessionSendSlack):
		t.Fatalf("send still waiting %v after the limit of %v", 5*sessionSendSlack, SessionSendTimeout)
		return 0, nil
	}
}

func TestSessionSendDeliversOneFrame(t *testing.T) {
	ni := newSendingInstance(t)
	receiver := newLoopbackHost(t)
	received := make(chan []byte, 1)
	receiver.SetStreamHandler(SessionControlProtocol, func(s network.Stream) {
		defer s.Close()
		var length uint32
		if err := binary.Read(s, binary.BigEndian, &length); err != nil {
			return
		}
		frame := make([]byte, length)
		if _, err := io.ReadFull(s, frame); err == nil {
			received <- frame
		}
	})
	if err := ni.host.Connect(context.Background(), peer.AddrInfo{ID: receiver.ID(), Addrs: receiver.Addrs()}); err != nil {
		t.Fatalf("connect: %v", err)
	}

	if _, err := timedSend(t, ni, receiver.ID(), []byte("ping")); err != nil {
		t.Fatalf("send: %v", err)
	}
	select {
	case frame := <-received:
		if string(frame) != "ping" {
			t.Fatalf("received %q, want %q", frame, "ping")
		}
	case <-time.After(5 * time.Second):
		t.Fatal("the frame did not arrive")
	}
	if _, ok := ni.friendlyPeers[receiver.ID()]; !ok {
		t.Fatal("the receiver was not surfaced to the application pools")
	}
}

// With no connection to the peer the send has to dial first. A peer that accepts the TCP
// connection and then says nothing (a frozen process does exactly that: the kernel answers,
// the node does not) must cost the caller SessionSendTimeout and no more.
func TestSessionSendGivesUpOnAPeerThatDoesNotAnswer(t *testing.T) {
	ni := newSendingInstance(t)
	silent, err := net.Listen("tcp", "127.0.0.1:0")
	if err != nil {
		t.Fatalf("listen: %v", err)
	}
	t.Cleanup(func() { silent.Close() })
	go func() {
		for {
			conn, err := silent.Accept()
			if err != nil {
				return
			}
			t.Cleanup(func() { conn.Close() })
		}
	}()
	addr, err := manet.FromNetAddr(silent.Addr())
	if err != nil {
		t.Fatalf("address: %v", err)
	}
	pid := test.RandPeerIDFatal(t)
	ni.host.Peerstore().AddAddrs(pid, []ma.Multiaddr{addr}, peerstore.TempAddrTTL)

	elapsed, err := timedSend(t, ni, pid, []byte("ping"))
	if err == nil {
		t.Fatal("the send toward a silent peer succeeded")
	}
	if elapsed < SessionSendTimeout-sessionSendSlack || elapsed > SessionSendTimeout+sessionSendSlack {
		t.Fatalf("the send returned after %v, want about %v", elapsed, SessionSendTimeout)
	}
}

// With a connection in place the stream opens at once and the write is what can wait: a
// frame larger than the stream window, toward a peer that does not read it, blocks until
// the window opens. The write must share the budget of the send.
func TestSessionSendBoundsTheWrite(t *testing.T) {
	ni := newSendingInstance(t)
	receiver := newLoopbackHost(t)
	release := make(chan struct{})
	t.Cleanup(func() { close(release) })
	receiver.SetStreamHandler(SessionControlProtocol, func(s network.Stream) {
		<-release
		s.Reset()
	})
	if err := ni.host.Connect(context.Background(), peer.AddrInfo{ID: receiver.ID(), Addrs: receiver.Addrs()}); err != nil {
		t.Fatalf("connect: %v", err)
	}

	elapsed, err := timedSend(t, ni, receiver.ID(), make([]byte, 4<<20))
	if err == nil {
		t.Fatal("a frame nobody read was reported as sent")
	}
	if elapsed > SessionSendTimeout+sessionSendSlack {
		t.Fatalf("the send returned after %v, the limit is %v", elapsed, SessionSendTimeout)
	}
}

// A peer that took the connection and the stream, and then stops answering (a process frozen after its last frame)
// never answers the multistream proposal of the stream. The send must not wait for that answer: the caller gets the
// send back within its budget, and the stream is still given back to the resource manager once go-libp2p gives up the
// answer, after its negotiation timeout. The peer's protocols are known here, as they always are after identify, so
// the stream is negotiated lazily.
func TestSessionSendDoesNotWaitForAPeerThatNeverAnswersTheStream(t *testing.T) {
	for _, listen := range []string{"/ip4/127.0.0.1/udp/0/quic-v1", "/ip4/127.0.0.1/tcp/0"} {
		t.Run(listen, func(t *testing.T) {
			ni := newSendingInstance(t)
			sender, err := libp2p.New(libp2p.ListenAddrStrings(listen))
			if err != nil {
				t.Fatalf("host: %v", err)
			}
			t.Cleanup(func() { sender.Close() })
			ni.host = sender
			receiver, err := libp2p.New(libp2p.ListenAddrStrings(listen))
			if err != nil {
				t.Fatalf("host: %v", err)
			}
			t.Cleanup(func() { receiver.Close() })
			receiver.SetStreamHandler(SessionControlProtocol, func(s network.Stream) { s.Close() })
			if err := sender.Connect(context.Background(), peer.AddrInfo{ID: receiver.ID(), Addrs: receiver.Addrs()}); err != nil {
				t.Fatalf("connect: %v", err)
			}
			deadline := time.Now().Add(5 * time.Second)
			for {
				supported, _ := sender.Peerstore().SupportsProtocols(receiver.ID(), SessionControlProtocol)
				if len(supported) > 0 {
					break
				}
				if time.Now().After(deadline) {
					t.Fatal("identify did not tell the sender the receiver's protocols")
				}
				time.Sleep(20 * time.Millisecond)
			}

			// From now on the receiver takes every stream and says nothing on it.
			release := make(chan struct{})
			t.Cleanup(func() { close(release) })
			receiver.Network().SetStreamHandler(func(s network.Stream) {
				<-release
				s.Reset()
			})

			elapsed, err := timedSend(t, ni, receiver.ID(), []byte("ping"))
			if err != nil {
				t.Fatalf("send: %v", err)
			}
			if elapsed > sessionSendSlack {
				t.Fatalf("the send returned after %v: it waited for the peer's answer", elapsed)
			}
			_, out := openStreamsTo(t, sender, receiver.ID())
			for end := time.Now().Add(basichost.DefaultNegotiationTimeout + sessionSendSlack); out > 0 && time.Now().Before(end); {
				time.Sleep(50 * time.Millisecond)
				_, out = openStreamsTo(t, sender, receiver.ID())
			}
			if out > 0 {
				t.Fatalf("%d outbound streams still counted after go-libp2p's negotiation timeout", out)
			}
		})
	}
}

// frozenLink forwards the TCP connections it accepts to a target until it is frozen. From then
// on whatever arrives on either side is dropped and nothing is closed: the path died under the
// connection, and neither end hears of it.
type frozenLink struct {
	addr   ma.Multiaddr
	frozen atomic.Bool
}

func newFrozenLink(t *testing.T, target net.Addr) *frozenLink {
	t.Helper()
	ln, err := net.Listen("tcp", "127.0.0.1:0")
	if err != nil {
		t.Fatalf("listen: %v", err)
	}
	t.Cleanup(func() { ln.Close() })
	addr, err := manet.FromNetAddr(ln.Addr())
	if err != nil {
		t.Fatalf("address: %v", err)
	}
	link := &frozenLink{addr: addr}
	go func() {
		for {
			in, err := ln.Accept()
			if err != nil {
				return
			}
			out, err := net.Dial("tcp", target.String())
			if err != nil {
				in.Close()
				continue
			}
			t.Cleanup(func() { in.Close(); out.Close() })
			go link.forward(in, out)
			go link.forward(out, in)
		}
	}()
	return link
}

// forward copies from src to dst while the link is not frozen. When src ends, dst is left
// open: a close does not get through a dead path either.
func (l *frozenLink) forward(src, dst net.Conn) {
	buf := make([]byte, 32<<10)
	for {
		n, err := src.Read(buf)
		if err != nil {
			return
		}
		if !l.frozen.Load() {
			_, _ = dst.Write(buf[:n])
		}
	}
}

// A peer with a direct connection and a relay circuit to the node loses the path of the direct
// one. It gives that connection up and speaks on the circuit, while the node still holds the
// direct one as open, as go-libp2p holds a WebRTC-Direct connection for about 50 s after its
// address vanished. The node's answer must go on the circuit, where the peer spoke, and not on
// the direct connection that go-libp2p prefers.
func TestSessionFrameGoesOnTheConnectionThePeerLastSpokeOn(t *testing.T) {
	prevMax, prevQueueLen := MaxMessageSize, maxChannelQueueLen
	MaxMessageSize, maxChannelQueueLen = 8<<20, 64
	t.Cleanup(func() { MaxMessageSize, maxChannelQueueLen = prevMax, prevQueueLen })
	node, other := newChatNode(t), newChatNode(t)
	relayedLink(t, newChatRelay(t, true), other.host, node.host)

	nodeAddr, err := manet.ToNetAddr(node.host.Addrs()[0])
	if err != nil {
		t.Fatalf("address: %v", err)
	}
	link := newFrozenLink(t, nodeAddr)
	other.host.Peerstore().ClearAddrs(node.host.ID())
	other.host.Peerstore().AddAddr(node.host.ID(), link.addr, time.Hour)
	ctx, cancel := context.WithTimeout(context.Background(), 10*time.Second)
	defer cancel()
	direct, err := other.host.Network().DialPeer(network.WithForceDirectDial(ctx, "test"), node.host.ID())
	if err != nil {
		t.Fatalf("direct connection: %v", err)
	}
	if !direct.RemoteMultiaddr().Equal(link.addr) {
		t.Fatalf("the direct connection goes to %s, not through the link", direct.RemoteMultiaddr())
	}
	waitUntil(t, "the direct connection on the node", func() bool {
		return bestConnRank(node, other.host.ID()) == connRankDirect
	})

	link.frozen.Store(true)
	// As a browser does when the ICE of a WebRTC-Direct connection goes disconnected.
	direct.Close()
	if err := sendSessionFrame(other, node.host.ID(), SessionControlProtocol, []byte("resume")); err != nil {
		t.Fatalf("send of the peer: %v", err)
	}
	waitQueued(t, node, SessionControlProtocol, "resume")

	if err := sendSessionFrame(node, other.host.ID(), SessionControlProtocol, []byte("answer")); err != nil {
		t.Fatalf("send of the node: %v", err)
	}
	waitQueued(t, other, SessionControlProtocol, "answer")
}

// Two nodes that follow each other's last connection would stay on the circuit their Session
// began on. A direct connection that opens next to it, as hole punching gives, takes the frames.
func TestSessionFramesMoveToADirectConnectionThatOpensAfterACircuit(t *testing.T) {
	prevMax, prevQueueLen := MaxMessageSize, maxChannelQueueLen
	MaxMessageSize, maxChannelQueueLen = 8<<20, 64
	t.Cleanup(func() { MaxMessageSize, maxChannelQueueLen = prevMax, prevQueueLen })
	a, b := newChatNode(t), newChatNode(t)
	// The rank of the connection the last Session frame of each node arrived on.
	arrivedOn := map[*NodeInstance]*atomic.Int64{a: {}, b: {}}
	for ni, rank := range arrivedOn {
		// The connection notifiers of a node, as newSlotMember sets them.
		ni.disconnectionTimers = make(map[peer.ID]context.CancelFunc)
		ni.webrtcConnections = make(map[peer.ID]*WebRTCConn)
		setupNotifiers(ni)
		ni.host.SetStreamHandler(libp2pproto.ID(SessionControlProtocol), func(s network.Stream) {
			rank.Store(int64(connRank(s.Conn())))
			handleSessionStream(ni, s, SessionControlProtocol)
		})
	}
	send := func(from, to *NodeInstance, text string, want int, queued ...string) {
		t.Helper()
		if err := sendSessionFrame(from, to.host.ID(), SessionControlProtocol, []byte(text)); err != nil {
			t.Fatalf("send of %s: %v", text, err)
		}
		waitQueued(t, to, SessionControlProtocol, queued...)
		if got := int(arrivedOn[to].Load()); got != want {
			t.Fatalf("%s arrived on a %s connection, want %s", text, connRankName(got), connRankName(want))
		}
	}

	relayedLink(t, newChatRelay(t, true), a.host, b.host)
	send(a, b, "hello", connRankLimited, "hello")
	send(b, a, "answer", connRankLimited, "answer")
	directLink(t, a.host, b.host)
	send(a, b, "ping", connRankDirect, "hello", "ping")
	send(b, a, "pong", connRankDirect, "answer", "pong")
}
