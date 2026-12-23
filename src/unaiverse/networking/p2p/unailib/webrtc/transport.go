package libp2pwebrtc

import (
	"context"
	"fmt"
	"net"
	"slices"
	"sync"
	"time"

	"github.com/libp2p/go-libp2p/core/host"
	"github.com/libp2p/go-libp2p/core/network"
	"github.com/libp2p/go-libp2p/core/peer"
	tpt "github.com/libp2p/go-libp2p/core/transport"
	ma "github.com/multiformats/go-multiaddr"
	"github.com/pion/webrtc/v4"
)

// webrtcAddr is the only address the transport takes. The swarm gives <relay>/p2p-circuit/webrtc, the address that a
// browser dials, to the transport of the circuits.
var webrtcAddr = ma.StringCast("/webrtc")

// answerTimeout bounds the answer to an offer. The offerer has its own bound, and resets the stream when it gives up.
const answerTimeout = 30 * time.Second

// Transport makes a direct connection to a peer that is reached through a relay, with the signalling on the relayed
// connection (webrtc/webrtc.md of the libp2p specs).
type Transport struct {
	host      host.Host
	iceConfig func(turn bool) webrtc.Configuration
	turn      sync.Map // the peers that Connect is dialling with the TURN servers
	listener  *listener
}

var _ tpt.Transport = &Transport{}

// New adds the transport to h. It must come before the first connection of h, whose identify tells the peer which
// protocols we speak. iceConfig gives the ICE servers of an attempt, with the TURN ones among them or not.
func New(h host.Host, iceConfig func(turn bool) webrtc.Configuration) (*Transport, error) {
	t := &Transport{
		host:      h,
		iceConfig: iceConfig,
		listener:  &listener{accepted: make(chan tpt.CapableConn), closed: make(chan struct{})},
	}
	if err := h.Network().(tpt.TransportNetwork).AddTransport(t); err != nil {
		return nil, err
	}
	if err := h.Network().Listen(webrtcAddr); err != nil {
		return nil, err
	}
	h.SetStreamHandler(SignalingProtocol, t.handleOffer)
	return t, nil
}

// Connect makes one attempt at a direct connection to p, which must be connected already. Only our side of the attempt
// knows of turn: the signalling has no word for it.
func (t *Transport) Connect(ctx context.Context, p peer.ID, turn bool) error {
	if turn {
		t.turn.Store(p, true)
		defer t.turn.Delete(p)
	}
	// The host leaves the address in the peerstore, where a hole punch would find it and make an offer of its own.
	defer t.host.Peerstore().SetAddr(p, webrtcAddr, 0)
	// Without ForceDirectDial the relayed connection would be enough for the host.
	ctx = network.WithForceDirectDial(ctx, "webrtc")
	return t.host.Connect(ctx, peer.AddrInfo{ID: p, Addrs: []ma.Multiaddr{webrtcAddr}})
}

// DialRanker is the dial ranker that a host with this transport needs, around the one it would have. It dials /webrtc at
// once and leaves the other addresses to inner. The default ranker dials /webrtc a second after the last of the others.
// Those of a peer behind a NAT do not answer, and with eight of them the swarm, which dials eight addresses of a peer at
// a time, does not come to /webrtc before they time out.
func DialRanker(inner network.DialRanker) network.DialRanker {
	return func(addrs []ma.Multiaddr) []network.AddrDelay {
		ranked := inner(addrs)
		for i := range ranked {
			if ranked[i].Addr.Equal(webrtcAddr) {
				ranked[i].Delay = 0
			}
		}
		return ranked
	}
}

// AddrsFactory is the address factory that a host with this transport needs, around the one it would have. It announces
// the circuits also in the form that a browser dials, and leaves out the bare /webrtc of our listener.
//
// It must work on the addresses it is given and on no other: go-libp2p also passes it the direct addresses alone, to
// answer a hole punch, and a circuit added there would be dialled as one of them.
func AddrsFactory(inner func([]ma.Multiaddr) []ma.Multiaddr) func([]ma.Multiaddr) []ma.Multiaddr {
	return func(addrs []ma.Multiaddr) []ma.Multiaddr {
		announced := slices.DeleteFunc(slices.Clone(inner(addrs)), webrtcAddr.Equal)
		// The circuits come from addrs, because inner may rewrite them.
		return append(announced, CircuitAddrs(addrs)...)
	}
}

// CircuitAddrs gives the /webrtc form of the circuits among addrs, the one that a browser dials.
//
// Every circuit gets it for now, although a browser reaches only the relays on secure WebSocket. Which circuits should
// have it is up to the work on the infrastructure (collectionlessai/unaiverse-dev#75). Until then the forms make the
// list of a node longer, and the root server takes at most 10,000 characters of it (the column peer.maddresses).
func CircuitAddrs(addrs []ma.Multiaddr) []ma.Multiaddr {
	var circuits []ma.Multiaddr
	for _, a := range addrs {
		if _, err := a.ValueForProtocol(ma.P_CIRCUIT); err == nil {
			circuits = append(circuits, a.Encapsulate(webrtcAddr))
		}
	}
	return circuits
}

func (t *Transport) Protocols() []int            { return []int{ma.P_WEBRTC} }
func (t *Transport) Proxy() bool                 { return false }
func (t *Transport) CanDial(a ma.Multiaddr) bool { return a.Equal(webrtcAddr) }

// Dial makes the offer. The swarm calls it, for Connect or for any other dial of /webrtc.
func (t *Transport) Dial(ctx context.Context, _ ma.Multiaddr, p peer.ID) (tpt.CapableConn, error) {
	// Without NoDial the host would wait for the dial of p in progress, which is this one.
	sctx := network.WithNoDial(network.WithAllowLimitedConn(ctx, "webrtc signalling"), "webrtc signalling")
	s, err := t.host.NewStream(sctx, p, SignalingProtocol)
	if err != nil {
		return nil, fmt.Errorf("could not open the signalling stream: %w", err)
	}
	_, turn := t.turn.Load(p)
	return t.upgrade(ctx, s, network.DirOutbound, t.iceConfig(turn))
}

func (t *Transport) Listen(a ma.Multiaddr) (tpt.Listener, error) {
	if !a.Equal(webrtcAddr) {
		return nil, fmt.Errorf("cannot listen on %s", a)
	}
	return t.listener, nil
}

func (t *Transport) handleOffer(s network.Stream) {
	ctx, cancel := context.WithTimeout(context.Background(), answerTimeout)
	defer cancel()
	c, err := t.upgrade(ctx, s, network.DirInbound, t.iceConfig(false))
	if err != nil {
		log.Debug("the offer of a peer gave no connection", "peer", s.Conn().RemotePeer(), "error", err.Error())
		return
	}
	select {
	case t.listener.accepted <- c:
	case <-t.listener.closed:
		c.Close()
	}
}

// upgrade makes a WebRTC connection to the peer at the other end of s. The peer has no other proof of who it is than
// the connection that carries s: there is no handshake of libp2p on the new one.
func (t *Transport) upgrade(ctx context.Context, s network.Stream, dir network.Direction, config webrtc.Configuration) (_ tpt.CapableConn, err error) {
	// The reads and the writes on s do not follow ctx.
	stop := context.AfterFunc(ctx, func() { s.Reset() })
	defer stop()
	defer func() {
		if err != nil {
			s.Reset()
		}
	}()

	remote := s.Conn().RemotePeer()
	scope, err := t.host.Network().ResourceManager().OpenConnection(dir, false, webrtcAddr)
	if err != nil {
		return nil, err
	}
	defer func() {
		if err != nil {
			scope.Done()
		}
	}()
	if err := scope.SetPeer(remote); err != nil {
		return nil, err
	}
	w, err := newWebRTCConnection(scope, config)
	if err != nil {
		return nil, err
	}
	pc := w.PeerConnection
	defer func() {
		if err != nil {
			pc.Close()
		}
	}()

	if err := signal(ctx, s, pc, dir == network.DirOutbound); err != nil {
		if ctx.Err() != nil {
			err = ctx.Err() // the error of s is only our own reset
		}
		log.Info("no WebRTC connection", "peer", remote, "direction", dir.String(), "error", err.Error(), "pairs", candidatePairs(pc))
		return nil, fmt.Errorf("signalling: %w", err)
	}

	pair, err := pc.SCTP().Transport().ICETransport().GetSelectedCandidatePair()
	if err != nil {
		return nil, err
	}
	if pair == nil {
		return nil, errConnClosed
	}
	localAddr, err := candidateAddr(pair.Local)
	if err != nil {
		return nil, err
	}
	remoteAddr, err := candidateAddr(pair.Remote)
	if err != nil {
		return nil, err
	}
	c, err := newConnection(pc, t, scope, t.host.ID(), localAddr, remote, s.Conn().RemotePublicKey(), remoteAddr,
		w.IncomingDataChannels, w.PeerConnectionClosedCh)
	if err != nil {
		return nil, err
	}
	log.Info("new WebRTC connection", "peer", remote, "direction", dir.String(), "pair", pair.String())
	return c, nil
}

// candidatePairs describes the paths that pc has tried, with the state of each.
func candidatePairs(pc *webrtc.PeerConnection) []string {
	stats := pc.GetStats()
	candidate := func(id string) string {
		c, _ := stats[id].(webrtc.ICECandidateStats)
		return fmt.Sprintf("%s %s:%d", c.CandidateType, c.IP, c.Port)
	}
	var pairs []string
	for _, s := range stats {
		if pair, ok := s.(webrtc.ICECandidatePairStats); ok {
			pairs = append(pairs, fmt.Sprintf("%s -> %s %s", candidate(pair.LocalCandidateID),
				candidate(pair.RemoteCandidateID), pair.State))
		}
	}
	return pairs
}

// candidateAddr gives the address of one end of the connection. A /p2p-circuit in it would make the connection a
// relayed one for whoever reads the string.
func candidateAddr(c *webrtc.ICECandidate) (ma.Multiaddr, error) {
	protocol := "dns" // a browser may give its host as an mDNS name
	if ip := net.ParseIP(c.Address); ip.To4() != nil {
		protocol = "ip4"
	} else if ip != nil {
		protocol = "ip6"
	}
	return ma.NewMultiaddr(fmt.Sprintf("/%s/%s/udp/%d/webrtc", protocol, c.Address, c.Port))
}

// listener hands to the swarm the connections made by answering.
type listener struct {
	accepted  chan tpt.CapableConn
	closed    chan struct{}
	closeOnce sync.Once
}

func (l *listener) Accept() (tpt.CapableConn, error) {
	select {
	case c := <-l.accepted:
		return c, nil
	case <-l.closed:
		return nil, tpt.ErrListenerClosed
	}
}

func (l *listener) Close() error {
	l.closeOnce.Do(func() { close(l.closed) })
	return nil
}

func (l *listener) Addr() net.Addr          { return &net.UDPAddr{} }
func (l *listener) Multiaddr() ma.Multiaddr { return webrtcAddr }
