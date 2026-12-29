package libp2pwebrtc

import (
	"context"
	"encoding/json"
	"fmt"
	"io"

	"github.com/libp2p/go-libp2p/core/network"
	"github.com/libp2p/go-msgio/pbio"
	"github.com/pion/webrtc/v4"
)

//go:generate protoc --go_out=. --go_opt=paths=source_relative signaling.proto

// SignalingProtocol is announced by the peers that can answer an offer.
const SignalingProtocol = "/webrtc-signaling/0.0.1"

// maxSignalingMessage bounds what a peer can make us allocate. An SDP is a few KiB.
const maxSignalingMessage = 64 << 10

// signalingStream carries the messages of one exchange.
type signalingStream struct {
	r pbio.Reader
	w pbio.Writer
}

// send writes the type even when it is 0: js-libp2p does not take a message with no type for an offer.
func (s signalingStream) send(kind SignalingMessage_Type, data string) error {
	return s.w.WriteMsg(&SignalingMessage{Type: &kind, Data: &data})
}

func (s signalingStream) receive(kind SignalingMessage_Type) (string, error) {
	var msg SignalingMessage
	if err := s.r.ReadMsg(&msg); err != nil {
		return "", err
	}
	if msg.GetType() != kind {
		return "", fmt.Errorf("got a signalling message %s, want %s", msg.GetType(), kind)
	}
	return msg.GetData(), nil
}

// signal brings pc up with the messages exchanged on s, then closes s. Their order is the one of @libp2p/webrtc 7.0.6
// (initiate-connection.ts and signaling-stream-handler.ts in src/private-to-private).
func signal(ctx context.Context, s network.Stream, pc *webrtc.PeerConnection, offers bool) error {
	messages := signalingStream{r: pbio.NewDelimitedReader(s, maxSignalingMessage), w: pbio.NewDelimitedWriter(s)}

	// Only the first outcome counts.
	outcome := make(chan error, 1)
	finish := func(err error) {
		select {
		case outcome <- err:
		default:
		}
	}
	pc.OnConnectionStateChange(func(state webrtc.PeerConnectionState) {
		switch state {
		case webrtc.PeerConnectionStateConnected:
			finish(nil)
		case webrtc.PeerConnectionStateFailed, webrtc.PeerConnectionStateClosed:
			finish(fmt.Errorf("the peer connection is %s", state))
		}
	})
	pc.OnICECandidate(func(c *webrtc.ICECandidate) {
		if c == nil {
			return // the end of the gathering, which js-libp2p does not send either
		}
		data, _ := json.Marshal(c.ToJSON())
		if err := messages.send(SignalingMessage_ICE_CANDIDATE, string(data)); err != nil {
			log.Debug("could not send an ICE candidate", "error", err.Error())
		}
	})

	var err error
	if offers {
		err = offer(pc, messages)
	} else {
		err = answer(pc, messages)
	}
	if err != nil {
		return err
	}

	go func() {
		for {
			data, err := messages.receive(SignalingMessage_ICE_CANDIDATE)
			if err == io.EOF {
				return // the peer is connected, which may be a moment before we are
			}
			if err != nil {
				finish(err)
				return
			}
			// null and the empty string say that the candidates are over.
			var c webrtc.ICECandidateInit
			if json.Unmarshal([]byte(data), &c) != nil || c.Candidate == "" {
				continue
			}
			if err := pc.AddICECandidate(c); err != nil {
				log.Debug("could not add an ICE candidate", "candidate", c.Candidate, "error", err.Error())
			}
		}
	}()

	select {
	case err := <-outcome:
		if err != nil {
			return err
		}
	case <-ctx.Done():
		return ctx.Err()
	}
	s.Close()
	return nil
}

// offer and answer send their description before SetLocalDescription, which starts the gathering: the peer must get it
// before any candidate.
func offer(pc *webrtc.PeerConnection, messages signalingStream) error {
	// Without a channel the offer has no data section.
	channel, err := pc.CreateDataChannel("init", nil)
	if err != nil {
		return err
	}
	channel.OnOpen(func() { channel.Close() })
	sdp, err := pc.CreateOffer(nil)
	if err != nil {
		return err
	}
	if err := messages.send(SignalingMessage_SDP_OFFER, sdp.SDP); err != nil {
		return err
	}
	if err := pc.SetLocalDescription(sdp); err != nil {
		return err
	}
	remote, err := messages.receive(SignalingMessage_SDP_ANSWER)
	if err != nil {
		return err
	}
	return pc.SetRemoteDescription(webrtc.SessionDescription{Type: webrtc.SDPTypeAnswer, SDP: remote})
}

func answer(pc *webrtc.PeerConnection, messages signalingStream) error {
	remote, err := messages.receive(SignalingMessage_SDP_OFFER)
	if err != nil {
		return err
	}
	if err := pc.SetRemoteDescription(webrtc.SessionDescription{Type: webrtc.SDPTypeOffer, SDP: remote}); err != nil {
		return err
	}
	sdp, err := pc.CreateAnswer(nil)
	if err != nil {
		return err
	}
	if err := messages.send(SignalingMessage_SDP_ANSWER, sdp.SDP); err != nil {
		return err
	}
	return pc.SetLocalDescription(sdp)
}
