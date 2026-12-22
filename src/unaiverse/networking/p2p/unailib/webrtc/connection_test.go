package libp2pwebrtc

import (
	"bytes"
	"context"
	"errors"
	"io"
	"os"
	"testing"
	"time"

	"github.com/libp2p/go-libp2p/core/network"
	"github.com/libp2p/go-libp2p/core/peer"
	"github.com/libp2p/go-libp2p/p2p/transport/webrtc/pb"
	"github.com/pion/webrtc/v4"
	"google.golang.org/protobuf/encoding/protowire"
	"google.golang.org/protobuf/proto"
)

func newTestConnection(t *testing.T, local, remote peer.ID) *connection {
	t.Helper()
	scope := &network.NullScope{}
	w, err := newWebRTCConnection(scope, webrtc.Configuration{})
	if err != nil {
		t.Fatal(err)
	}
	c, err := newConnection(w.PeerConnection, nil, scope, local, nil, remote, nil, nil, w.IncomingDataChannels,
		w.PeerConnectionClosedCh)
	if err != nil {
		t.Fatal(err)
	}
	t.Cleanup(func() { c.Close() })
	return c
}

// connect brings the two connections up as the signalling does: the offerer opens "init" and makes the offer.
func connect(t *testing.T, offerer, answerer *connection) {
	t.Helper()
	send := func(from, to *connection, sdp webrtc.SessionDescription, err error) {
		t.Helper()
		if err != nil {
			t.Fatal(err)
		}
		gathered := webrtc.GatheringCompletePromise(from.pc)
		if err := from.pc.SetLocalDescription(sdp); err != nil {
			t.Fatal(err)
		}
		<-gathered
		if err := to.pc.SetRemoteDescription(*from.pc.LocalDescription()); err != nil {
			t.Fatal(err)
		}
	}
	if _, err := offerer.pc.CreateDataChannel("init", nil); err != nil {
		t.Fatal(err)
	}
	offer, err := offerer.pc.CreateOffer(nil)
	send(offerer, answerer, offer, err)
	answer, err := answerer.pc.CreateAnswer(nil)
	send(answerer, offerer, answer, err)
}

func openStream(t *testing.T, from, to *connection) (*stream, *stream) {
	t.Helper()
	ctx, cancel := context.WithTimeout(context.Background(), 10*time.Second)
	defer cancel()
	out, err := from.OpenStream(ctx)
	if err != nil {
		t.Fatal(err)
	}
	return out.(*stream), acceptStream(t, to)
}

func acceptStream(t *testing.T, c *connection) *stream {
	t.Helper()
	accepted := make(chan network.MuxedStream, 1)
	go func() {
		if s, err := c.AcceptStream(); err == nil {
			accepted <- s
		}
	}()
	select {
	case s := <-accepted:
		return s.(*stream)
	case <-time.After(10 * time.Second):
		t.Fatal("no stream to accept")
		return nil
	}
}

// The answerer may open a stream before the association is up, when the channel has no ID yet. The "init" channel of
// the offerer comes first, and must not be accepted as a stream.
func TestStreamsOfAConnection(t *testing.T) {
	offerer, answerer := newTestConnection(t, "offerer", "answerer"), newTestConnection(t, "answerer", "offerer")

	early := make(chan error, 1)
	go func() {
		s, err := answerer.OpenStream(context.Background())
		if err == nil {
			_, err = s.Write([]byte("early"))
		}
		early <- err
	}()
	connect(t, offerer, answerer)
	if err := <-early; err != nil {
		t.Fatal(err)
	}
	got := make([]byte, 5)
	if _, err := io.ReadFull(acceptStream(t, offerer), got); err != nil || string(got) != "early" {
		t.Fatalf("got %q, %v", got, err)
	}

	out, in := openStream(t, offerer, answerer)
	if out.id != in.id {
		t.Fatalf("accepted channel %d, the stream opened is on %d", in.id, out.id)
	}
	if name := offerer.ConnState().Transport; name != "webrtc" {
		t.Fatalf("transport %q", name)
	}
}

// A length and its body are two SCTP messages. A deadline between them must leave the stream in step: the body is read,
// and so are the FIN and the FIN_ACK after it.
func TestDeadlineBetweenLengthAndBody(t *testing.T) {
	offerer, answerer := newTestConnection(t, "offerer", "answerer"), newTestConnection(t, "answerer", "offerer")
	connect(t, offerer, answerer)
	out, in := openStream(t, offerer, answerer)

	body, err := proto.Marshal(&pb.Message{Message: []byte("hello")})
	if err != nil {
		t.Fatal(err)
	}
	if _, err := out.dataChannel.Write(protowire.AppendVarint(nil, uint64(len(body)))); err != nil {
		t.Fatal(err)
	}
	in.SetReadDeadline(time.Now().Add(300 * time.Millisecond))
	if _, err := in.Read(make([]byte, 10)); !errors.Is(err, os.ErrDeadlineExceeded) {
		t.Fatalf("read before the body: %v", err)
	}

	in.SetReadDeadline(time.Now().Add(10 * time.Second))
	if _, err := out.dataChannel.Write(body); err != nil {
		t.Fatal(err)
	}
	if err := out.CloseWrite(); err != nil {
		t.Fatal(err)
	}
	if got, err := io.ReadAll(in); err != nil || string(got) != "hello" {
		t.Fatalf("got %q, %v", got, err)
	}

	// The writer sees the FIN_ACK
	out.SetReadDeadline(time.Now().Add(10 * time.Second))
	if err := in.CloseWrite(); err != nil {
		t.Fatal(err)
	}
	if _, err := io.ReadAll(out); err != nil {
		t.Fatal(err)
	}
	out.mx.Lock()
	defer out.mx.Unlock()
	if out.sendState != sendStateDataReceived {
		t.Fatalf("the FIN was not acknowledged: send state %d", out.sendState)
	}
}

// The reader asks the data channel for 4096 bytes at a time, and pion refuses to give a part of a longer SCTP message:
// a full message passes because its body is read straight into a buffer of its size.
func TestMessagesLargerThanTheReadBuffer(t *testing.T) {
	offerer, answerer := newTestConnection(t, "offerer", "answerer"), newTestConnection(t, "answerer", "offerer")
	connect(t, offerer, answerer)
	out, in := openStream(t, offerer, answerer)

	sent := bytes.Repeat([]byte("unaiverse"), 10_000)
	written := make(chan error, 1)
	go func() {
		_, err := out.Write(sent)
		written <- errors.Join(err, out.CloseWrite())
	}()
	in.SetReadDeadline(time.Now().Add(10 * time.Second))
	got, err := io.ReadAll(in)
	if err != nil {
		t.Fatal(err)
	}
	if err := <-written; err != nil {
		t.Fatal(err)
	}
	if !bytes.Equal(got, sent) {
		t.Fatalf("got %d bytes, sent %d", len(got), len(sent))
	}
}
