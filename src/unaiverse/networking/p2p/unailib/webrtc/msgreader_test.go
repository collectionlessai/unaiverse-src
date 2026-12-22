package libp2pwebrtc

import (
	"bytes"
	"errors"
	"io"
	"os"
	"testing"

	"github.com/libp2p/go-libp2p/p2p/transport/webrtc/pb"
	"github.com/libp2p/go-msgio/pbio"
	"google.golang.org/protobuf/proto"
)

// interruptedReader gives one byte per read, and a deadline error before each of them.
type interruptedReader struct {
	data  []byte
	ready bool
}

func (r *interruptedReader) Read(b []byte) (int, error) {
	r.ready = !r.ready
	if r.ready {
		return 0, os.ErrDeadlineExceeded
	}
	n := copy(b, r.data[:1])
	r.data = r.data[n:]
	return n, nil
}

func TestReaderKeepsItsPlaceAcrossDeadlines(t *testing.T) {
	sent := []*pb.Message{
		{Message: bytes.Repeat([]byte{7}, 300)}, // its length takes two bytes
		{},
		{Flag: pb.Message_FIN.Enum()},
	}
	var data bytes.Buffer
	writer := pbio.NewDelimitedWriter(&data)
	for _, msg := range sent {
		if err := writer.WriteMsg(msg); err != nil {
			t.Fatal(err)
		}
	}

	reader := newMessageReader(&interruptedReader{data: data.Bytes()})
	for i, want := range sent {
		var got pb.Message
		err := reader.ReadMsg(&got)
		for errors.Is(err, os.ErrDeadlineExceeded) {
			err = reader.ReadMsg(&got)
		}
		if err != nil {
			t.Fatalf("message %d: %v", i, err)
		}
		if !proto.Equal(&got, want) {
			t.Fatalf("message %d: got %v, want %v", i, &got, want)
		}
	}
}

func TestReaderRefusesAMessageOverTheLimit(t *testing.T) {
	for name, length := range map[string][]byte{
		"too large": {0xff, 0xff, 0x7f},
		"overflow":  bytes.Repeat([]byte{0xff}, 11),
	} {
		err := newMessageReader(bytes.NewReader(length)).ReadMsg(&pb.Message{})
		if !errors.Is(err, io.ErrShortBuffer) {
			t.Errorf("%s: got %v", name, err)
		}
	}
}
