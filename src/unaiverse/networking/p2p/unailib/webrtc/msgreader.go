package libp2pwebrtc

import (
	"bufio"
	"encoding/binary"
	"io"

	"github.com/libp2p/go-msgio/pbio"
	"google.golang.org/protobuf/proto"
)

// messageReader reads the length-prefixed messages of a stream, like the delimited reader of pbio, and keeps its place
// when a read fails: the next ReadMsg goes on from there.
//
// The stream code stops its reads with deadlines, and a deadline of pion/sctp can fire after a later one replaced it.
// A length and its body arrive as two SCTP messages, so an error can fall between them. The reader of pbio then takes
// the body for a length, never sees the FIN or the FIN_ACK that follow, and the close of the stream times out.
type messageReader struct {
	r      *bufio.Reader
	prefix []byte // the bytes of the length read so far
	body   []byte // the message being read, nil until its length is known
	have   int    // how many bytes of body have arrived
}

var _ pbio.Reader = &messageReader{}

func newMessageReader(r io.Reader) *messageReader {
	return &messageReader{r: bufio.NewReader(r)}
}

func (m *messageReader) ReadMsg(msg proto.Message) error {
	for m.body == nil {
		b, err := m.r.ReadByte()
		if err != nil {
			return err
		}
		m.prefix = append(m.prefix, b)
		size, n := binary.Uvarint(m.prefix) // n is 0 while the length is not complete, negative if it overflows
		if n < 0 || size > maxReceiveMessageSize {
			return io.ErrShortBuffer
		}
		if n > 0 {
			m.prefix = m.prefix[:0]
			m.body = make([]byte, size)
		}
	}
	n, err := io.ReadFull(m.r, m.body[m.have:])
	m.have += n
	if err != nil {
		return err
	}
	body := m.body
	m.body, m.have = nil, 0
	return proto.Unmarshal(body, msg)
}
