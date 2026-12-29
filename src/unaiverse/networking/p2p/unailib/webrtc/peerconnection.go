// Copied from github.com/libp2p/go-libp2p v0.52.0, p2p/transport/webrtc/transport.go
// (sctpReceiveBufferSize, webRTCConnection and newWebRTCConnection).
// Changed: no handshake channel, the "init" channel is not a stream, and the settings that the code of this
// package needs are made here.
//
// The MIT License (MIT)
//
// Copyright (c) 2014 Juan Batiz-Benet
//
// Permission is hereby granted, free of charge, to any person obtaining a copy
// of this software and associated documentation files (the "Software"), to deal
// in the Software without restriction, including without limitation the rights
// to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
// copies of the Software, and to permit persons to whom the Software is
// furnished to do so, subject to the following conditions:
//
// The above copyright notice and this permission notice shall be included in
// all copies or substantial portions of the Software.
//
// THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
// IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
// FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
// AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
// LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
// OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN
// THE SOFTWARE.

package libp2pwebrtc

import (
	"fmt"
	"time"

	"github.com/libp2p/go-libp2p/core/network"
	"github.com/libp2p/go-libp2p/p2p/transport/webrtc/pb"
	"github.com/libp2p/go-msgio"

	"github.com/pion/webrtc/v4"
	"google.golang.org/protobuf/proto"
)

// sctpReceiveBufferSize is the size of the buffer for incoming messages.
//
// This is enough space for enqueuing 10 full sized messages.
// Besides throughput, this only matters if an application is using multiple dependent
// streams, say streams 1 & 2. It reads from stream 1 only after receiving message from
// stream 2. A buffer of 10 messages should serve all such situations.
const sctpReceiveBufferSize = 10 * maxReceiveMessageSize

// A peer that went silent is given up after the first two of these together. Until then the swarm takes the connection
// for a good one.
const (
	disconnectedTimeout = 5 * time.Second
	failedTimeout       = 25 * time.Second
	keepAliveInterval   = 2 * time.Second
)

// webRTCConnection holds the webrtc.PeerConnection with the queue for incoming data channels created by the peer.
//
// When creating a webrtc.PeerConnection, It is important to set the OnDataChannel handler upfront
// before connecting with the peer. If the handler's set up after connecting with the peer, there's
// a small window of time where datachannels created by the peer may not surface to us and cause a
// memory leak.
type webRTCConnection struct {
	PeerConnection         *webrtc.PeerConnection
	IncomingDataChannels   chan dataChannel
	PeerConnectionClosedCh chan struct{}
}

// newWebRTCConnection reserves the receive buffer of the connection in its scope.
func newWebRTCConnection(scope network.ConnManagementScope, config webrtc.Configuration) (webRTCConnection, error) {
	if err := scope.ReserveMemory(sctpReceiveBufferSize, network.ReservationPriorityMedium); err != nil {
		return webRTCConnection{}, err
	}
	settings := webrtc.SettingEngine{LoggerFactory: pionLoggerFactory}
	settings.DetachDataChannels()
	settings.SetSCTPMaxReceiveBufferSize(sctpReceiveBufferSize)
	// A browser gives its host as an mDNS name, so its address is first seen in its packets (a peer-reflexive
	// candidate). pion would wait a second before it takes such a pair.
	settings.SetPrflxAcceptanceMinWait(0)
	settings.SetICETimeouts(disconnectedTimeout, failedTimeout, keepAliveInterval)
	api := webrtc.NewAPI(webrtc.WithSettingEngine(settings))
	pc, err := api.NewPeerConnection(config)
	if err != nil {
		return webRTCConnection{}, fmt.Errorf("failed to create peer connection: %w", err)
	}

	incomingDataChannels := make(chan dataChannel, maxAcceptQueueLen)
	pc.OnDataChannel(func(dc *webrtc.DataChannel) {
		// The side that offers opens "init" only to have a data section in its offer. It is closed here too, because
		// a js-libp2p that offers waits for its close.
		if dc.Label() == "init" {
			dc.OnOpen(func() { dc.Close() })
			return
		}
		dc.OnOpen(func() {
			rwc, err := dc.Detach()
			if err != nil {
				log.Warn("could not detach datachannel", "id", *dc.ID())
				return
			}
			select {
			case incomingDataChannels <- dataChannel{rwc, dc}:
			default:
				log.Warn("connection busy, rejecting stream")
				b, _ := proto.Marshal(&pb.Message{Flag: pb.Message_RESET.Enum()})
				w := msgio.NewWriter(rwc)
				w.WriteMsg(b)
				rwc.Close()
			}
		})
	})

	connectionClosedCh := make(chan struct{}, 1)
	pc.SCTP().OnClose(func(_ error) {
		// We only need one message. Closing a connection is a problem as pion might invoke the callback more than once.
		select {
		case connectionClosedCh <- struct{}{}:
		default:
		}
	})
	return webRTCConnection{
		PeerConnection:         pc,
		IncomingDataChannels:   incomingDataChannels,
		PeerConnectionClosedCh: connectionClosedCh,
	}, nil
}
