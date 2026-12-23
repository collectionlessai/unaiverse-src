// Here we define the C-exported functions that form the API of the P2P library.
package main

/*
#include <stdlib.h>
*/
import "C" // Enables CGo features, allowing Go to call C code and vice-versa.

import (
	"context"
	"crypto/tls"
	"encoding/binary"
	"encoding/json"
	"fmt"
	"log"
	"os"
	"path/filepath"
	"strings"
	"time"
	"unsafe"

	"github.com/caddyserver/certmagic"
	golog "github.com/ipfs/go-log/v2"
	p2pforge "github.com/ipshipyard/p2p-forge/client"
	libp2p "github.com/libp2p/go-libp2p"
	pubsub "github.com/libp2p/go-libp2p-pubsub"
	"github.com/libp2p/go-libp2p/core/event"
	"github.com/libp2p/go-libp2p/core/network"
	"github.com/libp2p/go-libp2p/core/peer"
	"github.com/libp2p/go-libp2p/core/peerstore"
	"github.com/libp2p/go-libp2p/p2p/net/swarm"
	rc "github.com/libp2p/go-libp2p/p2p/protocol/circuitv2/relay"
	ping "github.com/libp2p/go-libp2p/p2p/protocol/ping"
	quic "github.com/libp2p/go-libp2p/p2p/transport/quic"
	"github.com/libp2p/go-libp2p/p2p/transport/tcp"
	webrtcdirect "github.com/libp2p/go-libp2p/p2p/transport/webrtc"
	ws "github.com/libp2p/go-libp2p/p2p/transport/websocket"
	webtransport "github.com/libp2p/go-libp2p/p2p/transport/webtransport"
	ma "github.com/multiformats/go-multiaddr"
	manet "github.com/multiformats/go-multiaddr/net"
	pwebrtc "github.com/pion/webrtc/v4"

	libp2pwebrtc "unailib/webrtc"
)

// recoverToCString is a defer helper for the exported FFI functions that return
// a *C.char. A panic crossing the cgo boundary aborts the whole Python process,
// so every //export with a *C.char result installs this via a named return:
//
//	func Foo(...) (ret *C.char) { defer recoverToCString(&ret, "Foo"); ... }
//
// On panic it overwrites the (unset) return value with a JSON error response so
// the Python side sees a normal P2PError instead of a dead interpreter.
func recoverToCString(ret **C.char, fname string) {
	if r := recover(); r != nil {
		logger.Errorf("[GO] 🛑 Recovered panic in %s: %v", fname, r)
		*ret = C.CString(jsonErrorResponse(fmt.Sprintf("panic in %s", fname), fmt.Errorf("%v", r)))
	}
}

// This function MUST be called once from Python before any other library function.
//
// The send queues of the direct messages are configured apart, by ConfigureSendQueues,
// so that this signature stays the one every caller (Python, the Tauri plugin) uses.
//
//export InitializeLibrary
func InitializeLibrary(
	maxInstancesC C.int,
	maxUniqueChannelsC C.int,
	maxChannelQueueLenC C.int,
	maxMessageSizeC C.int,
	logConfigJSONC *C.char,
) {
	// --- Configure Logging FIRST ---
	log.SetFlags(log.LstdFlags | log.Lmicroseconds)
	configStr := C.GoString(logConfigJSONC)

	// UNAIVERSE_GOLOG_CONFIG replaces the levels the caller passed, for debugging a build that cannot be changed (the
	// desktop app passes {"*":"WARN"}): e.g. {"*":"WARN","unailib":"INFO"}. Where the lines go is go-log's own
	// GOLOG_OUTPUT and GOLOG_FILE (e.g. GOLOG_OUTPUT=stderr+file GOLOG_FILE=/tmp/go.log)
	if override := os.Getenv("UNAIVERSE_GOLOG_CONFIG"); override != "" {
		configStr = override
	}
	// Fatal for every logger, the ones registered later included: go-libp2p's loggers register at their first
	// line, and SetAllLoggers reaches only the loggers that exist already
	_ = golog.SetLogLevel("*", "fatal")
	if configStr != "" {
		var logLevels map[string]string
		if err := json.Unmarshal([]byte(configStr), &logLevels); err != nil {
			log.Printf("[GO] ⚠️ Invalid log config JSON: %v. Using defaults.\n", err)
		} else {

			// "*" (every logger) first, then the named loggers: a map has no order, and "*" applied after a named
			// logger took that logger back to the level of all the others
			ordered := make([]string, 0, len(logLevels))
			if _, ok := logLevels["*"]; ok {
				ordered = append(ordered, "*")
			}
			for logger := range logLevels {
				if logger != "*" {
					ordered = append(ordered, logger)
				}
			}
			for _, logger := range ordered {
				if err := golog.SetLogLevel(logger, logLevels[logger]); err != nil {
					log.Printf("[GO] ⚠️ Failed to set log level for '%s': %v\n", logger, err)
				}
			}
		}
	}

	maxInstances = int(maxInstancesC)
	maxUniqueChannels = int(maxUniqueChannelsC)
	maxChannelQueueLen = int(maxChannelQueueLenC)
	MaxMessageSize = uint32(maxMessageSizeC)

	// Initialize the *single* global slice.
	allInstances = make([]*NodeInstance, maxInstances)
	logger.Infof("[GO] ✅ Go library initialized with MaxInstances=%d, MaxUniqueChannels=%d and MaxChannelQueueLen=%d\n", maxInstances, maxUniqueChannels, maxChannelQueueLen)
}

// sendQueueConfigJSON is the JSON that ConfigureSendQueues receives (all sizes in bytes,
// all times in milliseconds).
type sendQueueConfigJSON struct {
	MaxBytesPerPeer     int64   `json:"max_bytes_per_peer"`
	MaxMsgsPerPeer      int     `json:"max_msgs_per_peer"`
	MaxBytesTotal       int64   `json:"max_bytes_total"`
	LowWater            float64 `json:"low_water"`
	MaxWaitAgeMs        int64   `json:"max_wait_age_ms"`
	MaxDialAttempts     int     `json:"max_dial_attempts"`
	RetryBackoffMs      []int64 `json:"retry_backoff_ms"`
	WriteBaseTimeoutMs  int64   `json:"write_base_timeout_ms"`
	WriteMinBytesPerSec int64   `json:"write_min_bytes_per_sec"`
	WriteStallTimeoutMs int64   `json:"write_stall_timeout_ms"` // When positive: the write deadline is a stall deadline
	MaxEvents           int     `json:"max_events"`

	// Chunked frames (chunked.go); chunk_size 0 leaves them off
	ChunkSize                 int   `json:"chunk_size"`
	SendChunkSize             int   `json:"send_chunk_size"` // The chunks written, at most chunk_size (0: chunk_size)
	MaxMessageSize            int64 `json:"max_message_size"`
	ReassemblyMaxBytesPerPeer int64 `json:"reassembly_max_bytes_per_peer"`
	ReassemblyMaxBytesTotal   int64 `json:"reassembly_max_bytes_total"`
	ReassemblyTimeoutMs       int64 `json:"reassembly_timeout_ms"`

	// File messages (file.go); file_incoming_dir empty leaves them off
	FileIncomingDir string `json:"file_incoming_dir"`
	AcceptFiles     bool   `json:"accept_files"`
	MaxFileSize     int64  `json:"max_file_size"`
}

// ConfigureSendQueues turns on the send queues of the direct messages (see sendqueue.go)
// and the write deadline of the chat frames, with the given limits. All of them come from
// the caller (custom.py on the Python side): Go has no defaults for them. Call it after
// InitializeLibrary and before CreateNode: an instance gets its queues when it is created.
// A library never configured sends the direct messages as before the queues, waiting for
// the write (what an older caller, such as the Tauri plugin today, expects).
// Parameters:
//   - configJSONC (*C.char): {"max_bytes_per_peer", "max_msgs_per_peer", "max_bytes_total",
//     "low_water" in [0, 1), "max_wait_age_ms", "max_dial_attempts", "retry_backoff_ms" (array,
//     the last value repeats), "write_base_timeout_ms", "write_min_bytes_per_sec",
//     "write_stall_timeout_ms" (when positive, a write fails only after that long with nothing
//     drained, instead of the base plus the size at the rate), "max_events", "chunk_size",
//     "send_chunk_size" (the chunks written, at most chunk_size; 0: chunk_size), ...}.
//
// Returns:
//   - *C.char: `{"state":"Success","message":"..."}` or `{"state":"Error","message":"..."}`
//     (invalid limits: nothing changes).
//   - IMPORTANT: The caller MUST free the returned C string using `FreeString`.
//
//export ConfigureSendQueues
func ConfigureSendQueues(
	configJSONC *C.char,
) (ret *C.char) {
	defer recoverToCString(&ret, "ConfigureSendQueues")

	var in sendQueueConfigJSON
	if err := json.Unmarshal([]byte(C.GoString(configJSONC)), &in); err != nil {
		return C.CString(jsonErrorResponse("Invalid send queue configuration JSON", err))
	}
	cfg := SendQueueConfig{
		MaxBytesPerPeer: in.MaxBytesPerPeer,
		MaxMsgsPerPeer:  in.MaxMsgsPerPeer,
		MaxBytesTotal:   in.MaxBytesTotal,
		LowWater:        in.LowWater,
		MaxWaitAge:      time.Duration(in.MaxWaitAgeMs) * time.Millisecond,
		MaxDialAttempts: in.MaxDialAttempts,
		MaxEvents:       in.MaxEvents,
	}
	for _, ms := range in.RetryBackoffMs {
		cfg.RetryBackoff = append(cfg.RetryBackoff, time.Duration(ms)*time.Millisecond)
	}
	err := cfg.validate()
	if err == nil && in.WriteStallTimeoutMs <= 0 && (in.WriteBaseTimeoutMs <= 0 || in.WriteMinBytesPerSec <= 0) {
		err = fmt.Errorf("the write deadline needs a positive stall timeout, or a positive base and rate, got %d ms, %d ms and %d B/s", in.WriteStallTimeoutMs, in.WriteBaseTimeoutMs, in.WriteMinBytesPerSec)
	}
	if err != nil {
		logger.Errorf("[GO] ❌ Invalid send queue settings, not applied: %v\n", err)
		return C.CString(jsonErrorResponse("Invalid send queue settings", err))
	}
	sendQueueSettings = &cfg
	chatWriteBaseTimeout = time.Duration(in.WriteBaseTimeoutMs) * time.Millisecond
	chatWriteMinBytesPerSec = in.WriteMinBytesPerSec
	chatWriteStallTimeout = time.Duration(max(in.WriteStallTimeoutMs, 0)) * time.Millisecond
	if in.ChunkSize > 0 && in.ChunkSize < 1024 {
		in.ChunkSize = 1024 // Below this a chunk is mostly header
	}
	if in.SendChunkSize > 0 && in.SendChunkSize < 1024 {
		in.SendChunkSize = 1024
	}
	chunkSize = in.ChunkSize
	sendChunkSize = in.SendChunkSize
	chunkedMaxMessageSize = in.MaxMessageSize
	reassemblyMaxBytesPerPeer = in.ReassemblyMaxBytesPerPeer
	reassemblyMaxBytesTotal = in.ReassemblyMaxBytesTotal
	reassemblyTimeout = time.Duration(in.ReassemblyTimeoutMs) * time.Millisecond
	fileIncomingDir, acceptFiles, maxFileSize = "", in.AcceptFiles, in.MaxFileSize
	if chunkSize > 0 {
		fileIncomingDir = in.FileIncomingDir
	}
	if fileIncomingDir != "" {
		logger.Infof("[GO] ✅ File messages: incoming folder %s, accepted %v, %d B per file at most (0: no limit)\n", fileIncomingDir, acceptFiles, maxFileSize)
	}
	if chunkSize > 0 {
		logger.Infof("[GO] ✅ Chunked frames: %d B per chunk, %d B per message at most (0: no limit), reassembly %d B per peer, %d B in all, timeout %v\n", chunkSize, chunkedMaxMessageSize, reassemblyMaxBytesPerPeer, reassemblyMaxBytesTotal, reassemblyTimeout)
	}
	writeDeadline := fmt.Sprintf("%v + 1 s per %d B", chatWriteBaseTimeout, chatWriteMinBytesPerSec)
	if chatWriteStallTimeout > 0 {
		writeDeadline = fmt.Sprintf("%v with nothing drained", chatWriteStallTimeout)
	}
	logger.Infof("[GO] ✅ Send queues: %d B and %d messages per peer, %d B in all, low water %.2f, max age %v, %d attempts, backoff %v, write deadline %s, chunks of %d B sent\n", cfg.MaxBytesPerPeer, cfg.MaxMsgsPerPeer, cfg.MaxBytesTotal, cfg.LowWater, cfg.MaxWaitAge, cfg.MaxDialAttempts, cfg.RetryBackoff, writeDeadline, chunkSizeToSend())
	return C.CString(jsonSuccessResponse("Send queues configured."))
}

// CreateNode initializes and starts a new libp2p host (node) for a specific instance.
// Parameters:
//   - instanceIndexC (C.int): The index for this node instance (0 to maxInstances-1).
//   - configJSONC (*C.char): A JSON-encoded NodeConfig (see types.go) with the listen
//     addresses, relay/TLS/WebRTC settings, and the reachability probe peers that feed
//     AutoNAT its dial-back servers.
//
// Returns:
//   - *C.char: A JSON string indicating success (with node addresses) or failure (with an error message).
//     The structure is `{"state":"Success", "message": ["/ip4/.../p2p/...", ...]}` or `{"state":"Error", "message":"..."}`.
//   - IMPORTANT: The caller (C/Python) MUST free the returned C string using the `FreeString` function
//     exported by this library to avoid memory leaks. Returns NULL only on catastrophic failure before JSON creation.
//
//export CreateNode
func CreateNode(
	instanceIndexC C.int,
	configJSONC *C.char,
) (ret *C.char) {
	defer recoverToCString(&ret, "CreateNode")

	instanceIndex := int(instanceIndexC)

	if instanceIndex < 0 || instanceIndex >= maxInstances {
		errMsg := fmt.Errorf("invalid instance index: %d. Must be between 0 and %d", instanceIndex, maxInstances-1)
		return C.CString(jsonErrorResponse("Invalid instance index", errMsg))
	}

	// --- Instance Creation and State Check ---
	globalInstanceMutex.Lock()
	if allInstances[instanceIndex] != nil {
		globalInstanceMutex.Unlock()
		msg := fmt.Sprintf("Instance %d is already initialized. Please call CloseNode first.", instanceIndex)
		return C.CString(jsonErrorResponse(msg, nil))
	}

	// --- Create the new instance object ---
	ni := &NodeInstance{
		instanceIndex:         instanceIndex,
		topics:                make(map[string]*pubsub.Topic),
		subscriptions:         make(map[string]*pubsub.Subscription),
		friendlyPeers:         make(map[peer.ID]ExtendedPeerInfo),
		persistentChatStreams: make(map[peer.ID]*persistentStream),
		disconnectionTimers:   make(map[peer.ID]context.CancelFunc),
		messageStore:          newMessageStore(),
		webrtcConnections:     make(map[peer.ID]*WebRTCConn),
	}
	ni.ctx, ni.cancel = context.WithCancel(context.Background())
	ni.sendStore = newInstanceSendStore(ni)
	ni.reassembly = newReassemblyStore()
	go ni.reassembly.sweep(ni.ctx, ni)
	isPublic := false

	// Store it in the global slice
	allInstances[instanceIndex] = ni
	globalInstanceMutex.Unlock()

	logger.Infof("[GO] 🚀 Instance %d: Starting CreateNode...", instanceIndex)
	// --- Centralized Cleanup on Failure ---
	var success bool = false
	defer func() {
		if !success {
			// If `success` is still false when CreateNode exits, an error
			// must have occurred. We call Close() and remove the instance.
			logger.Warnf("[GO] ⚠️ Instance %d: CreateNode failed, cleaning up...", instanceIndex)
			ni.Close() // Call the new method!
			globalInstanceMutex.Lock()
			allInstances[instanceIndex] = nil // Remove it from the global list
			globalInstanceMutex.Unlock()
		}
	}()

	// 1. Parse Configuration
	configJSON := C.GoString(configJSONC)
	var cfg NodeConfig
	if err := json.Unmarshal([]byte(configJSON), &cfg); err != nil {
		return C.CString(jsonErrorResponse("Invalid Configuration JSON", err))
	}

	// --- Sanity checks on the config ---
	// If one of the three parameters for custom certificates is specified, all three are required.
	if cfg.TLS.Domain != "" || cfg.TLS.CertPath != "" || cfg.TLS.KeyPath != "" {
		if cfg.TLS.Domain == "" || cfg.TLS.CertPath == "" || cfg.TLS.KeyPath == "" {
			return C.CString(jsonErrorResponse(fmt.Sprintf("Instance %d: Missing at least one of 'Domain', 'CertPath' or 'KeyPath'.", instanceIndex), nil))
		}
	} // in the following, cfg.TLS.Domain != "" will be used as flag for useCustomTLS

	// Having both customTLS and autoTLS is not allowed
	if cfg.TLS.Domain != "" && cfg.TLS.AutoTLS {
		return C.CString(jsonErrorResponse(fmt.Sprintf("Instance %d: Cannot specify both a 'Domain' and 'AutoTLS'.", instanceIndex), nil))
	}

	// Reachability probing is on unless the config passes an explicit empty list
	// (nil falls back to defaultRelays). Without probing and without ForcePublic
	// no AutoNAT verdict can ever arrive, so the features that need a Public
	// verdict to activate are rejected up front.
	probingEnabled := cfg.Reachability.ProbePeers == nil || len(cfg.Reachability.ProbePeers) > 0

	// AutoTLS waits for a Public reachability event before requesting the certificate
	if cfg.TLS.AutoTLS && !(probingEnabled || cfg.Network.ForcePublic) {
		return C.CString(jsonErrorResponse(fmt.Sprintf("Instance %d: AutoTLS needs a reachability verdict: enable probe peers or ForcePublic.", instanceIndex), nil))
	}

	// If we want RelayService we must be public (either forced or via AutoNat)
	if cfg.Relay.EnableService {
		if !cfg.Relay.EnableClient {
			return C.CString(jsonErrorResponse(fmt.Sprintf("Instance %d: Cannot set libp2p.DisableRelay() if we want to offer relay services.", instanceIndex), nil))
		}
		if !(probingEnabled || cfg.Network.ForcePublic) {
			return C.CString(jsonErrorResponse(fmt.Sprintf("Instance %d: A relay needs to be publicly reachable (forced or discovered).", instanceIndex), nil))
		}
	}

	// --- Load or Create Persistent Identity ---
	keyPath := filepath.Join(cfg.IdentityDir, "identity.key")
	privKey, err := loadOrCreateIdentity(keyPath)
	if err != nil {
		return C.CString(jsonErrorResponse(fmt.Sprintf("Instance %d: Failed to prepare identity", instanceIndex), err))
	}

	// --- Resolve Reachability Probe Peers ---
	// The AutoNAT dial-back supply. Self is filtered out (the identity is known
	// before the host exists), so the infrastructure nodes can probe each other.
	// ForcePublic nodes skip probing entirely: their verdict is forced.
	if probingEnabled && !cfg.Network.ForcePublic {
		selfID, err := peer.IDFromPrivateKey(privKey)
		if err != nil {
			return C.CString(jsonErrorResponse(fmt.Sprintf("Instance %d: Failed to derive peer ID from identity", instanceIndex), err))
		}
		ni.probePeers = resolveProbePeers(cfg.Reachability.ProbePeers, selfID, instanceIndex)
		// The guards above checked the raw list; re-check the resolved one, which
		// can shrink to nothing (malformed entries, or a node listing only itself):
		// the features gated on a reachability verdict would silently never activate.
		if len(ni.probePeers) == 0 && (cfg.TLS.AutoTLS || cfg.Relay.EnableService) {
			return C.CString(jsonErrorResponse(fmt.Sprintf("Instance %d: Probe peers resolved to none, but AutoTLS/RelayService need a reachability verdict.", instanceIndex), nil))
		}
	}

	// --- AutoTLS Cert Manager Setup (if enabled) ---
	var certManager *p2pforge.P2PForgeCertMgr
	if cfg.TLS.AutoTLS {
		logger.Debugf("[GO]   - Instance %d: AutoTLS is ENABLED. Setting up certificate manager...\n", instanceIndex)
		certManager, err = p2pforge.NewP2PForgeCertMgr(
			p2pforge.WithCAEndpoint(p2pforge.DefaultCAEndpoint),
			p2pforge.WithCertificateStorage(&certmagic.FileStorage{Path: filepath.Join(cfg.IdentityDir, "p2p-forge-certs")}),
			p2pforge.WithUserAgent(UnaiverseUserAgent),
			p2pforge.WithRegistrationDelay(10*time.Second),
		)
		if err != nil {
			return C.CString(jsonErrorResponse(fmt.Sprintf("Instance %d: Failed to create AutoTLS cert manager", instanceIndex), err))
		}
		certManager.Start()
		ni.certManager = certManager
	}

	// --- 4. Libp2p Options Assembly ---
	tlsMode := "none"
	if cfg.TLS.AutoTLS {
		tlsMode = "autotls"
	} else if cfg.TLS.Domain != "" {
		tlsMode = "domain"
	}
	listenAddrs, err := getListenAddrs(cfg.ListenIPs, cfg.PredefinedPort, tlsMode)
	if err != nil {
		return C.CString(jsonErrorResponse(fmt.Sprintf("Instance %d: Failed to create multiaddrs", instanceIndex), err))
	}

	// --- Configure Custom Resource Manager ---
	rm, err := newNodeResourceManager(instanceIndex)
	if err != nil {
		return C.CString(jsonErrorResponse(fmt.Sprintf("Instance %d: Failed to create resource manager", instanceIndex), err))
	}

	options := []libp2p.Option{
		libp2p.Identity(privKey),
		libp2p.ListenAddrs(listenAddrs...),
		libp2p.DefaultSecurity,
		libp2p.DefaultMuxers,
		libp2p.ResourceManager(rm),
		libp2p.UserAgent(UnaiverseIdentifyAgent),
		libp2p.NATPortMap(),
		libp2p.EnableHolePunching(),
		// v1 (always created by the host) is what emits the EvtLocalReachabilityChanged
		// verdict; v2 adds per-address confirmation and the event p2p-forge can use as
		// an alternative trigger. Public nodes also serve v2 dial-backs to the network.
		libp2p.EnableAutoNATv2(),
	}

	// With OnlyWSS the node has no other transport than the WebSocket one added below. Dialing only the secure
	// WebSocket addresses would not be enough: libp2p learns the others of a peer once connected, and prefers them
	// when it dials again. Its gater keeps the dials on the secure WebSocket (see only_wss.go).
	if !cfg.Network.OnlyWSS {
		options = append(options,
			libp2p.Transport(tcp.NewTCPTransport),
			libp2p.ShareTCPListener(),
			libp2p.Transport(quic.NewTransport),
			libp2p.Transport(webtransport.New),
			libp2p.Transport(webrtcdirect.New),
		)
	} else {
		options = append(options, libp2p.ConnectionGater(onlyWSSGater{}))
	}

	// libp2p takes a single address factory: the parts of the setup below replace this one or wrap it.
	addrsFactory := func(addrs []ma.Multiaddr) []ma.Multiaddr { return addrs }

	// Add WebSocket transport, with or without TLS based on cert availability
	if cfg.TLS.Domain != "" {
		// We already have certificates, use them
		logger.Debugf("[GO]   - Instance %d: Certificates provided, setting up secure WebSocket (WSS).\n", instanceIndex)
		cert, err := tls.LoadX509KeyPair(cfg.TLS.CertPath, cfg.TLS.KeyPath)
		if err != nil {
			return C.CString(jsonErrorResponse(fmt.Sprintf("Instance %d: Failed to load Custom TLS certificate and key", instanceIndex), err))
		}
		tlsConfig := &tls.Config{Certificates: []tls.Certificate{cert}}
		// let's also create a custom address factory to ensure we always advertise the correct domain name
		addrsFactory = func(addrs []ma.Multiaddr) []ma.Multiaddr {
			// Replace the IP part of the WSS address with our domain.
			result := make([]ma.Multiaddr, 0, len(addrs))
			for _, addr := range addrs {
				if strings.Contains(addr.String(), "/tls/ws") || strings.Contains(addr.String(), "/wss") {
					// This is our WSS listener. Create the public /dns4 version.
					portStr, err := addr.ValueForProtocol(ma.P_TCP)
					if err != nil {
						// Should not happen for a TCP/WS address, but safe fallback
						result = append(result, addr)
						continue
					}
					dnsAddr, _ := ma.NewMultiaddr(fmt.Sprintf("/dns4/%s/tcp/%s/tls/ws", cfg.TLS.Domain, portStr))
					result = append(result, dnsAddr)
				} else {
					// Keep other addresses (like QUIC) as they are.
					result = append(result, addr)
				}
			}
			return result
		}
		options = append(options, libp2p.Transport(ws.New, ws.WithTLSConfig(tlsConfig)))
		logger.Debugf("[GO]   - Instance %d: Loaded custom TLS certificate and key for WSS.\n", instanceIndex)
	} else if cfg.TLS.AutoTLS {
		// No certificates, create them automatically
		options = append(options, libp2p.Transport(ws.New, ws.WithTLSConfig(certManager.TLSConfig())))
		addrsFactory = certManager.AddressFactory()
	} else {
		// No certificates, use plain WS
		logger.Debugf("[GO]   - Instance %d: No certificates found, setting up non-secure WebSocket.\n", instanceIndex)
		options = append(options, libp2p.Transport(ws.New))
	}

	ni.iceConfig = cfg.WebRTC.ICEConfig
	// The /webrtc transport itself needs the host, and is added below. With OnlyWSS there is none: its connections
	// run on UDP.
	useWebRTC := cfg.WebRTC.Enabled && !cfg.Network.OnlyWSS
	if useWebRTC {
		addrsFactory = libp2pwebrtc.AddrsFactory(addrsFactory)
		// SwarmOpts replaces the whole list of the swarm options: any other one goes in this same call.
		options = append(options, libp2p.SwarmOpts(
			swarm.WithDialRanker(libp2pwebrtc.DialRanker(swarm.DefaultDialRanker)),
		))
	}
	options = append(options, libp2p.AddrsFactory(addrsFactory))

	// EnableRelay (the ability to *use* relays) is default, we can explicitly disable it if needed.
	if !cfg.Relay.EnableClient {
		// In this case we don't want to use the circuit-relay protocol.
		options = append(options, libp2p.DisableRelay()) // Explicitly disable using relays.
		logger.Debugf("[GO]   - Instance %d: Relay client is DISABLED.\n", instanceIndex)
	} else {
		var defaultRelaysMaddrs []ma.Multiaddr
		// Convert string addresses to Multiaddr, skipping any malformed entry
		// instead of pushing a nil into the slice (which would then poison
		// AddrInfosFromP2pAddrs below).
		for _, s := range defaultRelays {
			addr, err := ma.NewMultiaddr(s)
			if err != nil {
				logger.Warnf("[GO] ⚠️ Instance %d: Skipping malformed default relay '%s': %v\n", instanceIndex, s, err)
				continue
			}
			defaultRelaysMaddrs = append(defaultRelaysMaddrs, addr)
		}

		// Convert to AddrInfo. Never log.Fatal here: this is a c-shared library,
		// os.Exit would take down the whole hosting Python process.
		defaultRelaysAddrInfo, err := peer.AddrInfosFromP2pAddrs(defaultRelaysMaddrs...)
		if err != nil {
			return C.CString(jsonErrorResponse(fmt.Sprintf("Instance %d: Failed to parse default relay addresses", instanceIndex), err))
		}
		// Always enable the autorelay client so a private node can be reached through
		// our relays. Offering the relay service (below) is now additive and independent:
		// libp2p gates both on the real AutoNAT reachability, so a private node keeps a
		// dead /hop while a public one actually relays.
		options = append(options, libp2p.EnableAutoRelayWithStaticRelays(defaultRelaysAddrInfo, autoRelayOptions()...))
		logger.Debugf("[GO]   - Instance %d: AutoRelay client ENABLED.\n", instanceIndex)
		// Configure Relay Service (ability to *be* a relay)
		if cfg.Relay.EnableService {
			resources := rc.DefaultResources() // open this to see the default resource limits
			// resources.ReservationTTL = time.Hour		// default is 1h
			resources.MaxReservations = 1024       // default is 128
			resources.MaxCircuits = 32             // default is 16
			resources.BufferSize = 4096            // default is 2048
			resources.MaxReservationsPerIP = 1024  // default is 8
			resources.MaxReservationsPerASN = 1024 // default is 32
			if cfg.Relay.WithBroadLimits {
				// Enrich default limits
				resources.Limit = nil // same as setting rc.WithInfiniteLimits()
				logger.Debugf("[GO]   - Instance %d: Relay service is ENABLED with custom resource configuration (WithBroadLimits).\n", instanceIndex)
			} else {
				logger.Debugf("[GO]   - Instance %d: Relay service is ENABLED with default resource configuration.\n", instanceIndex)
			}
			// This single option enables the node to act as a relay for others.
			options = append(options, libp2p.EnableRelayService(rc.WithResources(resources)), libp2p.EnableNATService())
		}
	}

	if cfg.Network.ForcePublic {
		// Force public reachability to test local relays
		options = append(options, libp2p.ForceReachabilityPublic())
	}

	// Create the libp2p Host instance with the configured options for this instance.
	host, err := libp2p.New(options...)
	if err != nil {
		return C.CString(jsonErrorResponse(fmt.Sprintf("Instance %d: Failed to create host", instanceIndex), err))
	}
	ni.host = host
	logger.Infof("[GO] ✅ Instance %d: Host created with ID: %s\n", instanceIndex, ni.host.ID())

	// Before any outbound connection, for the same reason as the chat handler below.
	if useWebRTC {
		ni.webrtcTransport, err = libp2pwebrtc.New(ni.host, func(turn bool) pwebrtc.Configuration {
			if turn {
				return getWebRTCConfig(ni, WebRTCStageTURN)
			}
			return getWebRTCConfig(ni, WebRTCStageDirect)
		})
		if err != nil {
			return C.CString(jsonErrorResponse(fmt.Sprintf("Instance %d: Failed to add the WebRTC transport", instanceIndex), err))
		}
	}

	// Construct the libp2p ping service so the Session keep-alive (Python-side) can
	// run /ipfs/ping/1.0.0 round-trips on demand. Registers the inbound handler too,
	// so peers we don't initiate against can still ping us.
	ni.pingService = ping.NewPingService(ni.host)

	// Register the chat protocol handler BEFORE any outbound boot connection: the
	// probe peers run isolated (protocol police) and kick, right after identify,
	// any peer that does not announce the unaiverse protocols. The announcement
	// must therefore be in place before the first identify with them. The notifiers
	// move up with it: with the handler live, an inbound peer can already enter
	// friendlyPeers during the reachability wait, so its disconnect cleanup must
	// be watching from the same moment.
	setupDirectMessageHandler(ni)
	logger.Debugf("[GO] ✅ Instance %d: Direct message handler set up.\n", instanceIndex)
	setupNotifiers(ni)
	logger.Debugf("[GO] 🔔 Instance %d: Registered network event notifier.\n", instanceIndex)

	if cfg.Network.Isolated {
		// Turn on the "Protocol Police"
		enforceProtocolCompliance(ni)
	}

	// --- Link Host to Cert Manager ---
	if cfg.TLS.AutoTLS {
		certManager.ProvideHost(ni.host)
		logger.Debugf("[GO]   - Instance %d: Provided host to AutoTLS cert manager.\n", instanceIndex)
	}

	// --- Start Address Reporting & Caching ---
	cacheSub, err := ni.host.EventBus().Subscribe(new(event.EvtLocalAddressesUpdated))
	if err != nil {
		return C.CString(jsonErrorResponse(fmt.Sprintf("Instance %d: Failed to create address cache subscription", instanceIndex), err))
	}
	go handleAddressUpdateEvents(ni, cacheSub)
	logger.Debugf("[GO] 🧠 Instance %d: Address cache background listener started.", instanceIndex)

	if cfg.Network.ForcePublic {
		isPublic = true
		ni.setIsPublic(true) // authoritative: AutoNAT is bypassed, so there are no dynamic updates.
		logger.Debugf("[GO] ⏳ Instance %d: ForcePublic is ON. Waiting for addresses to settle...", instanceIndex)
		waitCtx, waitCancel := context.WithTimeout(ni.ctx, 5*time.Second)
		defer waitCancel()

		ticker := time.NewTicker(100 * time.Millisecond)
		defer ticker.Stop()

	AddressWaitLoop:
		for {
			select {
			case <-waitCtx.Done():
				logger.Warnf("[GO] ⚠️ Instance %d: Timed out waiting for addresses (proceeding anyway).", instanceIndex)
				break AddressWaitLoop
			case <-ticker.C:
				// Check if the host has reported addresses yet
				if len(ni.host.Addrs()) > 0 {
					logger.Debugf("[GO] ✅ Instance %d: Addresses populated.", instanceIndex)
					break AddressWaitLoop
				}
			}
		}
	} else {
		// --- Wait for Reachability Update ---
		// Subscribe to reachability events
		reachSub, err := ni.host.EventBus().Subscribe(new(event.EvtLocalReachabilityChanged))
		if err != nil {
			return C.CString(jsonErrorResponse("Failed to subscribe to reachability events", err))
		}
		// NB: reachSub is NOT closed here — it is handed to handleReachabilityEvents below
		// (started after the boot verdict), which owns and closes it on shutdown.

		// Dial the probe peers now that the subscription exists (no verdict can be
		// missed): identify on those connections is what lets AutoNAT probe at all.
		// probesDown is closed when no probe peer is reachable (or probing is off),
		// so the WAIT_LOOP does not sit out the full timeout for a verdict that
		// cannot arrive.
		probesDown := make(chan struct{})
		go connectProbePeers(ni, probesDown)

		timeoutCtx, timeoutCancel := context.WithTimeout(ni.ctx, PeerConnectionTimeout)
		defer timeoutCancel()
		logger.Debugf("[GO] ⏳ Instance %d: Waiting for reachability update.", instanceIndex)

	WAIT_LOOP:
		for {
			select {
			case evt := <-reachSub.Out():
				rEvt := evt.(event.EvtLocalReachabilityChanged)
				if rEvt.Reachability == network.ReachabilityPublic {
					logger.Debugf("[GO] 📶 Instance %d: Reachability -> PUBLIC", instanceIndex)
					isPublic = true
				} else {
					isPublic = false
				}
				break WAIT_LOOP

			case <-probesDown:
				logger.Warnf("[GO] ⚠️ Instance %d: No AutoNAT probe available. Proceeding as private.", instanceIndex)
				break WAIT_LOOP

			case <-timeoutCtx.Done():
				logger.Warnf("[GO] ⚠️ Instance %d: Timeout. Proceeding with best effort. (Public: %t)", instanceIndex, isPublic)
				break WAIT_LOOP

			// 4. Node Shutdown
			case <-ni.ctx.Done():
				return C.CString(jsonErrorResponse("Context cancelled during init", nil))
			}
		}
		// Seed the shared reachability state with the boot verdict (the WAIT_LOOP's first
		// event, or false on timeout/no-probes), then keep it live for the node's lifetime:
		// handleReachabilityEvents is the sole writer from this point on.
		ni.setIsPublic(isPublic)
		go handleReachabilityEvents(ni, reachSub)
	}

	// --- PubSub Initialization ---
	if err := setupPubSub(ni, cfg.Network.FloodSub); err != nil {
		return C.CString(jsonErrorResponse(fmt.Sprintf("Instance %d: Failed to create PubSub", instanceIndex), err))
	}
	logger.Debugf("[GO] ✅ Instance %d: PubSub (GossipSub) initialized.\n", instanceIndex)

	// --- WebRTC Signaling Handler ---
	if cfg.WebRTC.Enabled {
		setupWebRTCSignalHandler(ni)
		logger.Debugf("[GO] ✅ Instance %d: WebRTC signaling handler registered.\n", instanceIndex)
	}
	if ni.webrtcTransport != nil {
		if err := upgradeRelayedPeers(ni, ni.webrtcTransport.Connect); err != nil {
			return C.CString(jsonErrorResponse(fmt.Sprintf("Instance %d: Failed to watch for relayed peers", instanceIndex), err))
		}
	}

	// --- Get Final Addresses ---
	multiaddrs, err := goGetNodeAddresses(ni, "")
	if err != nil {
		return C.CString(jsonErrorResponse(
			fmt.Sprintf("Instance %d: Failed to obtain node addresses after waiting for reachability", instanceIndex),
			err,
		))
	}

	// We must translate the multiaddrs to strings for the Python boundary
	var nodeAddresses []string
	for _, addr := range multiaddrs {
		nodeAddresses = append(nodeAddresses, addr.String())
	}

	// --- Build and return the new structured response ---
	response := CreateNodeResponse{
		Addresses: nodeAddresses,
		IsPublic:  isPublic,
	}

	logger.Infof("[GO] 🌐 Instance %d: Node addresses: %v\n", instanceIndex, nodeAddresses)
	reachabilityStatus := map[bool]string{true: "Public", false: "Private"}[isPublic]
	logger.Infof("[GO] 🎉 Instance %d: Node creation complete. Reachability status: %s\n", instanceIndex, reachabilityStatus)

	// Keep the AutoNAT dial-back supply alive so the verdict stays fresh for the
	// node's lifetime. Not under Isolated: the protocol police would kick every
	// probe peer right after identify and the maintainer would redial it forever.
	if !cfg.Network.ForcePublic && !cfg.Network.Isolated && len(ni.probePeers) > 0 {
		go maintainProbePeers(ni)
	}

	success = true // Mark success to avoid cleanup in defer.
	return C.CString(jsonSuccessResponse(response))
}

// ConnectTo attempts to establish a connection with a remote peer given its multiaddress for a specific instance.
// Parameters:
//   - instanceIndexC (C.int): The index of the node instance.
//   - addrsJSONC (*C.char): Pointer to a JSON string containing the list of addresses that can be dialed.
//
// Returns:
//   - *C.char: A JSON string indicating success (with peer AddrInfo of the winning connection) or failure (with an error message).
//     Structure: `{"state":"Success", "message": {"ID": "...", "Addrs": ["...", ...]}}` or `{"state":"Error", "message":"..."}`.
//   - IMPORTANT: The caller MUST free the returned C string using `FreeString`.
//
//export ConnectTo
func ConnectTo(
	instanceIndexC C.int,
	addrsJSONC *C.char,
) (ret *C.char) {
	defer recoverToCString(&ret, "ConnectTo")

	ni, err := getInstance(int(instanceIndexC))
	if err != nil {
		return C.CString(jsonErrorResponse(fmt.Sprintf("Invalid instance index: %d", int(instanceIndexC)), err))
	}

	goAddrsJSON := C.GoString(addrsJSONC)
	logger.Debugf("[GO] 📞 Instance %d: Attempting to connect to peer with addresses: %s\n", ni.instanceIndex, goAddrsJSON)

	// --- Unmarshal Address List from JSON ---
	var addrStrings []string
	if err := json.Unmarshal([]byte(goAddrsJSON), &addrStrings); err != nil {
		return C.CString(jsonErrorResponse("Failed to parse addresses JSON", err))
	}
	if len(addrStrings) == 0 {
		return C.CString(jsonErrorResponse("Address list is empty", nil))
	}

	// --- Create AddrInfo from the list ---
	addrInfo, err := peer.AddrInfoFromString(addrStrings[0])
	if err != nil {
		return C.CString(jsonErrorResponse("Invalid first multiaddress in list", err))
	}

	// Add the rest of the addresses to the AddrInfo struct
	for i := 1; i < len(addrStrings); i++ {
		maddr, err := ma.NewMultiaddr(addrStrings[i])
		if err != nil {
			logger.Warnf("[GO] ⚠️ Instance %d: Skipping invalid multiaddress '%s' in list: %v\n", ni.instanceIndex, addrStrings[i], err)
			continue
		}
		// You might want to add a check here to ensure subsequent addresses are for the same peer ID
		addrInfo.Addrs = append(addrInfo.Addrs, maddr)
	}

	// Check if attempting to connect to the local node itself.
	if addrInfo.ID == ni.host.ID() {
		logger.Debugf("[GO] ℹ️ Instance %d: Attempting to connect to self (%s), skipping explicit connection.\n", ni.instanceIndex, addrInfo.ID)
		// Connecting to self is usually not necessary or meaningful in libp2p.
		// Return success, indicating the "connection" is implicitly present.
		return C.CString(jsonSuccessResponse(addrInfo)) // Caller frees.
	}

	// --- 1. ESTABLISH CONNECTION ---
	// Use a context with a timeout for the connection attempt to prevent blocking indefinitely.
	connCtx, cancel := context.WithTimeout(ni.ctx, PeerConnectionTimeout)
	defer cancel()

	// Add the peer's address(es) to the local peerstore for this instance. This helps libp2p find the peer.
	// ConnectedAddrTTL suggests the address is likely valid for a short time after connection.
	// Use PermanentAddrTTL if the address is known to be stable.
	ni.host.Peerstore().AddAddrs(addrInfo.ID, addrInfo.Addrs, peerstore.ConnectedAddrTTL)

	// With a connection to the peer already there, host.Connect returns it and dials nothing.
	held := len(ni.host.Network().ConnsToPeer(addrInfo.ID)) > 0

	// Initiate the connection attempt. libp2p will handle dialing and negotiation.
	logger.Debugf("[GO]   - Instance %d: Attempting host.Connect to %s...\n", ni.instanceIndex, addrInfo.ID)
	if err := ni.host.Connect(connCtx, *addrInfo); err != nil {
		// Check if the error was due to the connection timeout.
		if connCtx.Err() == context.DeadlineExceeded {
			errMsg := fmt.Sprintf("Instance %d: Connection attempt to %s timed out after 30s", ni.instanceIndex, addrInfo.ID)
			logger.Errorf("[GO] ❌ %s\n", errMsg)
			return C.CString(jsonErrorResponse(errMsg, nil)) // Return specific timeout error (caller frees).
		}
		// Handle other connection errors.
		errMsg := fmt.Sprintf("Instance %d: Failed to connect to peer %s", ni.instanceIndex, addrInfo.ID)
		// Example: Check for specific common errors if needed
		// if strings.Contains(err.Error(), "no route to host") { ... }
		return C.CString(jsonErrorResponse(errMsg, err)) // Return generic connection error (caller frees).
	}

	// --- 2. FIND THE WINNING ADDRESS ---
	// After a successful connection, query the host's network for active connections to the peer.
	// This is where you find the 'winning' address.
	conns := ni.host.Network().ConnsToPeer(addrInfo.ID)
	var winningAddr string
	if len(conns) > 0 {
		winningAddr = fmt.Sprintf("%s/p2p/%s", conns[0].RemoteMultiaddr().String(), addrInfo.ID.String())
		logger.Debugf("[GO] ✅ Instance %d: Successfully connected to peer %s via: %s\n", ni.instanceIndex, addrInfo.ID, winningAddr)
	} else {
		logger.Warnf("[GO] ⚠️ Instance %d: Connect succeeded for %s, but no active connection found immediately. It may be pending.\n", ni.instanceIndex, addrInfo.ID)
	}

	// Success: log the successful connection and return the response.
	if held {
		logger.Infof("[GO] ✅ Instance %d: Already connected to the peer, no dial was made. Its connection is on: %s\n", ni.instanceIndex, winningAddr)
	} else {
		logger.Infof("[GO] ✅ Instance %d: Successfully initiated connection to multiaddress: %s\n", ni.instanceIndex, winningAddr)
	}
	winningAddrInfo, err := peer.AddrInfoFromString(winningAddr)
	if err != nil {
		return C.CString(jsonErrorResponse("Invalid winner multiaddress.", err))
	}
	return C.CString(jsonSuccessResponse(winningAddrInfo)) // Caller frees.
}

// ReserveOnRelay attempts to reserve a slot on a specified relay node for a specific instance.
// This allows the local node to be reachable via that relay, even if behind NAT/firewall.
// The first connection with the relay node should be done in advance using ConnectTo.
// Parameters:
//   - instanceIndexC (C.int): The index of the node instance.
//   - relayPeerIDC (*C.char): The peerID of the relay node.
//
// Returns:
//   - *C.char: A JSON string indicating success or failure.
//     On success, the `message` contains the expiration date of the reservation (ISO 8601).
//     Structure (Success): `{"state":"Success", "message": "2024-12-31T23:59:59Z"}`
//     Structure (Error): `{"state":"Error", "message":"..."}`
//   - IMPORTANT: The caller MUST free the returned C string using `FreeString`.
//
//export ReserveOnRelay
func ReserveOnRelay(
	instanceIndexC C.int,
	relayPeerIDC *C.char,
) (ret *C.char) {
	defer recoverToCString(&ret, "ReserveOnRelay")

	ni, err := getInstance(int(instanceIndexC))
	if err != nil {
		return C.CString(jsonErrorResponse(fmt.Sprintf("Invalid instance index: %d", int(instanceIndexC)), err))
	}

	// Convert C string input to Go string.
	goRelayPeerID := C.GoString(relayPeerIDC)
	logger.Debugf("[GO] 🅿️ Instance %d: Attempting to reserve slot on relay with Peer ID: %s\n", ni.instanceIndex, goRelayPeerID)

	// --- Decode Peer ID and build AddrInfo from Peerstore ---
	relayPID, err := peer.Decode(goRelayPeerID)
	if err != nil {
		return C.CString(jsonErrorResponse("Failed to decode relay Peer ID string", err))
	}

	// Retrieve the relay's addresses from the peerstore to construct the AddrInfo.
	relayAddrs, err := goGetNodeAddresses(ni, relayPID)
	if err != nil {
		return C.CString(jsonErrorResponse("Failed to retrieve relay addresses", err))
	}

	// Construct the AddrInfo using the ID and the addresses we know from the peerstore.
	relayInfo := peer.AddrInfo{
		ID:    relayPID,
		Addrs: relayAddrs,
	}

	// Ensure the node is not trying to reserve a slot on itself.
	if relayInfo.ID == ni.host.ID() {
		return C.CString(jsonErrorResponse(
			fmt.Sprintf("Instance %d: Cannot reserve slot on self", ni.instanceIndex), nil,
		)) // Caller frees.
	}

	// --- VERIFY CONNECTION TO RELAY ---
	if len(ni.host.Network().ConnsToPeer(relayInfo.ID)) == 0 {
		errMsg := fmt.Sprintf("Instance %d: Not connected to relay %s. Must connect before reserving.", ni.instanceIndex, relayInfo.ID)
		return C.CString(jsonErrorResponse(errMsg, nil))
	}
	logger.Debugf("[GO]   - Instance %d: Verified connection to relay: %s\n", ni.instanceIndex, relayInfo.ID)

	// --- Attempt Reservation ---
	// Use a separate context with potentially longer timeout for the reservation itself.
	resCtx, resCancel := context.WithTimeout(ni.ctx, RelayReservationTimeout)
	defer resCancel()
	// Ask the relay for the slot (the RPC of the circuitv2 client), and remember the relay:
	// the slot is asked again when a connection to it opens.
	reservation, err := reserveRelaySlot(resCtx, ni, relayInfo, false)
	if err != nil {
		errMsg := fmt.Sprintf("Instance %d: Failed to reserve slot on relay %s", ni.instanceIndex, relayInfo.ID)
		// Handle reservation timeout specifically.
		if resCtx.Err() == context.DeadlineExceeded {
			errMsg = fmt.Sprintf("Instance %d: Reservation attempt on relay %s timed out", ni.instanceIndex, relayInfo.ID)
			return C.CString(jsonErrorResponse(errMsg, nil)) // Caller frees.
		}
		return C.CString(jsonErrorResponse(errMsg, err)) // Caller frees.
	}

	// Although Reserve usually errors out if it fails, double-check if the reservation object is nil.
	if reservation == nil {
		errMsg := fmt.Sprintf("Instance %d: Reservation on relay %s returned nil voucher, but no error", ni.instanceIndex, relayInfo.ID)
		return C.CString(jsonErrorResponse(errMsg, nil)) // Caller frees.
	} else {
		logger.Debugf("[GO] ✅ Instance %d: Successfully reserved slot on relay %s. Reservation expires at: %s\nRelay addresses: %v", ni.instanceIndex, relayInfo.ID, reservation.Expiration.Format(time.RFC3339), reservation.Addrs)
	}

	// --- Construct Relayed Addresses and Update Local Peerstore ---
	// We construct a relayed address for each public address of the relay to maximize reachability.
	var constructedAddrs []ma.Multiaddr
	for _, relayAddr := range relayAddrs {
		// We only want to use public, usable addresses for the circuit
		if manet.IsIPLoopback(relayAddr) || manet.IsIPUnspecified(relayAddr) {
			continue
		}

		// Ensure the relay's address in the peerstore includes its own Peer ID
		baseRelayAddrStr := relayAddr.String()
		if _, idInAddr := peer.SplitAddr(relayAddr); idInAddr == "" {
			baseRelayAddrStr = fmt.Sprintf("%s/p2p/%s", relayAddr.String(), relayInfo.ID.String())
		}

		constructedAddr, err := ma.NewMultiaddr(fmt.Sprintf("%s/p2p-circuit", baseRelayAddrStr))
		if err == nil {
			constructedAddrs = append(constructedAddrs, constructedAddr)
		}
	}

	if len(constructedAddrs) == 0 {
		return C.CString(jsonErrorResponse("Reservation succeeded but failed to construct any valid relayed multiaddr", nil))
	}

	logger.Debugf("[GO] 🔗 Instance %d: Constructed %d Relayed Addresses:", ni.instanceIndex, len(constructedAddrs))
	for _, addr := range constructedAddrs {
		logger.Debugf("[GO]      -> %s", addr.String())
	}
	// Nothing listens on these addresses here: the circuit transport listens since the host
	// started, for a connection through any relay (client.AddTransport), and a Listen on a
	// circuit address only puts a second listener over that one.
	// They are the addresses of the slot, dropped when it is forgotten (forgetRelaySlot).
	ni.addrMutex.Lock()
	ni.privateRelayAddrs = constructedAddrs
	ni.addrMutex.Unlock()

	logger.Infof("[GO] ✅ Instance %d: Reservation successful on relay: %s.\n", ni.instanceIndex, relayInfo.ID)

	// Return the expiration time of the reservation as confirmation, in UTC as documented above
	// (the reservation carries it in the local zone).
	return C.CString(jsonSuccessResponse(reservation.Expiration.UTC()))
}

// DisconnectFrom ABORTIVELY tears down the connections to a specified peer and
// removes the peer from the internally tracked list for a specific instance:
// every open stream is Reset() first (discarding any written-but-undelivered
// frame on both muxers) and only then the connections are closed. Callers that
// just wrote a farewell (GOAWAY/ACK) must not call this in the same breath —
// the Python teardown defers it to the settlement cut.
// Parameters:
//   - instanceIndexC (C.int): The index of the node instance.
//   - peerIDC (*C.char): The Peer ID string of the peer to disconnect from.
//
// Returns:
//   - *C.char: A JSON string indicating success or failure.
//     Structure: `{"state":"Success", "message":"Disconnected from peer ..."}` or `{"state":"Error", "message":"..."}`.
//   - IMPORTANT: The caller MUST free the returned C string using `FreeString`.
//
//export DisconnectFrom
func DisconnectFrom(
	instanceIndexC C.int,
	peerIDC *C.char,
) (ret *C.char) {
	defer recoverToCString(&ret, "DisconnectFrom")

	ni, err := getInstance(int(instanceIndexC))
	if err != nil {
		return C.CString(jsonErrorResponse(fmt.Sprintf("Invalid instance index: %d", int(instanceIndexC)), err))
	}

	goPeerID := C.GoString(peerIDC)
	logger.Debugf("[GO] 🔌 Instance %d: Attempting to disconnect from peer: %s\n", ni.instanceIndex, goPeerID)

	pid, err := peer.Decode(goPeerID)
	if err != nil {
		return C.CString(jsonErrorResponse(
			fmt.Sprintf("Instance %d: Failed to decode peer ID", ni.instanceIndex), err,
		))
	}

	if pid == ni.host.ID() {
		logger.Debugf("[GO] ℹ️ Instance %d: Attempting to disconnect from self (%s), skipping.\n", ni.instanceIndex, pid)
		return C.CString(jsonSuccessResponse("Cannot disconnect from self"))
	}

	// A peer the node disconnects from is given up, as a relay too.
	forgetRelaySlot(ni, pid)

	// --- Close WebRTC Connection (if exists) ---
	ni.webrtcMutex.Lock()
	wconn, hasWebRTC := ni.webrtcConnections[pid]
	if hasWebRTC {
		delete(ni.webrtcConnections, pid)
	}
	ni.webrtcMutex.Unlock()

	if hasWebRTC {
		logger.Debugf("[GO]   - Instance %d: Closing WebRTC connection to %s\n", ni.instanceIndex, pid)
		if wconn.dc != nil {
			wconn.dc.Close()
		}
		if wconn.pc != nil {
			wconn.pc.Close()
		}
	}

	// Clean up application-level map
	ni.streamsMutex.Lock()
	_, exists := ni.persistentChatStreams[pid]
	if exists {
		delete(ni.persistentChatStreams, pid)
	}
	ni.streamsMutex.Unlock()

	conns := ni.host.Network().ConnsToPeer(pid)

	// Reset all underlying streams before dropping connections
	for _, conn := range conns {
		for _, s := range conn.GetStreams() {
			_ = s.Reset()
		}
	}

	// Close network connections
	closedNetworkConn := false
	if len(conns) > 0 {
		logger.Debugf("[GO]   - Instance %d: Closing %d active network connection(s) to peer %s...\n", ni.instanceIndex, len(conns), pid)
		err = ni.host.Network().ClosePeer(pid) // This closes the underlying connection(s)
		if err != nil {
			logger.Warnf("[GO] ⚠️ Instance %d: Error closing network connection(s) to peer %s: %v (proceeding with cleanup)\n", ni.instanceIndex, pid, err)
		} else {
			logger.Debugf("[GO]   - Instance %d: Closed network connection(s) to peer: %s\n", ni.instanceIndex, pid)
			closedNetworkConn = true
		}
	} else {
		logger.Debugf("[GO] ℹ️ Instance %d: No active network connections found to peer %s.\n", ni.instanceIndex, pid)
	}

	// --- Remove from Tracking Map for this instance ---
	ni.peersMutex.Lock()
	delete(ni.friendlyPeers, pid)
	ni.peersMutex.Unlock()

	logMsg := fmt.Sprintf("Instance %d: Disconnected from peer %s", ni.instanceIndex, goPeerID)
	if !exists && !closedNetworkConn && len(conns) == 0 {
		logMsg = fmt.Sprintf("Instance %d: Disconnected from peer %s (not connected or tracked)", ni.instanceIndex, goPeerID)
	}
	logger.Infof("[GO] 🔌 %s\n", logMsg)

	return C.CString(jsonSuccessResponse(logMsg))
}

// GetConnectedPeers returns a list of peers currently tracked as connected for a specific instance.
// Note: This relies on the internal `connectedPeersInstances` map which is updated during
// connect/disconnect operations and incoming streams. It may optionally perform
// a liveness check.
// Parameters:
//   - instanceIndexC (C.int): The index of the node instance.
//
// Returns:
//   - *C.char: A JSON string containing a list of connected peers' information.
//     Structure: `{"state":"Success", "message": [ExtendedPeerInfo, ...]}` or `{"state":"Error", "message":"..."}`.
//     Each `ExtendedPeerInfo` object has `id`, `addrs`, `connected_at`, `direction`, `misc`, `path` and `relayed`.
//   - IMPORTANT: The caller MUST free the returned C string using `FreeString`.
//
//export GetConnectedPeers
func GetConnectedPeers(
	instanceIndexC C.int,
) (ret *C.char) {
	defer recoverToCString(&ret, "GetConnectedPeers")

	ni, err := getInstance(int(instanceIndexC))
	if err != nil {
		// If getInstance errors, it means the host isn't ready.
		// Return success with an empty list, as it's a query, not an operation.
		// NOTE: ni is nil here, so log the raw C index, never ni.instanceIndex.
		logger.Warnf("[GO] ⚠️ Instance %d: GetConnectedPeers called but instance is not ready: %v\n", int(instanceIndexC), err)
		return C.CString(jsonSuccessResponse([]ExtendedPeerInfo{}))
	}

	// Create a slice to hold the results directly from the map.
	ni.peersMutex.RLock()
	peersList := make([]ExtendedPeerInfo, 0, len(ni.friendlyPeers))
	for _, peerInfo := range ni.friendlyPeers {
		peersList = append(peersList, peerInfo)
	}
	ni.peersMutex.RUnlock()

	// The path of a peer changes while it is connected, so it is read now and outside the lock.
	for i := range peersList {
		peersList[i].Path = peerPath(ni, peersList[i].ID)
		peersList[i].Relayed = isRelayed(ni, peersList[i].ID)
	}

	// logger.Debugf("[GO] ℹ️ Instance %d: Reporting %d currently tracked and active peers.\n", ni.instanceIndex, len(peersList))

	// Return the list of active peers as a JSON success response.
	return C.CString(jsonSuccessResponse(peersList)) // Caller frees.
}

// GetTopicPeers returns, de-duplicated across this instance's topics, the peers subscribed
// to them (topic.ListPeers()): the directly-connected peers that receive this instance's
// broadcasts. The pubsub router intersects its connected-peer set with each topic's
// subscribers, so a peer we are not connected to never appears. (Not the gossipsub grafted
// mesh, a degree-bounded subset; on the floodsub world instance it is every subscriber.)
//
// The world perimeter needs this because GetConnectedPeers reports only friendlyPeers (peers
// that opened a stream); a peer whose only traffic is a subscription is invisible there yet
// still receives every broadcast. Only ids are returned: enough to decide the cut, and
// unlike GetConnectedPeers this must not feed pool admission (which stays stream-driven), so
// fuller info would only mislead. A relay never subscribes and so never appears.
//
// Returns JSON `{"state":"Success","message":["<peer_id>", ...]}`. Caller MUST FreeString it.
//
//export GetTopicPeers
func GetTopicPeers(
	instanceIndexC C.int,
) (ret *C.char) {
	defer recoverToCString(&ret, "GetTopicPeers")

	ni, err := getInstance(int(instanceIndexC))
	if err != nil {
		// Not ready yet: a query, so report no subscribers rather than an error.
		logger.Warnf("[GO] ⚠️ Instance %d: GetTopicPeers called but instance is not ready: %v\n", int(instanceIndexC), err)
		return C.CString(jsonSuccessResponse([]string{}))
	}

	// De-duplicate across topics: a peer subscribed to several topics must appear once.
	seen := make(map[peer.ID]struct{})
	ni.pubsubMutex.RLock()
	for _, topic := range ni.topics {
		for _, pid := range topic.ListPeers() {
			seen[pid] = struct{}{}
		}
	}
	ni.pubsubMutex.RUnlock()

	peersList := make([]string, 0, len(seen))
	for pid := range seen {
		peersList = append(peersList, pid.String())
	}
	return C.CString(jsonSuccessResponse(peersList)) // Caller frees.
}

// GetRendezvousPeers returns a list of peers currently tracked as part of the world for a specific instance.
// Note: This relies on the internal `rendezvousDiscoveredPeersInstances` map which is updated by pubsub
// Parameters:
//   - instanceIndexC (C.int): The index of the node instance.
//
// Returns:
//   - *C.char: A JSON string containing a list of connected peers' information.
//     Structure: `{"state":"Success", "message": [ExtendedPeerInfo, ...]}` or `{"state":"Error", "message":"..."}`.
//     Each `ExtendedPeerInfo` object has `addr_info` (ID, Addrs), `connected_at`, `direction`, and `misc`.
//   - IMPORTANT: The caller MUST free the returned C string using `FreeString`.
//
//export GetRendezvousPeers
func GetRendezvousPeers(
	instanceIndexC C.int,
) (ret *C.char) {
	defer recoverToCString(&ret, "GetRendezvousPeers")

	ni, err := getInstance(int(instanceIndexC))
	if err != nil {
		// If instance isn't ready, we definitely don't have rendezvous peers.
		return C.CString(`{"state":"Empty"}`)
	}

	ni.rendezvousMutex.RLock()
	rendezvousState := ni.rendezvousState
	ni.rendezvousMutex.RUnlock()

	// If the state pointer is nil, it means we haven't received the first update yet.
	if rendezvousState == nil {
		return C.CString(`{"state":"Empty"}`)
	}

	// Extract the list of extendedPeerInfo to return it
	peersList := make([]ExtendedPeerInfo, 0, len(rendezvousState.Peers))
	for _, peerInfo := range rendezvousState.Peers {
		peersList = append(peersList, peerInfo)
	}

	// This struct will be marshaled to JSON with exactly the fields you want.
	responsePayload := struct {
		Peers       []ExtendedPeerInfo `json:"peers"`
		UpdateCount int64              `json:"update_count"`
	}{
		Peers:       peersList,
		UpdateCount: rendezvousState.UpdateCount,
	}

	// The state exists, so return the whole struct.
	logger.Debugf("[GO] ℹ️ Instance %d: Reporting %d rendezvous peers (UpdateCount: %d).\n", ni.instanceIndex, len(rendezvousState.Peers), rendezvousState.UpdateCount)
	return C.CString(jsonSuccessResponse(responsePayload)) // Caller frees.
}

// GetNodeAddresses is the C-exported wrapper for goGetNodeAddresses.
// It handles C-Go type conversions and JSON marshaling.
//
//export GetNodeAddresses
func GetNodeAddresses(
	instanceIndexC C.int,
	peerIDC *C.char,
) (ret *C.char) {
	defer recoverToCString(&ret, "GetNodeAddresses")

	ni, err := getInstance(int(instanceIndexC))
	if err != nil {
		return C.CString(jsonErrorResponse(fmt.Sprintf("Invalid instance index: %d", int(instanceIndexC)), err))
	}
	peerIDStr := C.GoString(peerIDC) // Raw string from C

	var pidForInternalCall peer.ID // This will be peer.ID("") for local

	if peerIDStr == "" || peerIDStr == ni.host.ID().String() {
		// Convention: Empty peer.ID ("") passed to goGetNodeAddresses means "local node".
		pidForInternalCall = "" // This is peer.ID("")
	} else {
		pidForInternalCall, err = peer.Decode(peerIDStr)
		if err != nil {
			errMsg := fmt.Sprintf("Instance %d: Failed to decode peer ID '%s'", ni.instanceIndex, peerIDStr)
			return C.CString(jsonErrorResponse(errMsg, err))
		}
	}

	// Call the internal Go function with the resolved peer.ID or empty peer.ID for local
	multiaddrs, err := goGetNodeAddresses(ni, pidForInternalCall)
	if err != nil {
		return C.CString(jsonErrorResponse(err.Error(), nil))
	}

	// We must translate the multiaddrs to strings for the Python boundary
	var addresses []string
	for _, addr := range multiaddrs {
		addresses = append(addresses, addr.String())
	}

	return C.CString(jsonSuccessResponse(addresses))
}

// GetReachability returns the node's current AutoNAT reachability as a boolean. For a
// ForcePublic node this is the seeded true; otherwise it reflects the latest
// EvtLocalReachabilityChanged verdict kept live by handleReachabilityEvents.
// Success: {"state":"Success","message":true|false}. Free the result with FreeString.
//
//export GetReachability
func GetReachability(instanceIndexC C.int) (ret *C.char) {
	defer recoverToCString(&ret, "GetReachability")

	ni, err := getInstance(int(instanceIndexC))
	if err != nil {
		return C.CString(jsonErrorResponse(fmt.Sprintf("Invalid instance index: %d", int(instanceIndexC)), err))
	}
	return C.CString(jsonSuccessResponse(ni.getIsPublic()))
}

// GetWebRTCConnections returns a JSON array of all peers that currently have
// an active WebRTC DataChannel with this node instance.
//
// Each element: {"peer_id": "...", "state": "open"|"other", "path": "direct"|"turn"|"unknown"},
// path being what the selected candidate pair runs on (a TURN allocation or not).
// The caller MUST free the returned string with FreeString.
//
//export GetWebRTCConnections
func GetWebRTCConnections(instanceIndexC C.int) (ret *C.char) {
	defer recoverToCString(&ret, "GetWebRTCConnections")
	ni, err := getInstance(int(instanceIndexC))
	if err != nil {
		return C.CString(jsonErrorResponse(fmt.Sprintf("Invalid instance index: %d", int(instanceIndexC)), err))
	}

	type entry struct {
		PeerID string `json:"peer_id"`
		State  string `json:"state"`
		Path   string `json:"path"`
	}

	ni.webrtcMutex.RLock()
	result := make([]entry, 0, len(ni.webrtcConnections))
	for pid, conn := range ni.webrtcConnections {
		stateStr := "other"
		if conn.dc != nil && conn.dc.ReadyState() == pwebrtc.DataChannelStateOpen {
			stateStr = "open"
		}
		path := "unknown"
		if conn.pc != nil {
			path, _, _ = strings.Cut(webRTCPath(conn.pc), " ")
		}
		result = append(result, entry{PeerID: pid.String(), State: stateStr, Path: path})
	}
	ni.webrtcMutex.RUnlock()

	return C.CString(jsonSuccessResponse(result))
}

// UpdateICEConfig updates the (pointer to the) ICE configuration, useful when updating the list of TURN servers
//
//export UpdateICEConfig
func UpdateICEConfig(instanceIndexC C.int, configJSONC *C.char) *C.char {
	instanceIndex := int(instanceIndexC)
	ni, err := getInstance(instanceIndex)
	if err != nil {
		return C.CString(jsonErrorResponse(
			fmt.Sprintf("Instance %d not found", instanceIndex), err))
	}

	var patch struct {
		STUNServers *[]string     `json:"stun_servers,omitempty"`
		TURNServers *[]TURNServer `json:"turn_servers,omitempty"`
	}
	if err := json.Unmarshal([]byte(C.GoString(configJSONC)), &patch); err != nil {
		return C.CString(jsonErrorResponse(
			fmt.Sprintf("Instance %d: invalid ICE config JSON", instanceIndex), err))
	}

	ni.iceConfigMu.Lock()
	cur := ni.iceConfig
	if cur == nil {
		cur = &ICEConfig{}
	}
	next := &ICEConfig{
		STUNServers: cur.STUNServers,
		TURNServers: cur.TURNServers,
	}
	if patch.STUNServers != nil {
		next.STUNServers = *patch.STUNServers
	}
	if patch.TURNServers != nil {
		next.TURNServers = *patch.TURNServers
	}
	ni.iceConfig = next
	ni.iceConfigMu.Unlock()

	logger.Debugf("[GO] 🔄 Instance %d: ICE config updated (%d STUN, %d TURN)\n",
		instanceIndex, len(next.STUNServers), len(next.TURNServers))
	return C.CString(jsonSuccessResponse(map[string]any{"updated": true}))
}

// SendMessageToPeer sends a message either directly to a specific peer or broadcasts it via PubSub for a specific instance.
// Parameters:
//   - instanceIndexC (C.int): The index of the node instance.
//   - channelC (*C.char): Use the unique channel as defined above in the Message struct.
//   - dataC (*C.char): A pointer to the raw byte data of the message payload.
//   - lengthC (C.int): The length of the data buffer pointed to by `data`.
//
// Returns:
//   - *C.char: A JSON string with {"state": "Success/Error", "message": "..."}.
//   - IMPORTANT: The caller MUST free this string using FreeString.
//
//export SendMessageToPeer
func SendMessageToPeer(
	instanceIndexC C.int,
	channelC *C.char,
	dataC *C.char,
	lengthC C.int,
) (ret *C.char) {
	defer recoverToCString(&ret, "SendMessageToPeer")

	ni, err := getInstance(int(instanceIndexC))
	if err != nil {
		return C.CString(jsonErrorResponse(fmt.Sprintf("Invalid instance index: %d", int(instanceIndexC)), err))
	}

	// Convert C inputs. The data is read in place (borrowed, valid during this call only): a
	// direct message copies it once into what it queues; a broadcast takes its own copy.
	goChannel := C.GoString(channelC)
	borrowed := unsafe.Slice((*byte)(unsafe.Pointer(dataC)), int(lengthC))

	// --- Branch: Broadcast or Direct Send ---
	if strings.Contains(goChannel, "::ps:") {
		goData := C.GoBytes(unsafe.Pointer(dataC), C.int(lengthC))
		// --- Broadcast via specific PubSub Topic ---
		instancePubsub := ni.pubsub
		if instancePubsub == nil {
			// PubSub not initialized, cannot broadcast
			return C.CString(jsonErrorResponse("PubSub not initialized, cannot broadcast", nil))
		}

		ni.pubsubMutex.Lock()
		topic, exists := ni.topics[goChannel]
		if !exists {
			var err error
			logger.Debugf("[GO]   - Instance %d: Joining PubSub topic '%s' for sending.\n", ni.instanceIndex, goChannel)
			topic, err = instancePubsub.Join(goChannel) // ps is instancePubsub
			if err != nil {
				ni.pubsubMutex.Unlock()
				// Failed to join PubSub topic
				return C.CString(jsonErrorResponse(fmt.Sprintf("Failed to join PubSub topic '%s'", goChannel), err))
			}
			ni.topics[goChannel] = topic
			logger.Debugf("[GO] ✅ Instance %d: Joined PubSub topic: %s for publishing.\n", ni.instanceIndex, goChannel)
		}
		ni.pubsubMutex.Unlock()

		// Directly publish the raw Protobuf payload.
		if err := topic.Publish(ni.ctx, goData); err != nil {
			// Failed to publish to topic
			return C.CString(jsonErrorResponse(fmt.Sprintf("Failed to publish to topic '%s'", goChannel), err))
		}
		logger.Infof("[GO] 🌍 Instance %d: Broadcast to topic '%s' (%d bytes)\n", ni.instanceIndex, goChannel, len(goData))
		return C.CString(jsonSuccessResponse(fmt.Sprintf("Message broadcast to topic %s", goChannel)))

	} else if strings.Contains(goChannel, "::dm:") {
		// --- Direct Peer-to-Peer Message Sending (Persistent Stream Logic) ---
		receiverChannelIDStr := strings.Split(goChannel, "::dm:")[1] // Extract the receiver's channel ID from the format "dm:<peerID>-<channelSpecifier>"
		peerIDStr := strings.Split(receiverChannelIDStr, "-")[0]
		pid, err := peer.Decode(peerIDStr)
		if err != nil {
			// Invalid peer ID format
			return C.CString(jsonErrorResponseWithCode("Invalid peer ID format in channel string", SendCodeInvalidPeer, err))
		}

		// A library that ConfigureSendQueues never configured sends as before the queues,
		// waiting for the write.
		if ni.sendStore == nil {
			return C.CString(sendDirectMessageNow(ni, pid, goChannel, borrowed))
		}

		// Only queued here: the writer of the queue of the peer does the rest (the choice
		// between the WebRTC DataChannel and the chat stream, the dial, the write), so the
		// call returns at once whatever the state of the peer. Success means "queued", with
		// the sequence number of the message; a full queue refuses with code queue_full.
		seq, code, message, err := queueDirectMessage(ni, pid, goChannel, borrowed)
		if code != "" {
			return C.CString(jsonErrorResponseWithCode(message, code, err))
		}
		return C.CString(jsonSuccessResponseWithSeq(message, seq))
	} else {
		// Invalid channel format
		return C.CString(jsonErrorResponse(fmt.Sprintf("Invalid channel format '%s'", goChannel), nil))
	}
}

// SendFileMessageToPeer queues a file message for a peer (see file.go): a message whose FILE
// samples travel next to it, read from disk while they are written.
// Parameters:
//   - instanceIndexC (C.int): The index of the node instance.
//   - channelC (*C.char): The direct-message channel ("...::dm:<peer id>-...").
//   - dataC (*C.char), lengthC (C.int): The message (its FILE samples with no content).
//   - filesJSONC (*C.char): JSON [{"key": sample name, "path": file}, ...].
//
// Returns:
//   - *C.char: as SendMessageToPeer (the sequence number when queued); the error code
//     no_file_stream when the peer does not take file messages (the caller then sends the
//     files in memory), too_large above a limit, queue_full.
//   - IMPORTANT: The caller MUST free the returned C string using `FreeString`.
//
//export SendFileMessageToPeer
func SendFileMessageToPeer(
	instanceIndexC C.int,
	channelC *C.char,
	dataC *C.char,
	lengthC C.int,
	filesJSONC *C.char,
) (ret *C.char) {
	defer recoverToCString(&ret, "SendFileMessageToPeer")

	ni, err := getInstance(int(instanceIndexC))
	if err != nil {
		return C.CString(jsonErrorResponse(fmt.Sprintf("Invalid instance index: %d", int(instanceIndexC)), err))
	}
	channel := C.GoString(channelC)
	if !strings.Contains(channel, "::dm:") {
		return C.CString(jsonErrorResponse(fmt.Sprintf("Invalid direct-message channel '%s'", channel), nil))
	}
	pid, err := peer.Decode(strings.Split(strings.Split(channel, "::dm:")[1], "-")[0])
	if err != nil {
		return C.CString(jsonErrorResponseWithCode("Invalid peer ID format in channel string", SendCodeInvalidPeer, err))
	}
	var files []fileRef
	if err := json.Unmarshal([]byte(C.GoString(filesJSONC)), &files); err != nil {
		return C.CString(jsonErrorResponse("Invalid files JSON", err))
	}
	data := C.GoBytes(unsafe.Pointer(dataC), C.int(lengthC))
	seq, code, message, err := queueFileMessage(ni, pid, channel, data, files)
	if code != "" {
		return C.CString(jsonErrorResponseWithCode(message, code, err))
	}
	return C.CString(jsonSuccessResponseWithSeq(message, seq))
}

// SubscribeToTopic joins a PubSub topic and starts listening for messages for a specific instance.
// Parameters:
//   - instanceIndexC (C.int): The index of the node instance.
//   - channelC (*C.char): The Channel associated to the topic to subscribe to.
//
// Returns:
//   - *C.char: A JSON string indicating success or failure.
//     Structure: `{"state":"Success", "message":"Subscribed to topic ..."}` or `{"state":"Error", "message":"..."}`.
//   - IMPORTANT: The caller MUST free the returned C string using `FreeString`.
//
//export SubscribeToTopic
func SubscribeToTopic(
	instanceIndexC C.int,
	channelC *C.char,
) (ret *C.char) {
	defer recoverToCString(&ret, "SubscribeToTopic")

	ni, err := getInstance(int(instanceIndexC))
	if err != nil {
		return C.CString(jsonErrorResponse(fmt.Sprintf("Invalid instance index: %d", int(instanceIndexC)), err))
	}

	// Convert C string input to Go string.
	channel := C.GoString(channelC)
	logger.Debugf("[GO] <sub> Instance %d: Attempting to subscribe to topic: %s\n", ni.instanceIndex, channel)

	// Get instance-specific state and mutex
	instancePubsub := ni.pubsub
	if ni.host == nil || instancePubsub == nil {
		return C.CString(jsonErrorResponse(
			fmt.Sprintf("Instance %d: Host or PubSub not initialized", ni.instanceIndex), nil,
		))
	}

	// Lock the mutex for safe access to the shared topics and subscriptions maps for this instance.
	ni.pubsubMutex.Lock()
	defer ni.pubsubMutex.Unlock() // Ensure mutex is unlocked when function returns.

	// Check if already subscribed to this topic for this instance.
	if _, exists := ni.subscriptions[channel]; exists {
		logger.Debugf("[GO] <sub> Instance %d: Already subscribed to topic: %s\n", ni.instanceIndex, channel)
		// Return success, indicating the desired state is already met.
		return C.CString(jsonSuccessResponse(
			fmt.Sprintf("Instance %d: Already subscribed to topic %s", ni.instanceIndex, channel),
		)) // Caller frees.
	}

	// If the channel ends with ":rv", it indicates a rendezvous topic, so we remove other ones
	// from the instanceTopics and instanceSubscriptions list, and we clean the rendezvousDiscoveredPeersInstances.
	if strings.HasSuffix(channel, ":rv") {
		logger.Debugf("  - Instance %d: Joining rendezvous topic '%s'. Cleaning up previous rendezvous state.\n", ni.instanceIndex, channel)
		// Remove all existing rendezvous topics and subscriptions for this instance.
		for existingChannel := range ni.topics {
			if strings.HasSuffix(existingChannel, ":rv") {
				logger.Debugf("  - Instance %d: Removing existing rendezvous topic '%s' from instance state.\n", ni.instanceIndex, existingChannel)

				// Close the topic handle if it exists.
				if topic, exists := ni.topics[existingChannel]; exists {
					if err := topic.Close(); err != nil {
						logger.Warnf("⚠️ Instance %d: Error closing topic handle for '%s': %v (proceeding with map cleanup)\n", ni.instanceIndex, existingChannel, err)
					}
					delete(ni.topics, existingChannel)
				}

				// Remove the subscription if it exists.
				if sub, exists := ni.subscriptions[existingChannel]; exists {
					sub.Cancel()                              // Cancel the subscription
					delete(ni.subscriptions, existingChannel) // Remove from map
				}

				// Also clean up rendezvous discovered peers for this instance.
				logger.Debugf("  - Instance %d: Resetting rendezvous state for new topic '%s'.\n", ni.instanceIndex, channel)
				ni.rendezvousMutex.Lock()
				ni.rendezvousState = nil
				ni.rendezvousMutex.Unlock()
			}
		}
		logger.Debugf("  - Instance %d: Cleaned up previous rendezvous state.\n", ni.instanceIndex)
	}

	// --- Join the Topic ---
	// Get a handle for the topic. `Join` creates the topic if it doesn't exist locally
	// and returns a handle. It's safe to call Join multiple times; it's idempotent.
	// We store the handle primarily for potential future publishing from this node.
	topic, err := instancePubsub.Join(channel)
	if err != nil {
		errMsg := fmt.Sprintf("Instance %d: Failed to join topic '%s'", ni.instanceIndex, channel)
		return C.CString(jsonErrorResponse(errMsg, err)) // Caller frees.
	}
	// Store the topic handle in the map for this instance.
	ni.topics[channel] = topic
	logger.Debugf("[GO]   - Instance %d: Obtained topic handle for: %s\n", ni.instanceIndex, channel)

	// --- Subscribe to the Topic ---
	// Create an actual subscription to receive messages from the topic.
	sub, err := topic.Subscribe()
	if err != nil {
		// Close the newly created topic handle.
		err := topic.Close()
		if err != nil {
			// Log error but proceed with cleanup.
			logger.Warnf("[GO] ⚠️ Instance %d: Error closing topic handle for '%s': %v (proceeding with map cleanup)\n", ni.instanceIndex, channel, err)
		}
		// Remove the topic handle from our local map for this instance.
		delete(ni.topics, channel)
		errMsg := fmt.Sprintf("Instance %d: Failed to subscribe to topic '%s' after joining", ni.instanceIndex, channel)
		return C.CString(jsonErrorResponse(errMsg, err)) // Caller frees.
	}
	// Store the subscription object in the map for this instance.
	ni.subscriptions[channel] = sub
	logger.Debugf("[GO]   - Instance %d: Created subscription object for: %s\n", ni.instanceIndex, channel)

	// --- Start Listener Goroutine ---
	// Launch a background goroutine that will continuously read messages
	// from this new subscription and add them to the message buffer for this instance.
	// Pass the instance index, subscription object, and topic name (for logging).
	go readFromSubscription(ni, sub)

	logger.Debugf("[GO] ✅ Instance %d: Subscribed successfully to topic: %s and started listener.\n", ni.instanceIndex, channel)
	return C.CString(jsonSuccessResponse(
		fmt.Sprintf("Instance %d: Subscribed to topic %s", ni.instanceIndex, channel),
	)) // Caller frees.
}

// UnsubscribeFromTopic cancels an active PubSub subscription and cleans up related resources for a specific instance.
// Parameters:
//   - instanceIndexC (C.int): The index of the node instance.
//   - channelC (*C.char): The Channel associated to the topic to unsubscribe from.
//
// Returns:
//   - *C.char: A JSON string indicating success or failure.
//     Structure: `{"state":"Success", "message":"Unsubscribed from topic ..."}` or `{"state":"Error", "message":"..."}`.
//   - IMPORTANT: The caller MUST free the returned C string using `FreeString`.
//
//export UnsubscribeFromTopic
func UnsubscribeFromTopic(
	instanceIndexC C.int,
	channelC *C.char,
) (ret *C.char) {
	defer recoverToCString(&ret, "UnsubscribeFromTopic")

	ni, err := getInstance(int(instanceIndexC))
	if err != nil {
		// If instance is already gone, we can consider it "unsubscribed".
		// NOTE: ni is nil here, so log/return the raw C index, never ni.instanceIndex.
		idx := int(instanceIndexC)
		logger.Warnf("[GO] ⚠️ Instance %d: Unsubscribe called but instance is not ready: %v\n", idx, err)
		return C.CString(jsonSuccessResponse(fmt.Sprintf("Instance %d: Not subscribed (instance not running)", idx)))
	}

	// Convert C string input to Go string.
	channel := C.GoString(channelC)
	logger.Debugf("[GO] </sub> Instance %d: Attempting to unsubscribe from topic: %s\n", ni.instanceIndex, channel)

	// Lock the mutex for write access to shared maps for this instance.
	ni.pubsubMutex.Lock()
	defer ni.pubsubMutex.Unlock()

	// --- Cancel the Subscription ---
	// Find the subscription object in the map for this instance.
	sub, subExists := ni.subscriptions[channel]
	if !subExists {
		logger.Warnf("[GO] </sub> Instance %d: Not currently subscribed to topic: %s (or already unsubscribed)\n", ni.instanceIndex, channel)
		// Also remove potential stale topic handle if subscription is gone.
		delete(ni.topics, channel)
		return C.CString(jsonSuccessResponse(
			fmt.Sprintf("Instance %d: Not currently subscribed to topic %s", ni.instanceIndex, channel),
		)) // Caller frees.
	}

	// Cancel the subscription. This signals the associated `readFromSubscription` goroutine
	// (waiting on `sub.Next()`) to stop by causing `sub.Next()` to return an error (usually `ErrSubscriptionCancelled`).
	// It also cleans up internal PubSub resources related to this subscription.
	sub.Cancel()
	// Remove the subscription entry from our local map for this instance.
	delete(ni.subscriptions, channel)
	logger.Debugf("[GO]   - Instance %d: Cancelled subscription object for topic: %s\n", ni.instanceIndex, channel)

	// --- Close the Topic Handle ---
	// Find the corresponding topic handle for this instance. It's good practice to close this as well,
	// although PubSub might manage its lifecycle internally based on subscriptions.
	// Explicit closing ensures resources related to the *handle* (like internal routing state) are released.
	topic, topicExists := ni.topics[channel]
	if topicExists {
		logger.Debugf("[GO]   - Instance %d: Closing topic handle for: %s\n", ni.instanceIndex, channel)
		// Close the topic handle.
		err := topic.Close()
		if err != nil {
			// Log error but proceed with cleanup.
			logger.Warnf("[GO] ⚠️ Instance %d: Error closing topic handle for '%s': %v (proceeding with map cleanup)\n", ni.instanceIndex, channel, err)
		}
		// Remove the topic handle from our local map for this instance.
		delete(ni.topics, channel)
		logger.Debugf("[GO]   - Instance %d: Removed topic handle from local map for topic: %s\n", ni.instanceIndex, channel)
	} else {
		logger.Debugf("[GO]   - Instance %d: No topic handle found in local map for '%s' to close (already removed or possibly never stored?).\n", ni.instanceIndex, channel)
		// Ensure removal from map even if handle wasn't found (e.g., inconsistent state).
		delete(ni.topics, channel)
	}

	// If the channel ends with ":rv", it indicates a rendezvous topic, so we have closed the topic and the sub
	// but we also need to clean the rendezvousDiscoveredPeersInstances.
	if strings.HasSuffix(channel, ":rv") {
		logger.Debugf("  - Instance %d: Unsubscribing from rendezvous topic. Clearing state.\n", ni.instanceIndex)
		ni.rendezvousMutex.Lock()
		ni.rendezvousState = nil
		ni.rendezvousMutex.Unlock()
	}
	logger.Debugf("[GO]   - Instance %d: Cleaned up previous rendezvous state.\n", ni.instanceIndex)

	logger.Infof("[GO] ✅ Instance %d: Unsubscribed successfully from topic: %s\n", ni.instanceIndex, channel)
	return C.CString(jsonSuccessResponse(
		fmt.Sprintf("Instance %d: Unsubscribed from topic %s", ni.instanceIndex, channel),
	)) // Caller frees.
}

// PopMessages retrieves the oldest message from each channel's queue for a specific instance.
// It pops one message per chat/pubsub channel that has messages, and every queued frame of the
// Session-protocol channels, which all the peers of the node share (see MessageStore.popBatch).
// Parameters:
//   - instanceIndexC (C.int): The index of the node instance.
//
// Returns:
//   - *C.char: A JSON string representing a list of the popped messages.
//     Returns `{"state":"Empty"}` if no messages were available in any queue.
//     Returns `{"state":"Error", "message":"..."}` on failure.
//   - IMPORTANT: The caller MUST free the returned C string using `FreeString`.
//
//export PopMessages
func PopMessages(
	instanceIndexC C.int,
) (ret *C.char) {
	defer recoverToCString(&ret, "PopMessages")
	return popMessagesWith(instanceIndexC, "PopMessages", (*MessageStore).popBatch)
}

// PopNetworkMessages is PopMessages for the network pass of a node: every queued
// message of every channel that is not a stream channel (see isStreamChannel), the
// Session protocols included. Same reply as PopMessages.
//
//export PopNetworkMessages
func PopNetworkMessages(
	instanceIndexC C.int,
) (ret *C.char) {
	defer recoverToCString(&ret, "PopNetworkMessages")
	return popMessagesWith(instanceIndexC, "PopNetworkMessages", (*MessageStore).popNetworkBatch)
}

// PopStreamMessages is PopMessages for the tick of a node: the oldest message of every
// stream channel, so that each stream is consumed at the pace of the node's behavior
// (what waits stays in the store). Same reply as PopMessages.
//
//export PopStreamMessages
func PopStreamMessages(
	instanceIndexC C.int,
) (ret *C.char) {
	defer recoverToCString(&ret, "PopStreamMessages")
	return popMessagesWith(instanceIndexC, "PopStreamMessages", (*MessageStore).popStreamBatch)
}

// popMessagesWith pops a batch with the given function and serializes it as the
// binary buffer of PopMessages, or answers with the JSON Empty/Error states.
func popMessagesWith(instanceIndexC C.int, name string, pop func(*MessageStore) []*QueuedMessage) *C.char {
	ni, err := getInstance(int(instanceIndexC))
	if err != nil {
		return C.CString(jsonErrorResponse(fmt.Sprintf("Invalid instance index: %d", int(instanceIndexC)), err))
	}

	// Get the message store for this instance
	store := ni.messageStore
	if store == nil {
		logger.Errorf("[GO] ❌ Instance %d: %s: Message store not initialized.\n", ni.instanceIndex, name)
		return C.CString(jsonErrorResponse(fmt.Sprintf("Instance %d: Message store not initialized", ni.instanceIndex), nil))
	}

	store.mu.Lock() // Lock for the entire operation
	defer store.mu.Unlock()

	if len(store.messagesByChannel) == 0 {
		return C.CString(`{"state":"Empty"}`)
	}
	poppedMessages := pop(store)

	// After iterating, check if we actually popped anything
	if len(poppedMessages) == 0 {
		return C.CString(`{"state":"Empty"}`)
	}

	// Serialize the popped messages as a single binary buffer instead of JSON +
	// base64. This avoids the +33% base64 blow-up and the extra string copies that
	// hurt large image/tensor payloads; the queues already hold raw []byte. Layout
	// (see popBinaryMagic in types.go): [1B magic][uint32 totalBytes][uint32 count]
	// then per message [uint32 fromLen][from][uint32 protoLen][proto][uint32 dataLen][data]
	// [uint32 filesLen][files: JSON [{"key", "path", "size"}] of a file message, else empty].
	// `from` is the textual peer-id (msg.From.String()), matching what the JSON path
	// used to emit and what Python compares against the in-payload sender.
	//
	// The buffer is allocated once with malloc at its exact size and filled in place, so
	// each payload is copied once, into the C heap (a Go buffer then copied with C.CBytes
	// copied it twice, more as the buffer grew). FreeString (C.free) frees it like a
	// C.CString. The leading magic byte distinguishes this from the JSON Empty/Error
	// responses on the Python side.
	froms, files := make([][]byte, len(poppedMessages)), make([][]byte, len(poppedMessages))
	total := 1 + 4 + 4
	for i, msg := range poppedMessages {
		froms[i] = []byte(msg.From.String())
		if len(msg.Files) > 0 {
			files[i], _ = json.Marshal(msg.Files)
		}
		total += 4 + len(froms[i]) + 4 + len(msg.Protocol) + 4 + len(msg.Data) + 4 + len(files[i])
	}
	ptr := C.malloc(C.size_t(total))
	if ptr == nil {
		return C.CString(jsonErrorResponse(fmt.Sprintf("Instance %d: cannot allocate %d bytes for the popped messages", ni.instanceIndex, total), nil))
	}
	out := unsafe.Slice((*byte)(ptr), total)
	out[0] = popBinaryMagic
	binary.BigEndian.PutUint32(out[1:5], uint32(total))
	binary.BigEndian.PutUint32(out[5:9], uint32(len(poppedMessages)))
	off := 9
	put := func(field []byte) {
		binary.BigEndian.PutUint32(out[off:off+4], uint32(len(field)))
		off += 4 + copy(out[off+4:], field)
	}
	for i, msg := range poppedMessages {
		put(froms[i])
		put([]byte(msg.Protocol))
		put(msg.Data)
		put(files[i])
	}
	return (*C.char)(ptr)
}

// DropSendQueue empties the send queue of a peer at once and records it as a
// queue_dropped event with reason "explicit": for Python to call when the peer is purged.
// The writer of the queue stops after the write it may be in (bounded by its deadline).
// Parameters:
//   - instanceIndexC (C.int): The index of the node instance.
//   - peerIDC (*C.char): The peer ID.
//
// Returns:
//   - *C.char: `{"state":"Success","message":<number of messages dropped>}` or `{"state":"Error","message":"..."}`.
//   - IMPORTANT: The caller MUST free the returned C string using `FreeString`.
//
//export DropSendQueue
func DropSendQueue(
	instanceIndexC C.int,
	peerIDC *C.char,
) (ret *C.char) {
	defer recoverToCString(&ret, "DropSendQueue")

	ni, err := getInstance(int(instanceIndexC))
	if err != nil {
		return C.CString(jsonErrorResponse(fmt.Sprintf("Invalid instance index: %d", int(instanceIndexC)), err))
	}
	pid, err := peer.Decode(C.GoString(peerIDC))
	if err != nil {
		return C.CString(jsonErrorResponseWithCode("Invalid peer ID", SendCodeInvalidPeer, err))
	}
	// The message under reassembly from that peer goes too
	if ni.reassembly != nil {
		ni.reassembly.Drop(pid)
	}
	if ni.sendStore == nil {
		return C.CString(jsonSuccessResponse(0))
	}
	return C.CString(jsonSuccessResponse(ni.sendStore.Drop(pid)))
}

// CancelSend stops one message of the send queue of a peer, because its receiver asked so
// (its Session's STOP_SENDING): a message still waiting is taken out at once, the one being
// written stops before its next chunk. Either way a queue_dropped event of that seq says
// "receiver_stopped" (see SendStore.StopMessage).
// Parameters:
//   - instanceIndexC (C.int): The index of the node instance.
//   - peerIDC (*C.char): The peer ID (the receiver).
//   - seqC (C.ulonglong): The sequence number of the message in the queue of that peer.
//
// Returns:
//   - *C.char: `{"state":"Success","message":<true when the message was in the queue>}` or `{"state":"Error","message":"..."}`.
//   - IMPORTANT: The caller MUST free the returned C string using `FreeString`.
//
//export CancelSend
func CancelSend(
	instanceIndexC C.int,
	peerIDC *C.char,
	seqC C.ulonglong,
) (ret *C.char) {
	defer recoverToCString(&ret, "CancelSend")

	ni, err := getInstance(int(instanceIndexC))
	if err != nil {
		return C.CString(jsonErrorResponse(fmt.Sprintf("Invalid instance index: %d", int(instanceIndexC)), err))
	}
	pid, err := peer.Decode(C.GoString(peerIDC))
	if err != nil {
		return C.CString(jsonErrorResponseWithCode("Invalid peer ID", SendCodeInvalidPeer, err))
	}
	if ni.sendStore == nil {
		return C.CString(jsonSuccessResponse(false))
	}
	return C.CString(jsonSuccessResponse(ni.sendStore.StopMessage(pid, uint64(seqC))))
}

// SetPeerCapabilities records what a peer can receive, as its Session told Python: the
// capability bits of its HELLO / HELLO_ACK and the largest message its profile accepts.
// The writer of its queue then sends a message larger than a chunk as chunk frames if
// the peer has CAP_CHUNKED_FRAMES (chunked.go), and refuses one above its maximum.
// Parameters:
//   - instanceIndexC (C.int): The index of the node instance.
//   - peerIDC (*C.char): The peer ID.
//   - capsC (C.uint): The capability bits.
//   - maxMessageSizeC (C.longlong): The largest message it accepts (0: no limit, -1: unknown).
//   - maxFileSizeC (C.longlong): The largest file it accepts in a file message (0: no limit).
//
// Returns:
//   - *C.char: `{"state":"Success",...}` or `{"state":"Error","message":"..."}`.
//   - IMPORTANT: The caller MUST free the returned C string using `FreeString`.
//
//export SetPeerCapabilities
func SetPeerCapabilities(
	instanceIndexC C.int,
	peerIDC *C.char,
	capsC C.uint,
	maxMessageSizeC C.longlong,
	maxFileSizeC C.longlong,
) (ret *C.char) {
	defer recoverToCString(&ret, "SetPeerCapabilities")

	ni, err := getInstance(int(instanceIndexC))
	if err != nil {
		return C.CString(jsonErrorResponse(fmt.Sprintf("Invalid instance index: %d", int(instanceIndexC)), err))
	}
	pid, err := peer.Decode(C.GoString(peerIDC))
	if err != nil {
		return C.CString(jsonErrorResponseWithCode("Invalid peer ID", SendCodeInvalidPeer, err))
	}
	ni.setPeerLimits(pid, uint32(capsC), int64(maxMessageSizeC), int64(maxFileSizeC))
	return C.CString(jsonSuccessResponse("Peer capabilities recorded."))
}

// PopSendEvents returns the events of the send queues recorded since the last call,
// oldest first (see SendEvent in sendqueue.go for the fields of each type).
// Parameters:
//   - instanceIndexC (C.int): The index of the node instance.
//
// Returns:
//   - *C.char: `{"state":"Success","message":[{"type":"written","peer_id":"...","seq":7,"time":...}, ...]}`,
//     `{"state":"Empty"}` when there is none, or `{"state":"Error","message":"..."}`.
//   - IMPORTANT: The caller MUST free the returned C string using `FreeString`.
//
//export PopSendEvents
func PopSendEvents(
	instanceIndexC C.int,
) (ret *C.char) {
	defer recoverToCString(&ret, "PopSendEvents")

	ni, err := getInstance(int(instanceIndexC))
	if err != nil {
		return C.CString(jsonErrorResponse(fmt.Sprintf("Invalid instance index: %d", int(instanceIndexC)), err))
	}
	if ni.sendStore == nil {
		return C.CString(`{"state":"Empty"}`)
	}
	events := ni.sendStore.PopEvents()
	if len(events) == 0 {
		return C.CString(`{"state":"Empty"}`)
	}
	return C.CString(jsonSuccessResponse(events))
}

// CloseNode gracefully shuts down the libp2p host, cancels subscriptions, closes connections,
// and cleans up all associated resources.
// Parameters:
//   - instanceIndexC (C.int): The index of the node instance. If -1, closes all initialized instances.
//
// Returns:
//   - *C.char: A JSON string indicating the result of the closure attempt.
//     Structure: `{"state":"Success", "message":"Node closed successfully"}` or `{"state":"Error", "message":"Error closing host: ..."}`.
//     If closing all, the message will summarize the results.
//   - IMPORTANT: The caller MUST free the returned C string using `FreeString`.
//
//export CloseNode
func CloseNode(
	instanceIndexC C.int,
) (ret *C.char) {
	defer recoverToCString(&ret, "CloseNode")

	instanceIndex := int(instanceIndexC)

	if instanceIndex == -1 {
		logger.Debugf("[GO] 🛑 Closing all initialized instances of this node...")
		successCount := 0
		errorCount := 0
		var errorMessages []string

		// acquire the global lock
		globalInstanceMutex.Lock()
		defer globalInstanceMutex.Unlock()

		for i, ni := range allInstances {
			if ni != nil {
				logger.Debugf("[GO] 🛑 Attempting to close instance %d...\n", i)

				err := ni.Close()     // Call the new method
				allInstances[i] = nil // Remove from slice

				if err != nil {
					errorCount++
					errorMessages = append(errorMessages, fmt.Sprintf("Instance %d: %v", i, err))
					logger.Errorf("[GO] ❌ Instance %d: Close failed: %v\n", i, err)
				} else {
					successCount++
					logger.Debugf("[GO] ✅ Instance %d: Closed successfully.\n", i)
				}
			}
		}

		summaryMsg := fmt.Sprintf("Closed %d nodes successfully, %d failed.", successCount, errorCount)
		if errorCount > 0 {
			logger.Errorf("[GO] ❌ Errors encountered during batch close:\n")
			for _, msg := range errorMessages {
				logger.Errorf(msg)
			}
			return C.CString(jsonErrorResponse(summaryMsg, fmt.Errorf("details: %v", errorMessages)))
		}

		logger.Infof("[GO] 🛑 All initialized nodes closed.")
		return C.CString(jsonSuccessResponse(summaryMsg))

	} else {
		if instanceIndex < 0 || instanceIndex >= maxInstances {
			err := fmt.Errorf("invalid instance index: %d. Must be between 0 and %d", instanceIndex, maxInstances-1)
			return C.CString(jsonErrorResponse("Invalid instance index for single close", err)) // Caller frees.
		}

		globalInstanceMutex.Lock()
		defer globalInstanceMutex.Unlock()

		instance := allInstances[instanceIndex]
		if instance == nil {
			logger.Debugf("[GO] ℹ️ Instance %d: Node was already closed.\n", instanceIndex)
			return C.CString(jsonSuccessResponse(fmt.Sprintf("Instance %d: Node was already closed", instanceIndex)))
		}

		err := instance.Close()
		allInstances[instanceIndex] = nil

		if err != nil {
			return C.CString(jsonErrorResponse(fmt.Sprintf("Instance %d: Error closing host", instanceIndex), err))
		}

		logger.Infof("[GO] 🛑 Instance %d: Node closed successfully.\n", instanceIndex)
		return C.CString(jsonSuccessResponse(fmt.Sprintf("Instance %d: Node closed successfully", instanceIndex)))
	}
}

// buildSourceHash is the hash of the Go sources this library was built from. setup.py sets it at
// link time (-ldflags "-X main.buildSourceHash=..."), so that the Python loader can tell whether the
// library it loaded matches the sources next to it; a plain `go build` leaves it at "unknown".
var buildSourceHash = "unknown"

// UnailibBuildHash returns buildSourceHash. The caller MUST free the result with FreeString.
//
//export UnailibBuildHash
func UnailibBuildHash() *C.char {
	return C.CString(buildSourceHash)
}

// FreeString is called from the C/Python side to release the memory allocated by Go
// when returning a `*C.char` (via `C.CString`).
// Parameters:
//   - s (*C.char): The pointer to the C string previously returned by an exported Go function.
//
//export FreeString
func FreeString(
	s *C.char,
) {

	// Check for NULL pointer before attempting to free.
	if s != nil {
		C.free(unsafe.Pointer(s)) // Use C.free via unsafe.Pointer to release the memory.
	}
}

// FreeInt is provided for completeness but is generally **NOT** needed if Go functions
// only return `C.int` (by value). It would only be necessary if a Go function manually
// allocated memory for a C integer (`*C.int`) and returned the pointer, which is uncommon.
// Parameters:
//   - i (*C.int): The pointer to the C integer previously allocated and returned by Go.
//
//export FreeInt
func FreeInt(
	i *C.int,
) {

	// Check for NULL pointer.
	if i != nil {
		logger.Warnf("[GO] ⚠️ FreeInt called - Ensure a *C.int pointer was actually allocated and returned from Go (this is unusual).")
		C.free(unsafe.Pointer(i)) // Free the memory if it was indeed allocated.
	}
}

// main is the entry point for a Go executable.
func main() {
	// This message will typically only be seen if you run `go run lib.go`
	// or build and run as a standard executable, NOT when used as a shared library.
	logger.Debugf("[GO] libp2p Go library main function (not executed in c-shared library mode)")
}
