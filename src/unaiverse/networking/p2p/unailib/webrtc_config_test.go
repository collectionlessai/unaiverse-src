// Tests of the ICE servers of the /webrtc transport.
package main

import "testing"

// Without TURN the list has STUN alone: the STUN servers of the config, and each TURN server
// as the STUN server it also is, with no credential. A config that names no STUN server
// gets the public ones next to its TURN server, each once. With TURN it is the one of the
// config.
func TestICEServersWithAndWithoutTURN(t *testing.T) {
	prev := defaultSTUNServers
	defaultSTUNServers = []string{"stun:default.example:3478"}
	t.Cleanup(func() { defaultSTUNServers = prev })
	urlsOf := func(cfg *ICEConfig, withTURN bool) ([]string, bool) {
		var urls []string
		credentials := false
		for _, server := range getWebRTCConfig(&NodeInstance{iceConfig: cfg}, withTURN).ICEServers {
			urls = append(urls, server.URLs...)
			credentials = credentials || server.Username != "" || server.Credential != nil
		}
		return urls, credentials
	}
	turn := TURNServer{
		URLs:     []string{"turn:turn.example:3478", "turn:turn.example:3478?transport=tcp", "turns:turn.example:5349", "stun:turn.example:3478"},
		Username: "user", Credential: "secret",
	}
	both := &ICEConfig{STUNServers: []string{"stun:stun.example:3478"}, TURNServers: []TURNServer{turn}}
	turnOnly := &ICEConfig{TURNServers: []TURNServer{turn}}

	if urls, credentials := urlsOf(both, false); credentials ||
		!sameStrings(urls, []string{"stun:stun.example:3478", "stun:turn.example:3478", "stun:turn.example:5349"}) {
		t.Errorf("without TURN: %v (credentials: %v)", urls, credentials)
	}
	if urls, credentials := urlsOf(turnOnly, false); credentials ||
		!sameStrings(urls, []string{"stun:turn.example:3478", "stun:turn.example:5349", "stun:default.example:3478"}) {
		t.Errorf("without TURN of a config with TURN alone: %v (credentials: %v)", urls, credentials)
	}
	// A public server that the config already reaches through its TURN entry is not listed twice.
	sameServer := &ICEConfig{TURNServers: []TURNServer{{URLs: []string{"turn:default.example:3478"}, Username: "user", Credential: "secret"}}}
	if urls, _ := urlsOf(sameServer, false); !sameStrings(urls, []string{"stun:default.example:3478"}) {
		t.Errorf("without TURN of a config whose TURN server is a public STUN one: %v", urls)
	}
	// With TURN nothing is added.
	if urls, _ := urlsOf(turnOnly, true); !sameStrings(urls, turn.URLs) {
		t.Errorf("with TURN of a config with TURN alone: %v", urls)
	}
	if urls, credentials := urlsOf(both, true); !credentials ||
		!sameStrings(urls, append([]string{"stun:stun.example:3478"}, turn.URLs...)) {
		t.Errorf("with TURN: %v (credentials: %v)", urls, credentials)
	}
	for _, withTURN := range []bool{false, true} {
		if urls, _ := urlsOf(nil, withTURN); !sameStrings(urls, defaultSTUNServers) {
			t.Errorf("no config, TURN %v: %v", withTURN, urls)
		}
	}
}
