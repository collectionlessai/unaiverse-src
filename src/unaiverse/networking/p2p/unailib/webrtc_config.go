// The ICE servers of the /webrtc transport.
package main

import (
	"slices"
	"strings"

	pwebrtc "github.com/pion/webrtc/v4"
)

// getWebRTCConfig builds a pion WebRTC configuration from the node's stored ICE config.
// Falls back to the public STUN servers when no config is present. Without turn it has no
// TURN server, with it the whole list.
func getWebRTCConfig(ni *NodeInstance, turn bool) pwebrtc.Configuration {
	ni.iceConfigMu.RLock()
	cfg := ni.iceConfig
	ni.iceConfigMu.RUnlock()
	if cfg != nil && (len(cfg.STUNServers) > 0 || len(cfg.TURNServers) > 0) {
		if !turn {
			urls := stunURLs(cfg)
			// The root server gives a node its TURN server and no STUN server. The
			// reflexive address must not hang on that one server answering, so the
			// public ones are asked too.
			if len(cfg.STUNServers) == 0 {
				for _, url := range defaultSTUNServers {
					if !slices.Contains(urls, url) {
						urls = append(urls, url)
					}
				}
			}
			return pwebrtc.Configuration{ICEServers: []pwebrtc.ICEServer{{URLs: urls}}}
		}
		var STUNServers []pwebrtc.ICEServer
		if len(cfg.STUNServers) > 0 {
			STUNServers = append(STUNServers, pwebrtc.ICEServer{URLs: cfg.STUNServers})
		}
		for _, t := range cfg.TURNServers {
			STUNServers = append(STUNServers, pwebrtc.ICEServer{
				URLs:           t.URLs,
				Username:       t.Username,
				Credential:     t.Credential,
				CredentialType: pwebrtc.ICECredentialTypePassword,
			})
		}
		return pwebrtc.Configuration{ICEServers: STUNServers}
	}
	return pwebrtc.Configuration{
		ICEServers: []pwebrtc.ICEServer{
			{URLs: defaultSTUNServers},
		},
	}
}

// stunURLs returns the servers of an ICE config as STUN servers alone: its STUN URLs, and
// each TURN URL turned into the STUN URL of the same server. A TURN server answers STUN
// requests too, and with a TURN URL in the list pion already asks it for the reflexive
// address: a node whose config holds its TURN credentials and nothing else (what the root
// server gives) keeps that address in an offer without TURN, and gets no relay candidate.
func stunURLs(cfg *ICEConfig) []string {
	urls := append([]string(nil), cfg.STUNServers...)
	for _, t := range cfg.TURNServers {
		for _, url := range t.URLs {
			scheme, rest, _ := strings.Cut(url, ":")
			if strings.EqualFold(scheme, "turn") || strings.EqualFold(scheme, "turns") {
				server, _, _ := strings.Cut(rest, "?")
				url = "stun:" + server
			}
			if !slices.Contains(urls, url) {
				urls = append(urls, url)
			}
		}
	}
	return urls
}
