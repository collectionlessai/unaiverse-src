//go:build !android

package main

import ma "github.com/multiformats/go-multiaddr"

// withOwnAddrs does nothing: here go-libp2p finds the addresses by itself.
func withOwnAddrs(inner func([]ma.Multiaddr) []ma.Multiaddr) func([]ma.Multiaddr) []ma.Multiaddr {
	return inner
}
