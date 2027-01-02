package main

import (
	"net"
	"slices"

	ma "github.com/multiformats/go-multiaddr"
	manet "github.com/multiformats/go-multiaddr/net"
	"github.com/wlynxg/anet"
)

// withOwnAddrs adds the addresses of the phone. Since Android 11 a program that asks for them as Go does is refused, so
// go-libp2p finds only the one of the phone with itself: each of those is announced on the real ones too.
func withOwnAddrs(inner func([]ma.Multiaddr) []ma.Multiaddr) func([]ma.Multiaddr) []ma.Multiaddr {
	return func(addrs []ma.Multiaddr) []ma.Multiaddr {
		all := slices.Clone(addrs)
		found, _ := anet.InterfaceAddrs()
		for _, f := range found {
			ip := f.(*net.IPNet).IP
			own, err := manet.FromIP(ip)
			if err != nil || ip.To4() == nil || ip.IsLoopback() {
				continue
			}
			for _, a := range addrs {
				first, rest := ma.SplitFirst(a)
				if first.Value() == "127.0.0.1" && !slices.ContainsFunc(all, own.Encapsulate(rest).Equal) {
					all = append(all, own.Encapsulate(rest))
				}
			}
		}
		return inner(all)
	}
}
