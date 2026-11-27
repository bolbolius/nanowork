//go:build amd64

package main

import (
	"math/rand/v2"
	"testing"
)

func TestWorkHash8MatchesScalar(t *testing.T) {
	if !hasAVX512() {
		t.Skip("CPU does not support required AVX-512 instructions")
	}
	for iter := range 200 {
		var root [32]byte
		for i := range root {
			root[i] = byte(rand.Uint32())
		}
		nonce := rand.Uint64()
		var m [16][8]uint64
		fillWorkMsg(&m, &root)
		var h [8][8]uint64
		workHash8(&m, &h, nonce)
		for lane := range 8 {
			want := workValue(&root, nonce+uint64(lane))
			if got := h[0][lane]; got != want {
				t.Fatalf("iter %d lane %d nonce %d: got %016x want %016x", iter, lane, nonce+uint64(lane), got, want)
			}
		}
	}
}

func BenchmarkWorkHash8AVX512(b *testing.B) {
	if !hasAVX512() {
		b.Skip("no AVX-512")
	}
	var root [32]byte
	root[0] = 1
	var m [16][8]uint64
	fillWorkMsg(&m, &root)
	var h [8][8]uint64
	nonce := uint64(0)
	b.SetBytes(8 * 128)
	b.ReportAllocs()
	b.ResetTimer()
	for b.Loop() {
		workHash8(&m, &h, nonce)
		nonce += 8
	}
	b.ReportMetric(float64(8*b.N)/b.Elapsed().Seconds()/1e6, "Mhash/s")
}
