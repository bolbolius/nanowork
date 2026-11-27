//go:build arm64

package main

import (
	"math/rand/v2"
	"testing"
)

var sink uint64

func TestNEONMatchesScalar(t *testing.T) {
	for iter := range 100 {
		var root [32]byte
		for i := range root {
			root[i] = byte(rand.Uint32())
		}
		nonce := rand.Uint64()
		if got, want := W2Asm(&root, nonce), workValue(&root, nonce); got != want {
			t.Fatalf("within iter %d nonce %d: got %016x want %016x", iter, nonce, got, want)
		}
		a, b := F2Asm(&root, nonce, nonce+1)
		if a != workValue(&root, nonce) || b != workValue(&root, nonce+1) {
			t.Fatalf("multi iter %d nonce %d: got %016x %016x", iter, nonce, a, b)
		}
	}
}

func BenchmarkScalarARM(b *testing.B) {
	var root [32]byte
	root[0] = 1
	nonce := uint64(0)
	b.ResetTimer()
	for b.Loop() {
		sink ^= workValue(&root, nonce)
		nonce++
	}
	b.ReportMetric(float64(b.N)/b.Elapsed().Seconds()/1e6, "Mhash/s")
}

func BenchmarkNEONWithin(b *testing.B) {
	var root [32]byte
	root[0] = 1
	nonce := uint64(0)
	b.ResetTimer()
	for b.Loop() {
		sink ^= W2Asm(&root, nonce)
		nonce++
	}
	b.ReportMetric(float64(b.N)/b.Elapsed().Seconds()/1e6, "Mhash/s")
}

func BenchmarkNEONMulti(b *testing.B) {
	var root [32]byte
	root[0] = 1
	nonce := uint64(0)
	b.ResetTimer()
	for b.Loop() {
		a, c := F2Asm(&root, nonce, nonce+1)
		sink ^= a ^ c
		nonce += 2
	}
	b.ReportMetric(float64(2*b.N)/b.Elapsed().Seconds()/1e6, "Mhash/s")
}
