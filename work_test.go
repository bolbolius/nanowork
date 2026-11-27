package main

import (
	"context"
	"encoding/binary"
	"encoding/hex"
	"math/rand/v2"
	"testing"

	"golang.org/x/crypto/blake2b"
)

func mustHex32(t *testing.T, s string) [32]byte {
	t.Helper()
	b, err := hex.DecodeString(s)
	if err != nil || len(b) != 32 {
		t.Fatalf("bad 32-byte hex %q: %v", s, err)
	}
	var out [32]byte
	copy(out[:], b)
	return out
}

// Real chain values, confirmed with a node's work_validate. The genesis open
// block uses the account public key as its root.
func TestWorkVector(t *testing.T) {
	cases := []struct {
		name    string
		rootHex string
		nonce   uint64
		want    uint64
	}{
		{
			"genesis open block",
			"E89208DD038FBB269987689621D52292AE9C35941A7484756ECCED92A65093BA",
			0x62F05417DD3FB691,
			0xfffffff4000d3dac,
		},
		{
			"send block A170D51B... (root = genesis hash)",
			"991CF190094C00F0B68E2E5F75F6BEE95A2E0BD93CEAA4A6734DB9F19B728948",
			0x3c82cc724905ee95,
			0xffffffdc89d4625e,
		},
	}
	for _, tc := range cases {
		root := mustHex32(t, tc.rootHex)
		if got := workValue(&root, tc.nonce); got != tc.want {
			t.Fatalf("%s: workValue = %016x, want %016x", tc.name, got, tc.want)
		}
		if got := workValueXcrypto(t, &root, tc.nonce); got != tc.want {
			t.Fatalf("%s: x/crypto value = %016x, want %016x", tc.name, got, tc.want)
		}
	}
	if DifficultyEpoch2 > 0xfffffff4000d3dac {
		t.Fatal("genesis vector should clear the epoch 2 threshold")
	}
}

func workValueXcrypto(t *testing.T, root *[32]byte, nonce uint64) uint64 {
	t.Helper()
	h, err := blake2b.New(8, nil)
	if err != nil {
		t.Fatal(err)
	}
	var n [8]byte
	binary.LittleEndian.PutUint64(n[:], nonce)
	h.Write(n[:])
	h.Write(root[:])
	var out [8]byte
	sum := h.Sum(out[:0])
	return binary.LittleEndian.Uint64(sum)
}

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

func TestGenerateWork(t *testing.T) {
	var root [32]byte
	for i := range root {
		root[i] = byte(rand.Uint32())
	}
	for _, threshold := range []uint64{DifficultyEpoch2, DifficultyEpoch1} {
		if testing.Short() && threshold == DifficultyEpoch1 {
			continue
		}
		res := GenerateWork(root, threshold, 2)
		if res.Hashes == 0 {
			t.Fatal("generator reported no hashes")
		}
		if got := workValue(&root, res.Nonce); got != res.Value {
			t.Fatalf("generator value %016x, recomputed %016x", res.Value, got)
		}
		if res.Value < threshold {
			t.Fatalf("generated value %016x below threshold %016x", res.Value, threshold)
		}
		t.Logf("threshold %016x: nonce %016x value %016x hashes %d time %v (%.1f Mhash/s)",
			threshold, res.Nonce, res.Value, res.Hashes, res.Duration, res.HashRate()/1e6)
	}
}

func TestGenerateWorkScalarPath(t *testing.T) {
	var root [32]byte
	for i := range root {
		root[i] = byte(rand.Uint32())
	}
	res := generateWorkScalar(context.Background(), root, DifficultyEpoch2, 2)
	if res.Value < DifficultyEpoch2 {
		t.Fatalf("value %016x below threshold", res.Value)
	}
	if got := workValue(&root, res.Nonce); got != res.Value {
		t.Fatalf("scalar generator value %016x, recomputed %016x", res.Value, got)
	}
}

func BenchmarkWorkValueGo(b *testing.B) {
	var root [32]byte
	root[0] = 1
	nonce := uint64(0)
	b.ReportAllocs()
	for b.Loop() {
		workValue(&root, nonce)
		nonce++
	}
}

func BenchmarkWorkValueXcrypto(b *testing.B) {
	var root [32]byte
	root[0] = 1
	h, _ := blake2b.New(8, nil)
	var n [8]byte
	var out [8]byte
	nonce := uint64(0)
	b.ReportAllocs()
	for b.Loop() {
		binary.LittleEndian.PutUint64(n[:], nonce)
		h.Reset()
		h.Write(n[:])
		h.Write(root[:])
		sum := h.Sum(out[:0])
		binary.LittleEndian.Uint64(sum)
		nonce++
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

func BenchmarkGenerateWorkEpoch2(b *testing.B) {
	var root [32]byte
	root[0] = 1
	var hashes uint64
	b.ResetTimer()
	for b.Loop() {
		res := GenerateWork(root, DifficultyEpoch2, 0)
		hashes += res.Hashes
	}
	b.ReportMetric(float64(hashes)/float64(b.N), "hashes/op")
	b.ReportMetric(float64(hashes)/b.Elapsed().Seconds()/1e6, "Mhash/s")
}
