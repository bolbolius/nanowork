//go:build amd64

package main

import (
	"math/bits"
	"math/rand/v2"
	"testing"

	"golang.org/x/sys/cpu"
)

var iv = [8]uint64{
	0x6a09e667f3bcc908, 0xbb67ae8584caa73b,
	0x3c6ef372fe94f82b, 0xa54ff53a5f1d36f1,
	0x510e527fade682d1, 0x9b05688c2b3e6c1f,
	0x1f83d9abfb41bd6b, 0x5be0cd19137e2179,
}

var sigma = [12][16]uint8{
	{0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15},
	{14, 10, 4, 8, 9, 15, 13, 6, 1, 12, 0, 2, 11, 7, 5, 3},
	{11, 8, 12, 0, 5, 2, 15, 13, 10, 14, 3, 6, 7, 1, 9, 4},
	{7, 9, 3, 1, 13, 12, 11, 14, 2, 6, 5, 10, 4, 0, 15, 8},
	{9, 0, 5, 7, 2, 4, 10, 15, 14, 1, 11, 12, 6, 8, 3, 13},
	{2, 12, 6, 10, 0, 11, 8, 3, 4, 13, 7, 5, 15, 14, 1, 9},
	{12, 5, 1, 15, 14, 13, 4, 10, 0, 7, 6, 3, 9, 2, 8, 11},
	{13, 11, 7, 14, 12, 1, 3, 9, 5, 0, 15, 4, 8, 6, 2, 10},
	{6, 15, 14, 9, 11, 3, 0, 8, 12, 2, 13, 7, 1, 4, 10, 5},
	{10, 2, 8, 4, 7, 6, 1, 5, 15, 11, 9, 14, 3, 12, 13, 0},
	{0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15},
	{14, 10, 4, 8, 9, 15, 13, 6, 1, 12, 0, 2, 11, 7, 5, 3},
}

func f8Ref(h *[8][8]uint64, m *[16][8]uint64, t0, t1 [8]uint64, last [8]bool) {
	var v [16][8]uint64

	for i := range 8 {
		v[i] = h[i]
		for lane := range 8 {
			v[i+8][lane] = iv[i]
		}
	}
	for lane := range 8 {
		v[12][lane] ^= t0[lane]
		v[13][lane] ^= t1[lane]
		if last[lane] {
			v[14][lane] ^= 0xffffffffffffffff
		}
	}

	for r := range 12 {
		s := sigma[r]
		G(&v[0], &v[4], &v[8], &v[12], &m[s[0]], &m[s[1]])
		G(&v[1], &v[5], &v[9], &v[13], &m[s[2]], &m[s[3]])
		G(&v[2], &v[6], &v[10], &v[14], &m[s[4]], &m[s[5]])
		G(&v[3], &v[7], &v[11], &v[15], &m[s[6]], &m[s[7]])
		G(&v[0], &v[5], &v[10], &v[15], &m[s[8]], &m[s[9]])
		G(&v[1], &v[6], &v[11], &v[12], &m[s[10]], &m[s[11]])
		G(&v[2], &v[7], &v[8], &v[13], &m[s[12]], &m[s[13]])
		G(&v[3], &v[4], &v[9], &v[14], &m[s[14]], &m[s[15]])
	}

	for i := range 8 {
		for lane := range 8 {
			h[i][lane] ^= v[i][lane] ^ v[i+8][lane]
		}
	}
}

func TestF8Asm(t *testing.T) {
	if !cpu.X86.HasAVX512F || !cpu.X86.HasAVX512VL {
		t.Skip("CPU does not support required AVX-512 instructions")
	}

	for iter := range 500 {
		var hGot, hWant [8][8]uint64
		var m [16][8]uint64
		var t0, t1, lastMask [8]uint64
		var lastBool [8]bool

		for w := range 8 {
			for lane := range 8 {
				val := rand.Uint64()
				hGot[w][lane] = val
				hWant[w][lane] = val
			}
		}
		for w := range 16 {
			for lane := range 8 {
				m[w][lane] = rand.Uint64()
			}
		}
		for lane := range 8 {
			t0[lane] = rand.Uint64()
			t1[lane] = rand.Uint64()
			if rand.IntN(2) == 1 {
				lastBool[lane] = true
				lastMask[lane] = 0xffffffffffffffff
			}
		}

		F8Asm(&hGot, &m, &t0, &t1, &lastMask)
		f8Ref(&hWant, &m, t0, t1, lastBool)

		if hGot != hWant {
			t.Fatalf("F8Asm mismatch on iteration %d:\ngot:  %x\nwant: %x", iter, hGot, hWant)
		}
	}
}

func BenchmarkF_AVX512(b *testing.B) {
	if !cpu.X86.HasAVX512F || !cpu.X86.HasAVX512VL {
		b.Skip("CPU does not support required AVX-512 instructions")
	}

	var h [8][8]uint64
	var m [16][8]uint64
	var t0, t1, lastMask [8]uint64

	b.SetBytes(1024)
	b.ResetTimer()

	for b.Loop() {
		F8Asm(&h, &m, &t0, &t1, &lastMask)
	}
}

func fScalar(h *[8]uint64, m *[16]uint64, t0, t1 uint64, last bool) {
	var v [16]uint64
	copy(v[:8], h[:])
	copy(v[8:], iv[:])

	v[12] ^= t0
	v[13] ^= t1
	if last {
		v[14] ^= 0xffffffffffffffff
	}

	g := func(a, b, c, d int, x, y uint64) {
		v[a] = v[a] + v[b] + x
		v[d] = bits.RotateLeft64(v[d]^v[a], -32)
		v[c] = v[c] + v[d]
		v[b] = bits.RotateLeft64(v[b]^v[c], -24)
		v[a] = v[a] + v[b] + y
		v[d] = bits.RotateLeft64(v[d]^v[a], -16)
		v[c] = v[c] + v[d]
		v[b] = bits.RotateLeft64(v[b]^v[c], -63)
	}

	for r := range 12 {
		s := sigma[r]
		g(0, 4, 8, 12, m[s[0]], m[s[1]])
		g(1, 5, 9, 13, m[s[2]], m[s[3]])
		g(2, 6, 10, 14, m[s[4]], m[s[5]])
		g(3, 7, 11, 15, m[s[6]], m[s[7]])
		g(0, 5, 10, 15, m[s[8]], m[s[9]])
		g(1, 6, 11, 12, m[s[10]], m[s[11]])
		g(2, 7, 8, 13, m[s[12]], m[s[13]])
		g(3, 4, 9, 14, m[s[14]], m[s[15]])
	}

	for i := range 8 {
		h[i] ^= v[i] ^ v[i+8]
	}
}

func BenchmarkF_PureGo8(b *testing.B) {
	var h [8][8]uint64
	var m [8][16]uint64
	var t0, t1 [8]uint64
	var last [8]bool

	b.SetBytes(1024)

	for b.Loop() {
		for lane := range 8 {
			fScalar(&h[lane], &m[lane], t0[lane], t1[lane], last[lane])
		}
	}
}

func BenchmarkF_GoLoopWithAsmG(b *testing.B) {
	if !cpu.X86.HasAVX512F || !cpu.X86.HasAVX512VL {
		b.Skip("CPU does not support required AVX-512 instructions")
	}

	var h [8][8]uint64
	var m [16][8]uint64
	var t0, t1 [8]uint64
	var last [8]bool

	b.SetBytes(1024)

	for b.Loop() {
		f8Ref(&h, &m, t0, t1, last)
	}
}
