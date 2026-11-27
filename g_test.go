//go:build amd64

package main

import (
	"math/bits"
	"math/rand/v2"
	"testing"

	"golang.org/x/sys/cpu"
)

func gRef(a, b, c, d, x, y uint64) (uint64, uint64, uint64, uint64) {
	a = a + b + x
	d = bits.RotateLeft64(d^a, -32)
	c = c + d
	b = bits.RotateLeft64(b^c, -24)
	a = a + b + y
	d = bits.RotateLeft64(d^a, -16)
	c = c + d
	b = bits.RotateLeft64(b^c, -63)
	return a, b, c, d
}

func gGo8(a, b, c, d, x, y *[8]uint64) {
	for i := range 8 {
		a[i], b[i], c[i], d[i] = gRef(a[i], b[i], c[i], d[i], x[i], y[i])
	}
}

func TestG(t *testing.T) {
	if !cpu.X86.HasAVX512F || !cpu.X86.HasAVX512VL {
		t.Skip("CPU does not support required AVX-512 instructions")
	}

	for iter := range 1000 {
		var a, b, c, d, x, y [8]uint64
		var wantA, wantB, wantC, wantD [8]uint64

		for i := range 8 {
			a[i], b[i], c[i], d[i] = rand.Uint64(), rand.Uint64(), rand.Uint64(), rand.Uint64()
			x[i], y[i] = rand.Uint64(), rand.Uint64()

			wantA[i], wantB[i], wantC[i], wantD[i] = gRef(a[i], b[i], c[i], d[i], x[i], y[i])
		}

		G(&a, &b, &c, &d, &x, &y)

		if a != wantA || b != wantB || c != wantC || d != wantD {
			t.Fatalf("mismatch on iteration %d:\ngot:  a=%x b=%x c=%x d=%x\nwant: a=%x b=%x c=%x d=%x",
				iter, a, b, c, d, wantA, wantB, wantC, wantD)
		}
	}
}

func BenchmarkG_AVX512(b *testing.B) {
	if !cpu.X86.HasAVX512F || !cpu.X86.HasAVX512VL {
		b.Skip("CPU does not support required AVX-512 instructions")
	}

	var va, vb, vc, vd, vx, vy [8]uint64
	for i := range 8 {
		va[i], vb[i], vc[i], vd[i] = rand.Uint64(), rand.Uint64(), rand.Uint64(), rand.Uint64()
		vx[i], vy[i] = rand.Uint64(), rand.Uint64()
	}

	b.SetBytes(256)
	b.ResetTimer()

	for b.Loop() {
		G(&va, &vb, &vc, &vd, &vx, &vy)
	}
}

func BenchmarkG_Go(b *testing.B) {
	var va, vb, vc, vd, vx, vy [8]uint64
	for i := range 8 {
		va[i], vb[i], vc[i], vd[i] = rand.Uint64(), rand.Uint64(), rand.Uint64(), rand.Uint64()
		vx[i], vy[i] = rand.Uint64(), rand.Uint64()
	}

	b.SetBytes(256)
	b.ResetTimer()

	for b.Loop() {
		gGo8(&va, &vb, &vc, &vd, &vx, &vy)
	}
}
