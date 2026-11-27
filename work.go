package main

import (
	"context"
	"encoding/binary"
	"math/bits"
	"math/rand/v2"
	"runtime"
	"sync"
	"sync/atomic"
	"time"

	"golang.org/x/sys/cpu"
)

// Nano work_1: value = LE uint64 of blake2b-8(nonce_le || root).
// 40 bytes in, so one attempt is one compression: t0=40, final block, digest 8.

//go:noescape
func G(a, b, c, d, x, y *[8]uint64)

//go:noescape
func F8Asm(h *[8][8]uint64, m *[16][8]uint64, t0, t1, lastMask *[8]uint64)

// publish_full thresholds.
const (
	DifficultyBase   uint64 = 0xffffffc000000000
	DifficultyEpoch1 uint64 = 0xfffffff800000000
	DifficultyEpoch2 uint64 = 0xfffffe0000000000
)

var blake2bIV = [8]uint64{
	0x6a09e667f3bcc908, 0xbb67ae8584caa73b,
	0x3c6ef372fe94f82b, 0xa54ff53a5f1d36f1,
	0x510e527fade682d1, 0x9b05688c2b3e6c1f,
	0x1f83d9abfb41bd6b, 0x5be0cd19137e2179,
}

var blake2bSigma = [12][16]uint8{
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

// blake2b parameter block folded into IV[0].
const (
	workIV0      = 0x6a09e667f3bcc908 ^ 0x01010008
	workInputLen = 40
)

func mix(v *[16]uint64, a, b, c, d int, x, y uint64) {
	v[a] += v[b] + x
	v[d] = bits.RotateLeft64(v[d]^v[a], -32)
	v[c] += v[d]
	v[b] = bits.RotateLeft64(v[b]^v[c], -24)
	v[a] += v[b] + y
	v[d] = bits.RotateLeft64(v[d]^v[a], -16)
	v[c] += v[d]
	v[b] = bits.RotateLeft64(v[b]^v[c], -63)
}

// workValue is the pure-Go reference.
func workValue(root *[32]byte, nonce uint64) uint64 {
	var m [16]uint64
	m[0] = nonce
	m[1] = binary.LittleEndian.Uint64(root[0:8])
	m[2] = binary.LittleEndian.Uint64(root[8:16])
	m[3] = binary.LittleEndian.Uint64(root[16:24])
	m[4] = binary.LittleEndian.Uint64(root[24:32])

	var v [16]uint64
	v[0] = workIV0
	copy(v[1:8], blake2bIV[1:8])
	copy(v[8:], blake2bIV[:])
	v[12] ^= workInputLen
	v[14] ^= ^uint64(0)

	for r := range 12 {
		s := &blake2bSigma[r]
		mix(&v, 0, 4, 8, 12, m[s[0]], m[s[1]])
		mix(&v, 1, 5, 9, 13, m[s[2]], m[s[3]])
		mix(&v, 2, 6, 10, 14, m[s[4]], m[s[5]])
		mix(&v, 3, 7, 11, 15, m[s[6]], m[s[7]])
		mix(&v, 0, 5, 10, 15, m[s[8]], m[s[9]])
		mix(&v, 1, 6, 11, 12, m[s[10]], m[s[11]])
		mix(&v, 2, 7, 8, 13, m[s[12]], m[s[13]])
		mix(&v, 3, 4, 9, 14, m[s[14]], m[s[15]])
	}
	return workIV0 ^ v[0] ^ v[8]
}

// workIV8 is the initial 8-lane state, one row per state word.
var workIV8 = func() (h [8][8]uint64) {
	for i := range 8 {
		for lane := range 8 {
			h[i][lane] = blake2bIV[i]
		}
	}
	for lane := range 8 {
		h[0][lane] = workIV0
	}
	return h
}()

var (
	workT0   [8]uint64
	workT40  = [8]uint64{40, 40, 40, 40, 40, 40, 40, 40}
	workLast = [8]uint64{^uint64(0), ^uint64(0), ^uint64(0), ^uint64(0), ^uint64(0), ^uint64(0), ^uint64(0), ^uint64(0)}
)

// fillWorkMsg sets the root words; word 0 holds the nonce.
func fillWorkMsg(m *[16][8]uint64, root *[32]byte) {
	*m = [16][8]uint64{}
	for i := range 4 {
		w := binary.LittleEndian.Uint64(root[i*8 : i*8+8])
		for lane := range 8 {
			m[i+1][lane] = w
		}
	}
}

// workHash8 hashes 8 consecutive nonces; h[0] holds their values.
func workHash8(m *[16][8]uint64, h *[8][8]uint64, nonce uint64) {
	for lane := range 8 {
		m[0][lane] = nonce + uint64(lane)
	}
	*h = workIV8
	F8Asm(h, m, &workT40, &workT0, &workLast)
}

type WorkResult struct {
	Nonce    uint64
	Value    uint64
	Hashes   uint64
	Threads  int
	Duration time.Duration
	AVX512   bool
}

func (r WorkResult) HashRate() float64 {
	if r.Duration <= 0 {
		return 0
	}
	return float64(r.Hashes) / r.Duration.Seconds()
}

func hasAVX512() bool {
	return cpu.X86.HasAVX512F && cpu.X86.HasAVX512VL
}

// GenerateWork finds a nonce that meets threshold.
func GenerateWork(root [32]byte, threshold uint64, threads int) WorkResult {
	return generateWork(context.Background(), root, threshold, threads)
}

func generateWork(ctx context.Context, root [32]byte, threshold uint64, threads int) WorkResult {
	if threads <= 0 {
		threads = runtime.NumCPU()
	}
	if hasAVX512() {
		return generateWorkAVX512(ctx, root, threshold, threads)
	}
	return generateWorkScalar(ctx, root, threshold, threads)
}

func generateWorkAVX512(ctx context.Context, root [32]byte, threshold uint64, threads int) WorkResult {
	var (
		found    atomic.Bool
		winNonce atomic.Uint64
		winValue atomic.Uint64
		hashes   atomic.Uint64
	)
	seed := rand.Uint64()
	stride := uint64(threads) * 8
	start := time.Now()

	var wg sync.WaitGroup
	for w := range threads {
		wg.Add(1)
		go func(w int) {
			defer wg.Done()
			var m [16][8]uint64
			fillWorkMsg(&m, &root)
			var h [8][8]uint64
			nonce := seed + uint64(w)*8
			var n uint64
			for !found.Load() {
				if ctx.Err() != nil {
					break
				}
				workHash8(&m, &h, nonce)
				for lane := range 8 {
					if v := h[0][lane]; v >= threshold {
						if found.CompareAndSwap(false, true) {
							winNonce.Store(nonce + uint64(lane))
							winValue.Store(v)
						}
					}
				}
				nonce += stride
				n += 8
			}
			hashes.Add(n)
		}(w)
	}
	wg.Wait()

	return WorkResult{
		Nonce:    winNonce.Load(),
		Value:    winValue.Load(),
		Hashes:   hashes.Load(),
		Threads:  threads,
		Duration: time.Since(start),
		AVX512:   true,
	}
}

func generateWorkScalar(ctx context.Context, root [32]byte, threshold uint64, threads int) WorkResult {
	var (
		found    atomic.Bool
		winNonce atomic.Uint64
		winValue atomic.Uint64
		hashes   atomic.Uint64
	)
	seed := rand.Uint64()
	stride := uint64(threads)
	start := time.Now()

	var wg sync.WaitGroup
	for w := range threads {
		wg.Add(1)
		go func(w int) {
			defer wg.Done()
			nonce := seed + uint64(w)
			var n uint64
			for !found.Load() {
				if ctx.Err() != nil {
					break
				}
				if v := workValue(&root, nonce); v >= threshold {
					if found.CompareAndSwap(false, true) {
						winNonce.Store(nonce)
						winValue.Store(v)
					}
				}
				nonce += stride
				n++
			}
			hashes.Add(n)
		}(w)
	}
	wg.Wait()

	return WorkResult{
		Nonce:    winNonce.Load(),
		Value:    winValue.Load(),
		Hashes:   hashes.Load(),
		Threads:  threads,
		Duration: time.Since(start),
	}
}

// hashRateAVX512 measures raw throughput, independent of luck.
func hashRateAVX512(root [32]byte, threads int, batches uint64) (hashes uint64, d time.Duration) {
	start := time.Now()
	var wg sync.WaitGroup
	var total atomic.Uint64
	for w := range threads {
		wg.Add(1)
		go func(w int) {
			defer wg.Done()
			var m [16][8]uint64
			fillWorkMsg(&m, &root)
			var h [8][8]uint64
			nonce := rand.Uint64() + uint64(w)*8
			for range batches {
				workHash8(&m, &h, nonce)
				nonce += uint64(threads) * 8
			}
			total.Add(batches * 8)
		}(w)
	}
	wg.Wait()
	return total.Load(), time.Since(start)
}

// hashRateScalar measures the scalar reference.
func hashRateScalar(root [32]byte, threads int, hashes uint64) (uint64, time.Duration) {
	start := time.Now()
	var wg sync.WaitGroup
	var total atomic.Uint64
	for w := range threads {
		wg.Add(1)
		go func(w int) {
			defer wg.Done()
			nonce := rand.Uint64() + uint64(w)
			for range hashes {
				workValue(&root, nonce)
				nonce += uint64(threads)
			}
			total.Add(hashes)
		}(w)
	}
	wg.Wait()
	return total.Load(), time.Since(start)
}
