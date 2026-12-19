//go:build amd64

package main

import (
	"context"
	"fmt"
	"math/rand/v2"
	"sync"
	"sync/atomic"
	"time"

	"golang.org/x/sys/cpu"
)

//go:noescape
func G(a, b, c, d, x, y *[8]uint64)

//go:noescape
func F8Asm(h *[8][8]uint64, m *[16][8]uint64, t0, t1, lastMask *[8]uint64)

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
		w := uint64(root[i*8]) | uint64(root[i*8+1])<<8 | uint64(root[i*8+2])<<16 | uint64(root[i*8+3])<<24 |
			uint64(root[i*8+4])<<32 | uint64(root[i*8+5])<<40 | uint64(root[i*8+6])<<48 | uint64(root[i*8+7])<<56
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

func hasAVX512() bool {
	return cpu.X86.HasAVX512F && cpu.X86.HasAVX512VL
}

func fastPathAvailable() bool { return hasAVX512() }

func fastPathName() string {
	if hasAVX512() {
		return "8-lane AVX-512"
	}
	return "scalar"
}

func generateWorkFast(ctx context.Context, root [32]byte, threshold uint64, threads int) WorkResult {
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

func hashRateFast(root [32]byte, threads int, batches uint64) (uint64, time.Duration) {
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

func runSIMDBench() {
	fmt.Println("simd bench is arm64 only")
}

func avx512Available() bool { return hasAVX512() }
func avx2Available() bool   { return cpu.X86.HasAVX2 }
func neonAvailable() bool   { return false }

func generateWorkCPUWith(ctx context.Context, method string, root [32]byte, threshold uint64, threads int) WorkResult {
	switch method {
	case "avx512":
		return generateWorkFast(ctx, root, threshold, threads)
	case "avx2":
		return generateWorkAVX2(ctx, root, threshold, threads)
	default:
		return generateWorkScalar(ctx, root, threshold, threads)
	}
}

func hashRateCPUWith(method string, root [32]byte, threads int, batches uint64) (uint64, time.Duration) {
	switch method {
	case "avx512":
		return hashRateFast(root, threads, batches)
	case "avx2":
		return hashRateAVX2(root, threads, batches)
	default:
		return hashRateScalar(root, threads, batches)
	}
}
