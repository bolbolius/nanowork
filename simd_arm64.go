//go:build arm64

package main

import (
	"context"
	"fmt"
	"math/rand/v2"
	"sync"
	"sync/atomic"
	"time"
)

// F2Asm hashes two nonces at once, one per 64-bit lane.
//
//go:noescape
func F2Asm(root *[32]byte, n0, n1 uint64) (v0, v1 uint64)

// W2Asm hashes one nonce with two G columns in parallel.
//
//go:noescape
func W2Asm(root *[32]byte, nonce uint64) (value uint64)

func fastPathAvailable() bool { return true }
func fastPathName() string    { return "2-lane NEON" }

func generateWorkFast(ctx context.Context, root [32]byte, threshold uint64, threads int) WorkResult {
	var (
		found    atomic.Bool
		winNonce atomic.Uint64
		winValue atomic.Uint64
		hashes   atomic.Uint64
	)
	seed := rand.Uint64()
	stride := uint64(threads) * 2
	start := time.Now()

	var wg sync.WaitGroup
	for w := range threads {
		wg.Add(1)
		go func(w int) {
			defer wg.Done()
			nonce := seed + uint64(w)*2
			var n uint64
			for !found.Load() {
				if ctx.Err() != nil {
					break
				}
				v0, v1 := F2Asm(&root, nonce, nonce+1)
				if v0 >= threshold {
					if found.CompareAndSwap(false, true) {
						winNonce.Store(nonce)
						winValue.Store(v0)
					}
				}
				if v1 >= threshold {
					if found.CompareAndSwap(false, true) {
						winNonce.Store(nonce + 1)
						winValue.Store(v1)
					}
				}
				nonce += stride
				n += 2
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

func hashRateFast(root [32]byte, threads int, batches uint64) (uint64, time.Duration) {
	start := time.Now()
	var wg sync.WaitGroup
	var total atomic.Uint64
	for w := range threads {
		wg.Add(1)
		go func(w int) {
			defer wg.Done()
			nonce := rand.Uint64() + uint64(w)*2
			for range batches {
				F2Asm(&root, nonce, nonce+1)
				nonce += uint64(threads) * 2
			}
			total.Add(batches * 2)
		}(w)
	}
	wg.Wait()
	return total.Load(), time.Since(start)
}

// runSIMDBench checks and times the three kernels.
func runSIMDBench() {
	var root [32]byte
	root[0] = 1
	fmt.Println("nonce scalar           within           multi0           multi1")
	for n := uint64(0); n < 3; n++ {
		w := workValue(&root, n)
		a := W2Asm(&root, n)
		c, d := F2Asm(&root, 2*n, 2*n+1)
		fmt.Printf("%-5d %016x %016x %016x %016x\n", n, w, a, c, d)
	}
	const N = 1 << 20
	var sink uint64
	start := time.Now()
	for i := uint64(0); i < N; i++ {
		sink ^= workValue(&root, i)
	}
	d := time.Since(start)
	fmt.Printf("scalar      %7.2f Mhash/s  %6.1f ns/hash\n", N/d.Seconds()/1e6, d.Seconds()*1e9/N)
	start = time.Now()
	for i := uint64(0); i < N; i++ {
		sink ^= W2Asm(&root, i)
	}
	d = time.Since(start)
	fmt.Printf("neon-within %7.2f Mhash/s  %6.1f ns/hash\n", N/d.Seconds()/1e6, d.Seconds()*1e9/N)
	start = time.Now()
	for i := uint64(0); i < N; i += 2 {
		a, b := F2Asm(&root, i, i+1)
		sink ^= a ^ b
	}
	d = time.Since(start)
	fmt.Printf("neon-multi  %7.2f Mhash/s  %6.1f ns/hash\n", N/d.Seconds()/1e6, d.Seconds()*1e9/N)
	fmt.Printf("sink %x\n", sink)
}

func avx512Available() bool { return false }
func avx2Available() bool   { return false }
func neonAvailable() bool   { return true }

func generateWorkCPUWith(ctx context.Context, method string, root [32]byte, threshold uint64, threads int) WorkResult {
	if method == "neon" {
		return generateWorkFast(ctx, root, threshold, threads)
	}
	return generateWorkScalar(ctx, root, threshold, threads)
}

func hashRateCPUWith(method string, root [32]byte, threads int, batches uint64) (uint64, time.Duration) {
	if method == "neon" {
		return hashRateFast(root, threads, batches)
	}
	return hashRateScalar(root, threads, batches)
}
