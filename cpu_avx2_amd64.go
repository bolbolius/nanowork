//go:build amd64

package main

import (
	"context"
	"encoding/binary"
	"hash"
	"math/rand/v2"
	"sync"
	"sync/atomic"
	"time"

	"golang.org/x/crypto/blake2b"
)

func newAVX2Hash() hash.Hash {
	h, err := blake2b.New(8, nil)
	if err != nil {
		panic(err)
	}
	return h
}

func hashAVX2(h hash.Hash, in *[40]byte) uint64 {
	h.Reset()
	h.Write(in[:])
	var out [8]byte
	return binary.LittleEndian.Uint64(h.Sum(out[:0]))
}

func generateWorkAVX2(ctx context.Context, root [32]byte, threshold uint64, threads int) WorkResult {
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
			h := newAVX2Hash()
			var in [40]byte
			copy(in[8:], root[:])
			nonce := seed + uint64(w)
			var n uint64
			for !found.Load() {
				if ctx.Err() != nil {
					break
				}
				binary.LittleEndian.PutUint64(in[0:8], nonce)
				if v := hashAVX2(h, &in); v >= threshold {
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

func hashRateAVX2(root [32]byte, threads int, batches uint64) (uint64, time.Duration) {
	start := time.Now()
	var wg sync.WaitGroup
	var total atomic.Uint64
	for w := range threads {
		wg.Add(1)
		go func(w int) {
			defer wg.Done()
			h := newAVX2Hash()
			var in [40]byte
			copy(in[8:], root[:])
			nonce := rand.Uint64() + uint64(w)
			for range batches {
				binary.LittleEndian.PutUint64(in[0:8], nonce)
				hashAVX2(h, &in)
				nonce += uint64(threads)
			}
			total.Add(batches)
		}(w)
	}
	wg.Wait()
	return total.Load(), time.Since(start)
}
