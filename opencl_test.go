package main

import (
	"context"
	"math/rand/v2"
	"testing"
	"time"
)

func TestOpenCLDevices(t *testing.T) {
	devs, err := listGPUDevices()
	if err != nil {
		t.Skipf("opencl unavailable: %v", err)
	}
	if len(devs) == 0 {
		t.Skip("no OpenCL GPU devices")
	}
	for _, d := range devs {
		t.Run(d.name, func(t *testing.T) {
			if err := d.ensureReady(); err != nil {
				t.Fatalf("init: %v", err)
			}
			oldGrid := d.grid
			defer func() { d.grid = oldGrid }()

			check := func(t *testing.T, root [32]byte, res WorkResult, wantHashes uint64) {
				t.Helper()
				if res.Hashes != wantHashes {
					t.Fatalf("hashes = %d, want %d", res.Hashes, wantHashes)
				}
				if got := workValue(&root, res.Nonce); got != res.Value {
					t.Fatalf("value %016x, workValue(%016x) %016x", res.Value, res.Nonce, got)
				}
			}

			// One work-item, every nonce lane clears a zero threshold.
			d.grid = 1
			for range 20 {
				var root [32]byte
				for i := range root {
					root[i] = byte(rand.Uint32())
				}
				ctx, cancel := context.WithTimeout(context.Background(), 5*time.Second)
				res, err := d.generateWork(ctx, root, 0)
				cancel()
				if err != nil {
					t.Fatalf("grid=1: %v", err)
				}
				if res.Hashes != 1 {
					t.Fatalf("grid=1: no result (hashes %d)", res.Hashes)
				}
				check(t, root, res, 1)
			}

			// Many lanes searching at a real threshold still yield a valid nonce.
			d.grid = 1024
			const th = uint64(0xffc0000000000000)
			for range 5 {
				var root [32]byte
				for i := range root {
					root[i] = byte(rand.Uint32())
				}
				ctx, cancel := context.WithTimeout(context.Background(), 10*time.Second)
				res, err := d.generateWork(ctx, root, th)
				cancel()
				if err != nil {
					t.Fatalf("grid=1024: %v", err)
				}
				if res.Hashes == 0 || res.Value < th {
					t.Fatalf("grid=1024: no result (hashes %d value %016x)", res.Hashes, res.Value)
				}
				check(t, root, res, res.Hashes)
			}

			// Wider grid with several hits per batch; only one writer may win.
			d.grid = 16384
			for range 3 {
				var root [32]byte
				for i := range root {
					root[i] = byte(rand.Uint32())
				}
				ctx, cancel := context.WithTimeout(context.Background(), 10*time.Second)
				res, err := d.generateWork(ctx, root, th)
				cancel()
				if err != nil {
					t.Fatalf("grid=16384: %v", err)
				}
				if res.Hashes == 0 || res.Value < th {
					t.Fatalf("grid=16384: no result (hashes %d value %016x)", res.Hashes, res.Value)
				}
				check(t, root, res, res.Hashes)
			}

			// Chunked launches across many grids still find a valid epoch 2 work.
			d.grid = 65536
			{
				var root [32]byte
				for i := range root {
					root[i] = byte(rand.Uint32())
				}
				ctx, cancel := context.WithTimeout(context.Background(), 10*time.Second)
				res, err := d.generateWork(ctx, root, DifficultyEpoch2)
				cancel()
				if err != nil {
					t.Fatalf("chunked: %v", err)
				}
				if res.Hashes == 0 || res.Value < DifficultyEpoch2 {
					t.Fatalf("chunked: no result (hashes %d value %016x)", res.Hashes, res.Value)
				}
				check(t, root, res, res.Hashes)
			}
		})
	}
}
