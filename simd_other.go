//go:build !amd64 && !arm64

package main

import (
	"context"
	"fmt"
	"time"
)

func fastPathAvailable() bool { return false }
func fastPathName() string    { return "scalar" }

func generateWorkFast(ctx context.Context, root [32]byte, threshold uint64, threads int) WorkResult {
	return generateWorkScalar(ctx, root, threshold, threads)
}

func hashRateFast(root [32]byte, threads int, batches uint64) (uint64, time.Duration) {
	return 0, 0
}

func runSIMDBench() {
	fmt.Println("simd bench is arm64 only")
}

func avx512Available() bool { return false }
func avx2Available() bool   { return false }
func neonAvailable() bool   { return false }

func generateWorkCPUWith(ctx context.Context, method string, root [32]byte, threshold uint64, threads int) WorkResult {
	return generateWorkScalar(ctx, root, threshold, threads)
}

func hashRateCPUWith(method string, root [32]byte, threads int, batches uint64) (uint64, time.Duration) {
	return hashRateScalar(root, threads, batches)
}
