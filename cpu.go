package main

import (
	"context"
	"fmt"
	"runtime"
	"strings"
)

// cpuSpec is the -cpu flag value: auto, avx512, avx2, or scalar.
var cpuSpec = "auto"

// resolveCPUMethod turns a -cpu value into the concrete CPU backend.
func resolveCPUMethod(spec string) (string, error) {
	switch strings.ToLower(strings.TrimSpace(spec)) {
	case "", "auto":
		switch {
		case avx512Available():
			return "avx512", nil
		case avx2Available():
			return "avx2", nil
		case neonAvailable():
			return "neon", nil
		default:
			return "scalar", nil
		}
	case "avx512":
		if !avx512Available() {
			return "", fmt.Errorf("cpu: AVX-512 is not available on this CPU")
		}
		return "avx512", nil
	case "avx2":
		if !avx2Available() {
			return "", fmt.Errorf("cpu: AVX2 is not available on this CPU")
		}
		return "avx2", nil
	case "neon":
		if !neonAvailable() {
			return "", fmt.Errorf("cpu: NEON is not available on this CPU")
		}
		return "neon", nil
	case "scalar":
		return "scalar", nil
	}
	return "", fmt.Errorf("cpu: unknown method %q (want auto, avx512, avx2, scalar)", spec)
}

func cpuMethodDisplay(method string) string {
	switch method {
	case "avx512":
		return "8-lane AVX-512"
	case "avx2":
		return "AVX2 (x/crypto blake2b)"
	case "neon":
		return "2-lane NEON"
	default:
		return "scalar Go"
	}
}

func generateWorkCPU(ctx context.Context, root [32]byte, threshold uint64, threads int) WorkResult {
	if threads <= 0 {
		threads = runtime.NumCPU()
	}
	method, err := resolveCPUMethod(cpuSpec)
	if err != nil {
		method = "scalar"
	}
	return generateWorkCPUWith(ctx, method, root, threshold, threads)
}
