package main

import (
	"context"
	"strings"
	"testing"
	"time"
)

func TestResolveCPUMethod(t *testing.T) {
	m, err := resolveCPUMethod("auto")
	if err != nil || m == "" {
		t.Fatalf("auto: method=%q err=%v", m, err)
	}
	if m, err := resolveCPUMethod("scalar"); err != nil || m != "scalar" {
		t.Fatalf("scalar: method=%q err=%v", m, err)
	}
	if _, err := resolveCPUMethod("bogus"); err == nil {
		t.Fatal("bogus method accepted")
	}
	if !avx512Available() {
		if _, err := resolveCPUMethod("avx512"); err == nil {
			t.Fatal("avx512 accepted without support")
		}
	}
	if !avx2Available() {
		if _, err := resolveCPUMethod("avx2"); err == nil {
			t.Fatal("avx2 accepted without support")
		}
	}
}

func checkCPUWork(t *testing.T, name, method string, threads int) {
	t.Helper()
	const th = uint64(0xfff0000000000000)
	for range 5 {
		var root [32]byte
		copy(root[:], []byte("0123456789abcdef0123456789abcdef"))
		root[0]++
		ctx, cancel := context.WithTimeout(context.Background(), 10*time.Second)
		res := generateWorkCPUWith(ctx, method, root, th, threads)
		cancel()
		if res.Hashes == 0 || res.Value < th {
			t.Fatalf("%s: no result (hashes %d value %016x)", name, res.Hashes, res.Value)
		}
		if got := workValue(&root, res.Nonce); got != res.Value {
			t.Fatalf("%s: value %016x, workValue(%016x) %016x", name, res.Value, res.Nonce, got)
		}
	}
}

func TestGenerateWorkCPU(t *testing.T) {
	m, err := resolveCPUMethod("auto")
	if err != nil {
		t.Fatal(err)
	}
	checkCPUWork(t, "auto="+m, m, 2)
	if avx512Available() {
		checkCPUWork(t, "avx512", "avx512", 2)
	}
	if avx2Available() {
		checkCPUWork(t, "avx2", "avx2", 2)
	}
	checkCPUWork(t, "scalar", "scalar", 2)
}

func TestGenerateWorkCPUSpecDispatch(t *testing.T) {
	old := cpuSpec
	defer func() { cpuSpec = old }()
	for _, spec := range []string{"auto", "scalar", "avx512", "avx2"} {
		if spec == "avx512" && !avx512Available() || spec == "avx2" && !avx2Available() {
			continue
		}
		cpuSpec = spec
		m, err := resolveCPUMethod(spec)
		if err != nil {
			t.Fatalf("%s: %v", spec, err)
		}
		checkCPUWork(t, "cpu="+spec+" ("+m+")", m, 1)
	}
}

func TestCPUMethodDisplay(t *testing.T) {
	for _, m := range []string{"avx512", "avx2", "neon", "scalar"} {
		if strings.TrimSpace(cpuMethodDisplay(m)) == "" {
			t.Fatalf("empty display for %s", m)
		}
	}
}
