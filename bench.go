package main

import (
	"fmt"
	"os"
	"runtime"
	"strings"
	"time"
)

func bestRate(runs int, f func() (uint64, time.Duration)) (uint64, time.Duration, float64) {
	best := 0.0
	var bestH uint64
	var bestD time.Duration
	for range runs {
		h, d := f()
		rate := float64(h) / d.Seconds()
		if rate > best {
			best, bestH, bestD = rate, h, d
		}
	}
	return bestH, bestD, best
}

func runBench(root [32]byte) {
	fast := fastPathAvailable()
	fmt.Printf("cpu        %s\n", cpuModel())
	if fast {
		fmt.Printf("impl       %s, 1 compression per hash\n\n", fastPathName())
	} else {
		fmt.Printf("impl       scalar blake2b, no fast path on this CPU\n\n")
	}

	fmt.Println("raw hash throughput (no difficulty check)")
	if fast {
		fmt.Println("  threads      Mhash/s    ns/hash")
		for _, t := range []int{1, 2, 4, 8} {
			if t > runtime.NumCPU() {
				continue
			}
			var batches uint64 = 400_000
			nh, d, r := bestRate(3, func() (uint64, time.Duration) {
				return hashRateFast(root, t, batches)
			})
			fmt.Printf("  %-7d %12.1f %10.2f\n", t, r/1e6, d.Seconds()/float64(nh)*1e9)
		}
	} else {
		fmt.Println("  skipped, no fast path")
	}

	fmt.Println("\nscalar Go reference (1 hash at a time, same input)")
	{
		var n uint64 = 1_000_000
		_, d, r := bestRate(3, func() (uint64, time.Duration) {
			return hashRateScalar(root, 1, n)
		})
		fmt.Printf("  1        %12.1f %10.2f\n", r/1e6, d.Seconds()/float64(n)*1e9)
	}

	fmt.Println("\nreal work generation (full search until threshold)")
	fmt.Println("  target        workers   works   ms/work   hashes/work   Mhash/s")
	type workCfg struct {
		name string
		th   uint64
		n    int
		ws   []int
	}
	cfgs := []workCfg{
		{"epoch2", DifficultyEpoch2, 30, []int{1, runtime.NumCPU()}},
		{"epoch1", DifficultyEpoch1, 3, []int{runtime.NumCPU()}},
	}
	if !fast {
		cfgs = []workCfg{{"epoch2", DifficultyEpoch2, 2, []int{runtime.NumCPU()}}}
	} else if runtime.GOARCH == "arm64" {
		cfgs = []workCfg{{"epoch2", DifficultyEpoch2, 3, []int{1, runtime.NumCPU()}}}
	}
	for _, cfg := range cfgs {
		for _, t := range cfg.ws {
			var hashes uint64
			var dur time.Duration
			for range cfg.n {
				res := GenerateWork(root, cfg.th, t)
				hashes += res.Hashes
				dur += res.Duration
			}
			fmt.Printf("  %-12s  %-7d %5d %9.1f %13.0f %9.1f\n",
				cfg.name, t, cfg.n,
				float64(dur.Microseconds())/1000/float64(cfg.n),
				float64(hashes)/float64(cfg.n),
				float64(hashes)/dur.Seconds()/1e6)
		}
	}
}

func cpuModel() string {
	if id := os.Getenv("PROCESSOR_IDENTIFIER"); id != "" {
		return id
	}
	data, err := os.ReadFile("/proc/cpuinfo")
	if err != nil {
		return runtime.GOARCH
	}
	for _, line := range strings.Split(string(data), "\n") {
		if strings.HasPrefix(line, "model name") {
			if i := strings.IndexByte(line, ':'); i >= 0 {
				return strings.TrimSpace(line[i+1:])
			}
		}
	}
	return runtime.GOARCH
}
