package main

import (
	"context"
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
	method, err := resolveCPUMethod(cpuSpec)
	if err != nil {
		method = "scalar"
	}
	fast := method != "scalar"
	fmt.Printf("cpu        %s\n", cpuModel())
	fmt.Printf("impl       %s, 1 compression per hash\n\n", cpuMethodDisplay(method))

	fmt.Println("raw hash throughput (no difficulty check)")
	fmt.Println("  threads      Mhash/s    ns/hash")
	for _, t := range []int{1, 2, 4, 8} {
		if t > runtime.NumCPU() {
			continue
		}
		var batches uint64 = 400_000
		nh, d, r := bestRate(3, func() (uint64, time.Duration) {
			return hashRateCPUWith(method, root, t, batches)
		})
		fmt.Printf("  %-7d %12.1f %10.2f\n", t, r/1e6, d.Seconds()/float64(nh)*1e9)
	}

	if method != "scalar" {
		fmt.Println("\nscalar Go reference (1 hash at a time, same input)")
		{
			var n uint64 = 1_000_000
			_, d, r := bestRate(3, func() (uint64, time.Duration) {
				return hashRateScalar(root, 1, n)
			})
			fmt.Printf("  1        %12.1f %10.2f\n", r/1e6, d.Seconds()/float64(n)*1e9)
		}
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
				res := generateWorkCPU(context.Background(), root, cfg.th, t)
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
	runGPUBench(root)
}

// runGPUBench reports raw and epoch 2 work throughput for every OpenCL GPU.
func runGPUBench(root [32]byte) {
	if isGPUOff(gpuSpec) {
		return
	}
	var devs []*gpuDevice
	var err error
	if isGPUAuto(gpuSpec) || isGPUAll(gpuSpec) {
		devs, err = listGPUDevices()
	} else {
		devs, err = resolveGPUs(gpuSpec)
	}
	if err != nil {
		fmt.Printf("\nOpenCL\n  unavailable: %v\n", err)
		return
	}
	if len(devs) == 0 {
		fmt.Println("\nOpenCL\n  no GPU devices")
		return
	}
	fmt.Println("\nOpenCL")
	fmt.Printf("  %-52s %12s %10s %14s %10s\n", "device", "raw Mhash/s", "ns/hash", "epoch2 ms/work", "Mhash/s")
	const workSamples = 100
	var usable []*gpuDevice
	for _, d := range devs {
		if err := d.ensureReady(); err != nil {
			fmt.Printf("  %-52s error: %v\n", d.name, err)
			continue
		}
		usable = append(usable, d)
		nh, dur, rate := bestRate(3, func() (uint64, time.Duration) {
			h, dd, err := d.rawHashRate(root)
			if err != nil {
				return 0, 0
			}
			return h, dd
		})
		if nh == 0 {
			fmt.Printf("  %-52s error: raw benchmark failed\n", d.name)
			continue
		}
		var hashes uint64
		var total time.Duration
		var workErr error
		for range workSamples {
			res, err := d.generateWork(context.Background(), root, DifficultyEpoch2)
			if err != nil {
				workErr = err
				break
			}
			hashes += res.Hashes
			total += res.Duration
		}
		if workErr != nil || total <= 0 {
			fmt.Printf("  %-52s %12.1f %10.2f  error: %v\n", d.name, rate/1e6, dur.Seconds()/float64(nh)*1e9, workErr)
			continue
		}
		fmt.Printf("  %-52s %12.1f %10.2f %14.1f %10.1f\n",
			d.name, rate/1e6, dur.Seconds()/float64(nh)*1e9,
			float64(total.Microseconds())/1000/workSamples,
			float64(hashes)/total.Seconds()/1e6)
	}
	if len(usable) < 2 {
		return
	}
	nh, dur, rate := bestRate(3, func() (uint64, time.Duration) {
		h, dd, err := rawHashRateGPUs(usable, root)
		if err != nil {
			return 0, 0
		}
		return h, dd
	})
	if nh == 0 {
		return
	}
	var hashes uint64
	var total time.Duration
	var workErr error
	for range workSamples {
		res, err := generateWorkGPUs(context.Background(), usable, root, DifficultyEpoch2)
		if err != nil {
			workErr = err
			break
		}
		hashes += res.Hashes
		total += res.Duration
	}
	if workErr != nil || total <= 0 {
		fmt.Printf("  %-52s %12.1f %10.2f  error: %v\n", "all OpenCL GPUs", rate/1e6, dur.Seconds()/float64(nh)*1e9, workErr)
		return
	}
	fmt.Printf("  %-52s %12.1f %10.2f %14.1f %10.1f\n",
		"all OpenCL GPUs", rate/1e6, dur.Seconds()/float64(nh)*1e9,
		float64(total.Microseconds())/1000/workSamples,
		float64(hashes)/total.Seconds()/1e6)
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
