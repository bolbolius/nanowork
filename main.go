package main

import (
	"encoding/hex"
	"flag"
	"fmt"
	"log"
	"net/http"
	"os"
	"runtime"
	"strings"
	"time"
)

const defaultRoot = "E89208DD038FBB269987689621D52292AE9C35941A7484756ECCED92A65093BA" // genesis account key

func parseRoot(s string) [32]byte {
	b, err := hex.DecodeString(strings.TrimPrefix(strings.TrimSpace(s), "0x"))
	if err != nil || len(b) != 32 {
		fmt.Fprintf(os.Stderr, "bad root %q: want 32 bytes of hex\n", s)
		os.Exit(2)
	}
	var root [32]byte
	copy(root[:], b)
	return root
}

func parseDifficulty(s string) uint64 {
	b, err := hex.DecodeString(strings.TrimPrefix(strings.TrimSpace(s), "0x"))
	if err != nil || len(b) != 8 {
		fmt.Fprintf(os.Stderr, "bad difficulty %q: want 8 bytes of hex\n", s)
		os.Exit(2)
	}
	var v uint64
	for _, c := range b {
		v = v<<8 | uint64(c)
	}
	return v
}

func printWork(i int, res WorkResult, threshold uint64) {
	fmt.Printf("work %-3d nonce %016X  value %016X  %9d hashes  %10v  %7.1f Mhash/s",
		i, res.Nonce, res.Value, res.Hashes, res.Duration.Round(time.Microsecond), res.HashRate()/1e6)
	if res.Value < threshold {
		fmt.Print("  INVALID")
	}
	fmt.Println()
}

func main() {
	rootHex := flag.String("root", defaultRoot, "work root: previous block hash, or the account public key for an account's first block (32-byte hex)")
	diffHex := flag.String("difficulty", "fffffe0000000000", "work threshold (8-byte hex); epoch 2 sends/receives fffffe0000000000, epoch 1/legacy fffffff800000000")
	threads := flag.Int("threads", 0, "worker goroutines (0 = all logical CPUs)")
	works := flag.Int("works", 1, "number of works to generate")
	bench := flag.Bool("bench", false, "run the throughput and work-latency table instead")
	serve := flag.Bool("serve", false, "run the HTTP work server instead of generating works")
	simdbench := flag.Bool("simdbench", false, "check and time the SIMD kernels")
	listen := flag.String("listen", "127.0.0.1:7076", "listen address for -serve")
	gpu := flag.String("gpu", "auto", "GPU backend for work generation: auto or hybrid (all usable OpenCL GPUs), off, list, or one device by name substring or platform:device index (see -gpu list)")
	cpu := flag.String("cpu", "auto", "CPU method for work generation: auto, avx512, avx2, scalar (avx512 and avx2 are amd64)")
	flag.Parse()

	gpuSet, cpuSet := false, false
	flag.Visit(func(f *flag.Flag) {
		switch f.Name {
		case "gpu":
			gpuSet = true
		case "cpu":
			cpuSet = true
		}
	})
	if strings.EqualFold(strings.TrimSpace(*gpu), "list") {
		if err := printGPUDevices(); err != nil {
			fmt.Fprintln(os.Stderr, err)
			os.Exit(1)
		}
		return
	}
	gpuSpec = *gpu
	cpuSpec = *cpu
	method, err := resolveCPUMethod(cpuSpec)
	if err != nil {
		fmt.Fprintln(os.Stderr, err)
		os.Exit(2)
	}
	if cpuSet && !strings.EqualFold(strings.TrimSpace(cpuSpec), "auto") {
		if gpuSet && !isGPUAuto(*gpu) && !isGPUOff(*gpu) {
			fmt.Fprintln(os.Stderr, "choose either -gpu (GPU backend) or -cpu (CPU method), not both")
			os.Exit(2)
		}
		gpuSpec = "off"
	}

	root := parseRoot(*rootHex)
	threshold := parseDifficulty(*diffHex)
	if *simdbench {
		runSIMDBench()
		return
	}
	if *bench {
		runBench(root)
		return
	}
	devs, err := generationGPUs()
	if err != nil {
		fmt.Fprintln(os.Stderr, err)
		os.Exit(2)
	}
	if *serve {
		srv := newWorkServer(*threads)
		if len(devs) > 0 {
			log.Printf("work server on %s, OpenCL %s, threshold %016x", *listen, gpuNames(devs), liveDifficulty)
		} else {
			log.Printf("work server on %s, %s, %d threads, threshold %016x", *listen, cpuMethodDisplay(method), srv.threads, liveDifficulty)
		}
		if err := http.ListenAndServe(*listen, srv); err != nil {
			log.Fatal(err)
		}
		return
	}

	fmt.Printf("root       %X\n", root)
	fmt.Printf("difficulty %016X\n", threshold)
	if len(devs) > 0 {
		fmt.Printf("impl       OpenCL %s, 1 compression per work-item\n\n", gpuNames(devs))
	} else {
		fmt.Printf("impl       %s, %d goroutines\n\n", cpuMethodDisplay(method), effectiveThreads(*threads))
	}

	if *works <= 1 {
		printWork(1, GenerateWork(root, threshold, *threads), threshold)
		return
	}

	var totalHashes uint64
	var totalTime time.Duration
	for i := 1; i <= *works; i++ {
		res := GenerateWork(root, threshold, *threads)
		printWork(i, res, threshold)
		totalHashes += res.Hashes
		totalTime += res.Duration
	}
	fmt.Printf("\n%d works  %d hashes  %v  %.1f Mhash/s  %.1f ms/work  %.0f hashes/work\n",
		*works, totalHashes, totalTime.Round(time.Millisecond),
		float64(totalHashes)/totalTime.Seconds()/1e6,
		float64(totalTime.Milliseconds())/float64(*works),
		float64(totalHashes)/float64(*works))
}

func effectiveThreads(n int) int {
	if n <= 0 {
		return runtime.NumCPU()
	}
	return n
}

func gpuNames(devs []*gpuDevice) string {
	names := make([]string, len(devs))
	for i, d := range devs {
		names[i] = d.name
	}
	return strings.Join(names, " + ")
}
