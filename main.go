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
	flag.Parse()

	root := parseRoot(*rootHex)
	threshold := parseDifficulty(*diffHex)

	if *simdbench {
		runSIMDBench()
		return
	}
	if *serve {
		srv := newWorkServer(*threads)
		log.Printf("work server on %s, %d threads, threshold %016x", *listen, srv.threads, liveDifficulty)
		if err := http.ListenAndServe(*listen, srv); err != nil {
			log.Fatal(err)
		}
		return
	}
	if *bench {
		runBench(root)
		return
	}

	fmt.Printf("root       %X\n", root)
	fmt.Printf("difficulty %016X\n", threshold)
	impl := "scalar"
	if fastPathAvailable() {
		impl = fastPathName()
	}
	fmt.Printf("impl       %s, %d goroutines\n\n", impl, effectiveThreads(*threads))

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
