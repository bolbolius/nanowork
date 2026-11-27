package main

import (
	"context"
	"encoding/binary"
	"encoding/hex"
	"encoding/json"
	"fmt"
	"io"
	"log"
	"math/rand/v2"
	"net/http"
	"strconv"
	"sync"
	"sync/atomic"
	"time"
)

// The HTTP API follows nano-work-server v0.3.0: work_generate, work_validate,
// work_cancel, benchmark and status, with the same fields and string encoding.

var (
	liveDifficulty        uint64 = DifficultyEpoch1
	liveReceiveDifficulty uint64 = DifficultyEpoch2
)

type jsonMap map[string]string

type rpcRequest struct {
	Action     string          `json:"action"`
	Hash       string          `json:"hash"`
	Root       string          `json:"root"`
	Work       string          `json:"work"`
	Difficulty string          `json:"difficulty"`
	Multiplier json.RawMessage `json:"multiplier"`
	Count      json.RawMessage `json:"count"`
}

type workServer struct {
	threads int
	sem     chan struct{}
	queued  atomic.Int64
	active  atomic.Bool

	mu   sync.Mutex
	jobs map[*serverJob]struct{}
}

type serverJob struct {
	root   [32]byte
	cancel context.CancelFunc
}

func newWorkServer(threads int) *workServer {
	if threads <= 0 {
		threads = effectiveThreads(threads)
	}
	return &workServer{
		threads: threads,
		sem:     make(chan struct{}, 1),
		jobs:    make(map[*serverJob]struct{}),
	}
}

func (s *workServer) ServeHTTP(w http.ResponseWriter, r *http.Request) {
	w.Header().Set("Content-Type", "application/json")
	if r.Method != http.MethodPost {
		writeJSON(w, http.StatusMethodNotAllowed, jsonMap{"error": "Can only POST requests"})
		return
	}
	body, err := io.ReadAll(io.LimitReader(r.Body, 1<<20))
	if err != nil {
		writeJSON(w, http.StatusBadRequest, jsonMap{"error": "Failed to deserialize JSON"})
		return
	}
	var req rpcRequest
	if err := json.Unmarshal(body, &req); err != nil {
		writeJSON(w, http.StatusBadRequest, jsonMap{"error": "Failed to deserialize JSON"})
		return
	}

	switch req.Action {
	case "work_generate":
		s.handleGenerate(w, r, &req)
	case "work_validate":
		s.handleValidate(w, &req)
	case "work_cancel":
		s.handleCancel(w, &req)
	case "benchmark":
		s.handleBenchmark(w, r, &req)
	case "status":
		writeJSON(w, http.StatusOK, jsonMap{
			"queue_size": strconv.FormatInt(s.queued.Load(), 10),
			"generating": boolString(s.active.Load()),
		})
	default:
		writeJSON(w, http.StatusBadRequest, jsonMap{
			"error": "Unknown command",
			"hint":  "Supported commands: work_generate, work_cancel, work_validate, benchmark, status",
		})
	}
}

func (s *workServer) handleGenerate(w http.ResponseWriter, r *http.Request, req *rpcRequest) {
	root, errResp := parseRootField(req)
	if errResp != nil {
		writeJSON(w, http.StatusBadRequest, errResp)
		return
	}
	threshold, _, errResp := thresholdFromRequest(req)
	if errResp != nil {
		writeJSON(w, http.StatusBadRequest, errResp)
		return
	}

	ctx, cancel := context.WithCancel(r.Context())
	defer cancel()
	job := s.track(root, cancel)
	defer s.untrack(job)

	start := time.Now()
	nonce, value, err := s.run(ctx, root, threshold)
	if err != nil {
		writeJSON(w, http.StatusOK, jsonMap{"error": "Cancelled"})
		return
	}
	log.Printf("generated %016x for %X in %dms (difficulty %x)", nonce, root, time.Since(start).Milliseconds(), value)
	writeJSON(w, http.StatusOK, jsonMap{
		"work":       fmt.Sprintf("%016x", nonce),
		"difficulty": fmt.Sprintf("%x", value),
		"multiplier": formatMultiplier(toMultiplier(value)),
	})
}

func (s *workServer) handleValidate(w http.ResponseWriter, req *rpcRequest) {
	root, errResp := parseRootField(req)
	if errResp != nil {
		writeJSON(w, http.StatusBadRequest, errResp)
		return
	}
	nonce, errResp := parseWorkField(req.Work)
	if errResp != nil {
		writeJSON(w, http.StatusBadRequest, errResp)
		return
	}
	threshold, difficultyGiven, errResp := thresholdFromRequest(req)
	if errResp != nil {
		writeJSON(w, http.StatusBadRequest, errResp)
		return
	}

	value := workValue(&root, nonce)
	resp := jsonMap{
		"valid_all":     boolString(value >= liveDifficulty),
		"valid_receive": boolString(value >= liveReceiveDifficulty),
		"difficulty":    fmt.Sprintf("%x", value),
		"multiplier":    formatMultiplier(toMultiplier(value)),
	}
	if difficultyGiven {
		resp["valid"] = boolString(value >= threshold)
	}
	writeJSON(w, http.StatusOK, resp)
}

func (s *workServer) handleCancel(w http.ResponseWriter, req *rpcRequest) {
	root, errResp := parseRootField(req)
	if errResp != nil {
		writeJSON(w, http.StatusBadRequest, errResp)
		return
	}
	s.cancelRoot(root)
	writeJSON(w, http.StatusOK, jsonMap{})
}

func (s *workServer) handleBenchmark(w http.ResponseWriter, r *http.Request, req *rpcRequest) {
	threshold, _, errResp := thresholdFromRequest(req)
	if errResp != nil {
		writeJSON(w, http.StatusBadRequest, errResp)
		return
	}
	count, errResp := parseCountField(req.Count)
	if errResp != nil {
		writeJSON(w, http.StatusBadRequest, errResp)
		return
	}

	start := time.Now()
	for range count {
		var root [32]byte
		for i := 0; i < 4; i++ {
			binary.LittleEndian.PutUint64(root[i*8:], rand.Uint64())
		}
		if _, _, err := s.run(r.Context(), root, threshold); err != nil {
			writeJSON(w, http.StatusInternalServerError, jsonMap{
				"error": "Benchmark failed",
				"hint":  "Work generation failure",
			})
			return
		}
	}
	duration := time.Since(start).Milliseconds()
	writeJSON(w, http.StatusOK, jsonMap{
		"difficulty": fmt.Sprintf("%x", threshold),
		"multiplier": formatMultiplier(toMultiplier(threshold)),
		"count":      strconv.FormatUint(count, 10),
		"duration":   strconv.FormatInt(duration, 10),
		"average":    strconv.FormatInt(duration/int64(count), 10),
		"hint":       "Times in milliseconds",
	})
}

// run queues one generation and runs it with all workers. Only one generation
// runs at a time, like nano-work-server.
func (s *workServer) run(ctx context.Context, root [32]byte, threshold uint64) (uint64, uint64, error) {
	s.queued.Add(1)
	select {
	case s.sem <- struct{}{}:
	case <-ctx.Done():
		s.queued.Add(-1)
		return 0, 0, ctx.Err()
	}
	s.queued.Add(-1)
	s.active.Store(true)
	defer func() {
		s.active.Store(false)
		<-s.sem
	}()

	res := generateWork(ctx, root, threshold, s.threads)
	if ctx.Err() != nil {
		return 0, 0, ctx.Err()
	}
	return res.Nonce, res.Value, nil
}

func (s *workServer) track(root [32]byte, cancel context.CancelFunc) *serverJob {
	job := &serverJob{root: root, cancel: cancel}
	s.mu.Lock()
	s.jobs[job] = struct{}{}
	s.mu.Unlock()
	return job
}

func (s *workServer) untrack(job *serverJob) {
	s.mu.Lock()
	delete(s.jobs, job)
	s.mu.Unlock()
}

func (s *workServer) cancelRoot(root [32]byte) {
	s.mu.Lock()
	var cancels []context.CancelFunc
	for job := range s.jobs {
		if job.root == root {
			cancels = append(cancels, job.cancel)
		}
	}
	s.mu.Unlock()
	for _, cancel := range cancels {
		cancel()
	}
}

func thresholdFromRequest(req *rpcRequest) (uint64, bool, jsonMap) {
	difficulty, difficultyGiven, errResp := parseDifficultyField(req.Difficulty)
	if errResp != nil {
		return 0, false, errResp
	}
	multiplier, multiplierGiven, errResp := parseMultiplierField(req.Multiplier)
	if errResp != nil {
		return 0, false, errResp
	}
	if multiplierGiven {
		return fromMultiplier(multiplier), difficultyGiven, nil
	}
	if difficultyGiven {
		return difficulty, true, nil
	}
	return liveDifficulty, false, nil
}

func parseRootField(req *rpcRequest) ([32]byte, jsonMap) {
	var root [32]byte
	h := req.Hash
	if h == "" {
		h = req.Root
	}
	switch {
	case h == "":
		return root, jsonMap{"error": "Failed to deserialize JSON", "hint": "Hash field missing"}
	case len(h) > 64:
		return root, jsonMap{"error": "Bad block hash", "hint": "Hash is too long (should be 32 bytes)"}
	}
	b, err := hex.DecodeString(h)
	switch {
	case err != nil:
		return root, jsonMap{"error": "Bad block hash", "hint": "Expecting a hex string"}
	case len(b) < 32:
		return root, jsonMap{"error": "Bad block hash", "hint": "Hash is too short (should be 32 bytes)"}
	}
	copy(root[:], b)
	return root, nil
}

func parseWorkField(s string) (uint64, jsonMap) {
	if s == "" {
		return 0, jsonMap{"error": "Failed to deserialize JSON", "hint": "Work is empty. Expecting a hex string"}
	}
	b, err := hex.DecodeString(s)
	if err != nil {
		return 0, jsonMap{"error": "Failed to deserialize JSON", "hint": "Expecting a hex string for work"}
	}
	if len(b) > 8 {
		return 0, jsonMap{"error": "Failed to deserialize JSON", "hint": "Work is too long (should be 8 bytes)"}
	}
	var nonce uint64
	for _, c := range b {
		nonce = nonce<<8 | uint64(c)
	}
	return nonce, nil
}

func parseDifficultyField(s string) (uint64, bool, jsonMap) {
	if s == "" {
		return 0, false, nil
	}
	v, err := strconv.ParseUint(s, 16, 64)
	if err != nil {
		return 0, false, jsonMap{
			"error": "Failed to deserialize JSON",
			"hint":  "Threshold not a valid unsigned long (u64). Example: 'ffffffc000000000'",
		}
	}
	return v, true, nil
}

func parseMultiplierField(raw json.RawMessage) (float64, bool, jsonMap) {
	if len(raw) == 0 {
		return 0, false, nil
	}
	var s string
	if err := json.Unmarshal(raw, &s); err == nil {
		v, err := strconv.ParseFloat(s, 64)
		if err == nil && v > 0 {
			return v, true, nil
		}
	} else {
		var v float64
		if err := json.Unmarshal(raw, &v); err == nil && v > 0 {
			return v, true, nil
		}
	}
	return 0, false, jsonMap{"error": "Failed to deserialize JSON", "hint": "Expecting a positive number for multiplier"}
}

func parseCountField(raw json.RawMessage) (uint64, jsonMap) {
	if len(raw) == 0 {
		return 0, jsonMap{"error": "Failed to deserialize JSON", "hint": "count field missing"}
	}
	var n uint64
	if err := json.Unmarshal(raw, &n); err == nil && n > 0 {
		return n, nil
	}
	var s string
	if err := json.Unmarshal(raw, &s); err == nil {
		if v, err := strconv.ParseUint(s, 10, 64); err == nil && v > 0 {
			return v, nil
		}
	}
	return 0, jsonMap{"error": "Failed to deserialize JSON", "hint": "Expecting a positive number for count"}
}

func fromMultiplier(m float64) uint64 {
	neg := float64(uint64(0)-liveDifficulty) / m
	if neg >= 18446744073709551616.0 {
		return 1
	}
	return uint64(0) - uint64(neg)
}

func toMultiplier(d uint64) float64 {
	return float64(uint64(0)-liveDifficulty) / float64(uint64(0)-d)
}

func formatMultiplier(v float64) string {
	return strconv.FormatFloat(v, 'f', -1, 64)
}

func boolString(b bool) string {
	if b {
		return "1"
	}
	return "0"
}

func writeJSON(w http.ResponseWriter, status int, v any) {
	body, _ := json.Marshal(v)
	w.WriteHeader(status)
	w.Write(body)
}
