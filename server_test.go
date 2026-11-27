package main

import (
	"encoding/json"
	"fmt"
	"io"
	"net/http"
	"net/http/httptest"
	"strconv"
	"strings"
	"testing"
	"time"
)

func postJSON(t *testing.T, url, body string) (int, map[string]string) {
	t.Helper()
	status, resp, err := postRaw(url, body)
	if err != nil {
		t.Fatal(err)
	}
	return status, resp
}

func postRaw(url, body string) (int, map[string]string, error) {
	resp, err := http.Post(url, "application/json", strings.NewReader(body))
	if err != nil {
		return 0, nil, err
	}
	defer resp.Body.Close()
	raw, err := io.ReadAll(resp.Body)
	if err != nil {
		return resp.StatusCode, nil, err
	}
	var out map[string]string
	if err := json.Unmarshal(raw, &out); err != nil {
		return resp.StatusCode, nil, err
	}
	return resp.StatusCode, out, nil
}

func TestServerGenerate(t *testing.T) {
	srv := httptest.NewServer(newWorkServer(2))
	defer srv.Close()

	root := mustHex32(t, "E89208DD038FBB269987689621D52292AE9C35941A7484756ECCED92A65093BA")
	const threshold uint64 = 0xfffff00000000000
	status, resp := postJSON(t, srv.URL, fmt.Sprintf(
		`{"action":"work_generate","hash":"%X","difficulty":"%016x"}`, root, threshold))
	if status != http.StatusOK {
		t.Fatalf("status %d: %v", status, resp)
	}
	if len(resp["work"]) != 16 {
		t.Fatalf("work field %q is not 16 hex digits", resp["work"])
	}
	nonce, err := strconv.ParseUint(resp["work"], 16, 64)
	if err != nil {
		t.Fatalf("work %q: %v", resp["work"], err)
	}
	got := workValue(&root, nonce)
	if got < threshold {
		t.Fatalf("value %016x below threshold %016x", got, threshold)
	}
	if resp["difficulty"] != fmt.Sprintf("%x", got) {
		t.Fatalf("difficulty %q, want %x", resp["difficulty"], got)
	}
	if _, err := strconv.ParseFloat(resp["multiplier"], 64); err != nil {
		t.Fatalf("multiplier %q: %v", resp["multiplier"], err)
	}
}

func TestServerValidate(t *testing.T) {
	srv := httptest.NewServer(newWorkServer(1))
	defer srv.Close()

	root := mustHex32(t, "E89208DD038FBB269987689621D52292AE9C35941A7484756ECCED92A65093BA")
	base := fmt.Sprintf(`{"action":"work_validate","hash":"%X","work":"62f05417dd3fb691"`, root)

	_, resp := postJSON(t, srv.URL, base+`}`)
	if resp["valid_all"] != "0" || resp["valid_receive"] != "1" {
		t.Fatalf("genesis: valid_all=%q valid_receive=%q", resp["valid_all"], resp["valid_receive"])
	}
	if resp["difficulty"] != "fffffff4000d3dac" {
		t.Fatalf("difficulty %q", resp["difficulty"])
	}
	if _, ok := resp["valid"]; ok {
		t.Fatal("valid present without difficulty")
	}

	_, resp = postJSON(t, srv.URL, base+`,"difficulty":"fffffe0000000000"}`)
	if resp["valid"] != "1" {
		t.Fatalf("epoch 2 valid=%q", resp["valid"])
	}
	_, resp = postJSON(t, srv.URL, base+`,"difficulty":"fffffff800000000"}`)
	if resp["valid"] != "0" {
		t.Fatalf("epoch 1 valid=%q", resp["valid"])
	}

	// root is accepted as an alias for hash, short work is right-aligned
	_, resp = postJSON(t, srv.URL, fmt.Sprintf(
		`{"action":"work_validate","root":"%X","work":"b691"}`, root))
	if want := fmt.Sprintf("%x", workValue(&root, 0xb691)); resp["difficulty"] != want {
		t.Fatalf("short work difficulty %q, want %q", resp["difficulty"], want)
	}
}

func TestServerBenchmark(t *testing.T) {
	srv := httptest.NewServer(newWorkServer(2))
	defer srv.Close()

	status, resp := postJSON(t, srv.URL, `{"action":"benchmark","count":"3","difficulty":"fffff00000000000"}`)
	if status != http.StatusOK {
		t.Fatalf("status %d: %v", status, resp)
	}
	if resp["count"] != "3" || resp["difficulty"] != "fffff00000000000" {
		t.Fatalf("bad benchmark response %v", resp)
	}
	if resp["hint"] != "Times in milliseconds" {
		t.Fatalf("hint %q", resp["hint"])
	}
	if _, err := strconv.ParseUint(resp["average"], 10, 64); err != nil {
		t.Fatalf("average %q: %v", resp["average"], err)
	}
}

func TestServerStatus(t *testing.T) {
	srv := httptest.NewServer(newWorkServer(1))
	defer srv.Close()

	_, resp := postJSON(t, srv.URL, `{"action":"status"}`)
	if resp["generating"] != "0" || resp["queue_size"] != "0" {
		t.Fatalf("status %v", resp)
	}
}

func TestServerCancel(t *testing.T) {
	srv := httptest.NewServer(newWorkServer(1))
	defer srv.Close()

	root := mustHex32(t, "E89208DD038FBB269987689621D52292AE9C35941A7484756ECCED92A65093BA")
	hash := fmt.Sprintf("%X", root)
	type result struct {
		body map[string]string
		err  error
	}
	done := make(chan result, 1)
	go func() {
		_, body, err := postRaw(srv.URL, fmt.Sprintf(
			`{"action":"work_generate","hash":"%s","difficulty":"ffffffffffffffff"}`, hash))
		done <- result{body, err}
	}()

	for range 100 {
		_, status := postJSON(t, srv.URL, `{"action":"status"}`)
		if status["generating"] == "1" {
			break
		}
		time.Sleep(10 * time.Millisecond)
	}
	if status, _ := postJSON(t, srv.URL, fmt.Sprintf(`{"action":"work_cancel","hash":"%s"}`, hash)); status != http.StatusOK {
		t.Fatalf("cancel status %d", status)
	}

	select {
	case r := <-done:
		if r.err != nil {
			t.Fatal(r.err)
		}
		if r.body["error"] != "Cancelled" {
			t.Fatalf("generate returned %v", r.body)
		}
	case <-time.After(5 * time.Second):
		t.Fatal("cancelled request did not return")
	}
}

func TestServerErrors(t *testing.T) {
	srv := httptest.NewServer(newWorkServer(1))
	defer srv.Close()

	resp, err := http.Get(srv.URL)
	if err != nil {
		t.Fatal(err)
	}
	resp.Body.Close()
	if resp.StatusCode != http.StatusMethodNotAllowed {
		t.Fatalf("GET status %d", resp.StatusCode)
	}

	for _, tc := range []struct {
		body string
		code int
	}{
		{`{`, http.StatusBadRequest},
		{`{"action":"nope"}`, http.StatusBadRequest},
		{`{"action":"work_generate"}`, http.StatusBadRequest},
		{`{"action":"work_generate","hash":"zz"}`, http.StatusBadRequest},
		{`{"action":"work_validate","hash":"E89208DD038FBB269987689621D52292AE9C35941A7484756ECCED92A65093BA"}`, http.StatusBadRequest},
		{`{"action":"benchmark","count":"0"}`, http.StatusBadRequest},
	} {
		status, _ := postJSON(t, srv.URL, tc.body)
		if status != tc.code {
			t.Fatalf("%s: status %d, want %d", tc.body, status, tc.code)
		}
	}
}

func TestMultiplier(t *testing.T) {
	if got := fromMultiplier(1); got != DifficultyEpoch1 {
		t.Fatalf("fromMultiplier(1) = %016x", got)
	}
	if got := toMultiplier(DifficultyEpoch1); got != 1 {
		t.Fatalf("toMultiplier(epoch1) = %v", got)
	}
	if got := toMultiplier(fromMultiplier(8)); got < 7.99 || got > 8.01 {
		t.Fatalf("round trip 8 = %v", got)
	}
}
