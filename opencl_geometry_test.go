package main

import "testing"

func TestChooseLocalSize(t *testing.T) {
	tests := []struct {
		name                       string
		deviceMax, maxItem, prefer uintptr
		want                       uintptr
	}{
		{"nvidia", 1024, 1024, 32, 512},
		{"iris", 1024, 1024, 32, 512},
		{"small device", 256, 1024, 32, 256},
		{"small item limit", 1024, 128, 32, 128},
		{"unknown limits", 0, 0, 0, 512},
		{"preferred 48", 1024, 1024, 48, 480},
		{"preferred above target", 1024, 1024, 1024, 512},
	}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			if got := chooseLocalSize(tt.deviceMax, tt.maxItem, tt.prefer); got != tt.want {
				t.Fatalf("got %d, want %d", got, tt.want)
			}
		})
	}
}

func TestChooseGrid(t *testing.T) {
	tests := []struct {
		name  string
		cus   uint32
		local uintptr
		want  uintptr
	}{
		{"mx330", 3, 512, 525312},
		{"iris", 5, 512, 537600},
		{"rtx 3080", 68, 512, 626688},
		{"local 256", 68, 256, 626688},
		{"unknown", 0, 0, 525312},
	}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			if got := chooseGrid(tt.cus, tt.local); got != tt.want {
				t.Fatalf("got %d, want %d", got, tt.want)
			}
		})
	}
}

func TestChunkLaunchesFor(t *testing.T) {
	tests := []struct {
		name       string
		cus, clock uint32
		grid       uintptr
		want       int
	}{
		{"mx330 floor", 3, 1594, 525312, 4},
		{"iris floor", 5, 400, 537600, 4},
		{"rtx 3080", 68, 1710, 626688, 7},
		{"unknown", 0, 0, 524288, 4},
		{"cap", 1000, 1000, 512, 16},
	}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			if got := chunkLaunchesFor(tt.cus, tt.clock, tt.grid); got != tt.want {
				t.Fatalf("got %d, want %d", got, tt.want)
			}
		})
	}
}
