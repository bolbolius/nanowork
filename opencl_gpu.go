package main

import (
	"context"
	_ "embed"
	"encoding/binary"
	"fmt"
	"math/bits"
	"math/rand/v2"
	"strings"
	"sync"
	"time"
	"unsafe"
)

//go:embed work.cl
var workCLSource string

const (
	workGridSize    = 1 << 19
	workLocalSize   = 512
	rawBenchBatches = 64
)

type gpuDevice struct {
	platformIdx, deviceIdx     int
	platformID, deviceID       uintptr
	platformName, name, vendor string
	computeUnits, maxClockMHz  uint32
	globalMemBytes             uint64

	mu        sync.Mutex
	ready     bool
	initErr   error
	ctx       uintptr
	queue     uintptr
	program   uintptr
	kernel    uintptr
	resultBuf uintptr
	grid      uintptr
	local     uintptr
}

// gpuSpec is the -gpu flag value: auto/all, off, list, or a device selector.
var gpuSpec = "auto"

var (
	gpuChoiceOnce sync.Once
	gpuChoice     []*gpuDevice
	gpuChoiceErr  error
	gpuMultiMu    sync.Mutex
)

func isGPUOff(spec string) bool {
	switch strings.ToLower(strings.TrimSpace(spec)) {
	case "off", "none", "cpu":
		return true
	}
	return false
}

func isGPUAuto(spec string) bool {
	s := strings.TrimSpace(spec)
	return s == "" || strings.EqualFold(s, "auto")
}

func isGPUAll(spec string) bool {
	s := strings.ToLower(strings.TrimSpace(spec))
	return s == "all" || s == "hybrid"
}

func listGPUDevices() ([]*gpuDevice, error) {
	if err := initCL(); err != nil {
		return nil, err
	}
	var n uint32
	if rc := cl.getPlatformIDs(0, nil, &n); rc != clSuccess && n == 0 {
		return nil, clError("clGetPlatformIDs", rc)
	}
	if n == 0 {
		return nil, nil
	}
	plats := make([]uintptr, n)
	if rc := cl.getPlatformIDs(n, plats, nil); rc != clSuccess {
		return nil, clError("clGetPlatformIDs", rc)
	}
	var out []*gpuDevice
	for pi, p := range plats {
		pname := ""
		if s, err := clString(p, clPlatformName, cl.getPlatformInfo); err == nil {
			pname = s
		}
		var nd uint32
		if rc := cl.getDeviceIDs(p, clDeviceTypeGPU, 0, nil, &nd); rc != clSuccess || nd == 0 {
			continue
		}
		devs := make([]uintptr, nd)
		if rc := cl.getDeviceIDs(p, clDeviceTypeGPU, nd, devs, nil); rc != clSuccess {
			continue
		}
		for di, dev := range devs {
			d := &gpuDevice{
				platformIdx:  pi,
				deviceIdx:    di,
				platformID:   p,
				deviceID:     dev,
				platformName: pname,
				grid:         workGridSize,
				local:        workLocalSize,
			}
			d.name, _ = clString(dev, clDeviceName, cl.getDeviceInfo)
			d.vendor, _ = clString(dev, clDeviceVendor, cl.getDeviceInfo)
			d.computeUnits, _ = clUint32(dev, clDeviceMaxCUs, cl.getDeviceInfo)
			d.maxClockMHz, _ = clUint32(dev, clDeviceMaxClock, cl.getDeviceInfo)
			d.globalMemBytes, _ = clUint64(dev, clDeviceGlobalMem, cl.getDeviceInfo)
			out = append(out, d)
		}
	}
	return out, nil
}

func resolveGPUs(spec string) ([]*gpuDevice, error) {
	spec = strings.TrimSpace(spec)
	if isGPUOff(spec) {
		return nil, nil
	}
	devs, err := listGPUDevices()
	if err != nil {
		if isGPUAuto(spec) {
			return nil, nil
		}
		return nil, err
	}
	if len(devs) == 0 {
		if isGPUAuto(spec) {
			return nil, nil
		}
		return nil, fmt.Errorf("opencl: no GPU devices found")
	}
	if isGPUAuto(spec) || isGPUAll(spec) {
		return devs, nil
	}
	if pi, di, ok := parseGPUIndex(spec); ok {
		for _, d := range devs {
			if d.platformIdx == pi && d.deviceIdx == di {
				return []*gpuDevice{d}, nil
			}
		}
		return nil, fmt.Errorf("opencl: no device %s", spec)
	}
	low := strings.ToLower(spec)
	for _, d := range devs {
		if strings.Contains(strings.ToLower(d.name), low) ||
			strings.Contains(strings.ToLower(d.platformName), low) ||
			strings.Contains(strings.ToLower(d.vendor), low) {
			return []*gpuDevice{d}, nil
		}
	}
	return nil, fmt.Errorf("opencl: no device matching %q", spec)
}

func parseGPUIndex(s string) (pi, di int, ok bool) {
	_, err := fmt.Sscanf(s, "%d:%d", &pi, &di)
	if err != nil {
		return 0, 0, false
	}
	return pi, di, true
}

// prepareGPUs resolves the selector and builds every chosen device. Auto mode
// falls back to the CPU path when OpenCL is unavailable or every device fails.
func prepareGPUs(spec string) ([]*gpuDevice, error) {
	cand, err := resolveGPUs(spec)
	if err != nil || len(cand) == 0 {
		return cand, err
	}
	var out []*gpuDevice
	var lastErr error
	for _, d := range cand {
		if err := d.ensureReady(); err != nil {
			lastErr = err
			continue
		}
		out = append(out, d)
	}
	if len(out) == 0 {
		if isGPUAuto(spec) {
			return nil, nil
		}
		return nil, lastErr
	}
	return out, nil
}

func generationGPUs() ([]*gpuDevice, error) {
	gpuChoiceOnce.Do(func() {
		gpuChoice, gpuChoiceErr = prepareGPUs(gpuSpec)
	})
	return gpuChoice, gpuChoiceErr
}

func printGPUDevices() error {
	devs, err := listGPUDevices()
	if err != nil {
		return err
	}
	if len(devs) == 0 {
		fmt.Println("no OpenCL GPU devices")
		return nil
	}
	for _, d := range devs {
		fmt.Printf("%d:%d  %s  [%s, %d CU, %d MHz]\n", d.platformIdx, d.deviceIdx, d.name, d.platformName, d.computeUnits, d.maxClockMHz)
	}
	return nil
}

func (d *gpuDevice) ensureReady() error {
	d.mu.Lock()
	defer d.mu.Unlock()
	return d.ensureReadyLocked()
}

func (d *gpuDevice) ensureReadyLocked() error {
	if d.ready {
		return nil
	}
	if d.initErr != nil {
		return d.initErr
	}
	if err := d.initLocked(); err != nil {
		d.initErr = err
		return err
	}
	d.ready = true
	return nil
}

func (d *gpuDevice) buildLog(prog uintptr) string {
	var size uintptr
	if rc := cl.getProgramBuildInfo(prog, d.deviceID, clProgramBuildLog, 0, nil, &size); rc != clSuccess || size == 0 {
		return ""
	}
	buf := make([]byte, size)
	if rc := cl.getProgramBuildInfo(prog, d.deviceID, clProgramBuildLog, size, unsafe.Pointer(&buf[0]), nil); rc != clSuccess {
		return ""
	}
	return strings.TrimRight(string(buf), "\x00")
}

func (d *gpuDevice) initLocked() error {
	var err int32
	devs := []uintptr{d.deviceID}
	ctx := cl.createContext(nil, 1, devs, nil, nil, &err)
	if ctx == 0 {
		return clError("clCreateContext", err)
	}
	queue := cl.createCommandQueue(ctx, d.deviceID, 0, &err)
	if queue == 0 {
		cl.releaseContext(ctx)
		return clError("clCreateCommandQueue", err)
	}
	src := append([]byte(workCLSource), 0)
	srcs := []uintptr{uintptr(unsafe.Pointer(&src[0]))}
	prog := cl.createProgramWithSource(ctx, 1, srcs, nil, &err)
	if prog == 0 {
		cl.releaseCommandQueue(queue)
		cl.releaseContext(ctx)
		return clError("clCreateProgramWithSource", err)
	}
	if rc := cl.buildProgram(prog, 1, devs, "", nil, nil); rc != clSuccess {
		e := clError("clBuildProgram", rc)
		if log := strings.TrimSpace(d.buildLog(prog)); log != "" {
			e = fmt.Errorf("%w: %s", e, log)
		}
		cl.releaseProgram(prog)
		cl.releaseCommandQueue(queue)
		cl.releaseContext(ctx)
		return e
	}
	kernel := cl.createKernel(prog, "nano_work", &err)
	if kernel == 0 {
		cl.releaseProgram(prog)
		cl.releaseCommandQueue(queue)
		cl.releaseContext(ctx)
		return clError("clCreateKernel", err)
	}
	buf := cl.createBuffer(ctx, clMemWriteOnly, 24, nil, &err)
	if buf == 0 {
		cl.releaseKernel(kernel)
		cl.releaseProgram(prog)
		cl.releaseCommandQueue(queue)
		cl.releaseContext(ctx)
		return clError("clCreateBuffer", err)
	}
	if rc := cl.setKernelArg(kernel, 0, unsafe.Sizeof(uintptr(0)), unsafe.Pointer(&buf)); rc != clSuccess {
		cl.releaseMemObject(buf)
		cl.releaseKernel(kernel)
		cl.releaseProgram(prog)
		cl.releaseCommandQueue(queue)
		cl.releaseContext(ctx)
		return clError("clSetKernelArg", rc)
	}
	d.ctx, d.queue, d.program, d.kernel, d.resultBuf = ctx, queue, prog, kernel, buf
	return nil
}

func rootWords(root [32]byte) [4]uint64 {
	return [4]uint64{
		binary.LittleEndian.Uint64(root[0:8]),
		binary.LittleEndian.Uint64(root[8:16]),
		binary.LittleEndian.Uint64(root[16:24]),
		binary.LittleEndian.Uint64(root[24:32]),
	}
}

func mixG(va, vb, vc, vd *uint64, mx, my uint64) {
	*va += *vb + mx
	*vd = bits.RotateLeft64(*vd^*va, -32)
	*vc += *vd
	*vb = bits.RotateLeft64(*vb^*vc, -24)
	*va += *vb + my
	*vd = bits.RotateLeft64(*vd^*va, -16)
	*vc += *vd
	*vb = bits.RotateLeft64(*vb^*vc, -63)
}

// preRound0 computes the round-0 column G outputs for columns 1..3, which
// depend only on the root, not on the nonce.
func preRound0(root [32]byte) [12]uint64 {
	const (
		workIV0 = 0x6a09e667f2bdc900
		workIV4 = 0x510e527fade682f9
		workIV6 = 0xe07c265404be4294
		iv0     = 0x6a09e667f3bcc908
		iv1     = 0xbb67ae8584caa73b
		iv2     = 0x3c6ef372fe94f82b
		iv3     = 0xa54ff53a5f1d36f1
		iv4     = 0x510e527fade682d1
		iv5     = 0x9b05688c2b3e6c1f
		iv6     = 0x1f83d9abfb41bd6b
		iv7     = 0x5be0cd19137e2179
	)
	s := [16]uint64{
		workIV0, iv1, iv2, iv3, iv4, iv5, iv6, iv7,
		iv0, iv1, iv2, iv3, workIV4, iv5, workIV6, iv7,
	}
	w := rootWords(root)
	mixG(&s[1], &s[5], &s[9], &s[13], w[1], w[2])
	mixG(&s[2], &s[6], &s[10], &s[14], w[3], 0)
	mixG(&s[3], &s[7], &s[11], &s[15], 0, 0)
	return [12]uint64{s[1], s[5], s[9], s[13], s[2], s[6], s[10], s[14], s[3], s[7], s[11], s[15]}
}

// setTaskArgs sets kernel args 1..5 (root words, difficulty) and 7..18
// (precomputed round-0 columns). Arg 6, the base nonce, is set per batch.
func (d *gpuDevice) setTaskArgs(root [32]byte, threshold uint64) error {
	words := rootWords(root)
	p := preRound0(root)
	args := [17]uint64{words[0], words[1], words[2], words[3], threshold,
		p[0], p[1], p[2], p[3], p[4], p[5], p[6], p[7], p[8], p[9], p[10], p[11]}
	for i, v := range args {
		idx := uint32(i + 1)
		if i >= 5 {
			idx++
		}
		val := v
		if rc := cl.setKernelArg(d.kernel, idx, 8, unsafe.Pointer(&val)); rc != clSuccess {
			return clError("clSetKernelArg", rc)
		}
	}
	return nil
}

// enqueueKernel runs one grid with d.local, falling back to a driver-chosen
// group size if the device rejects it.
func (d *gpuDevice) enqueueKernel(grid uintptr) int32 {
	g := grid
	for attempt := 0; ; attempt++ {
		var lp unsafe.Pointer
		if d.local != 0 && grid%d.local == 0 {
			l := d.local
			lp = unsafe.Pointer(&l)
		}
		rc := cl.enqueueNDRangeKernel(d.queue, d.kernel, 1, nil, unsafe.Pointer(&g), lp, 0, nil, nil)
		if rc == clSuccess || attempt > 0 || d.local == 0 || (rc != -54 && rc != -55) {
			return rc
		}
		d.local = 0
	}
}

func (d *gpuDevice) zeroResult() error {
	var zero [3]uint64
	if rc := cl.enqueueWriteBuffer(d.queue, d.resultBuf, clBlocking, 0, 24, unsafe.Pointer(&zero[0]), 0, nil, nil); rc != clSuccess {
		return clError("clEnqueueWriteBuffer", rc)
	}
	return nil
}

// generateWork searches nonces on the GPU until one clears threshold or ctx
// is cancelled. Work-items per launch is d.grid.
func (d *gpuDevice) generateWork(ctx context.Context, root [32]byte, threshold uint64) (WorkResult, error) {
	d.mu.Lock()
	defer d.mu.Unlock()
	if err := d.ensureReadyLocked(); err != nil {
		return WorkResult{}, err
	}
	start := time.Now()
	if err := d.setTaskArgs(root, threshold); err != nil {
		return WorkResult{}, err
	}
	if err := d.zeroResult(); err != nil {
		return WorkResult{}, err
	}
	base := rand.Uint64()
	grid := d.grid
	hashes := uint64(0)
	var res [3]uint64
	for {
		if ctx.Err() != nil {
			break
		}
		b := base
		if rc := cl.setKernelArg(d.kernel, 6, 8, unsafe.Pointer(&b)); rc != clSuccess {
			return WorkResult{}, clError("clSetKernelArg", rc)
		}
		gws := grid
		if rc := d.enqueueKernel(gws); rc != clSuccess {
			return WorkResult{}, clError("clEnqueueNDRangeKernel", rc)
		}
		if rc := cl.enqueueReadBuffer(d.queue, d.resultBuf, clBlocking, 0, 24, unsafe.Pointer(&res[0]), 0, nil, nil); rc != clSuccess {
			return WorkResult{}, clError("clEnqueueReadBuffer", rc)
		}
		hashes += uint64(gws)
		if res[0] != 0 {
			nonce := res[1]
			if nonce-base < uint64(gws) {
				if value := workValue(&root, nonce); value == res[2] && value >= threshold {
					return WorkResult{Nonce: nonce, Value: value, Hashes: hashes, Duration: time.Since(start)}, nil
				}
			}
			// Adjacent lanes racing on the result can tear it; clear and go on.
			if err := d.zeroResult(); err != nil {
				return WorkResult{}, err
			}
		}
		base += uint64(gws)
	}
	return WorkResult{Hashes: hashes, Duration: time.Since(start)}, nil
}

// rawHashRate hashes rawBenchBatches full grids without checking results.
func (d *gpuDevice) rawHashRate(root [32]byte) (uint64, time.Duration, error) {
	d.mu.Lock()
	defer d.mu.Unlock()
	if err := d.ensureReadyLocked(); err != nil {
		return 0, 0, err
	}
	if err := d.setTaskArgs(root, ^uint64(0)); err != nil {
		return 0, 0, err
	}
	base := uint64(0)
	if rc := cl.setKernelArg(d.kernel, 6, 8, unsafe.Pointer(&base)); rc != clSuccess {
		return 0, 0, clError("clSetKernelArg", rc)
	}
	gws := d.grid
	start := time.Now()
	for range rawBenchBatches {
		if rc := d.enqueueKernel(gws); rc != clSuccess {
			return 0, 0, clError("clEnqueueNDRangeKernel", rc)
		}
	}
	if rc := cl.finish(d.queue); rc != clSuccess {
		return 0, 0, clError("clFinish", rc)
	}
	return uint64(gws) * rawBenchBatches, time.Since(start), nil
}

// generateWorkGPUs searches on every chosen device concurrently; the first
// valid hit cancels the rest.
func generateWorkGPUs(ctx context.Context, devs []*gpuDevice, root [32]byte, threshold uint64) (WorkResult, error) {
	if len(devs) == 1 {
		return devs[0].generateWork(ctx, root, threshold)
	}
	gpuMultiMu.Lock()
	defer gpuMultiMu.Unlock()
	start := time.Now()
	cctx, cancel := context.WithCancel(ctx)
	defer cancel()
	type result struct {
		res WorkResult
		err error
	}
	ch := make(chan result, len(devs))
	for _, d := range devs {
		go func(d *gpuDevice) {
			r, err := d.generateWork(cctx, root, threshold)
			ch <- result{res: r, err: err}
		}(d)
	}
	var hashes uint64
	var win *WorkResult
	var firstErr error
	for range devs {
		r := <-ch
		if r.err != nil {
			if firstErr == nil {
				firstErr = r.err
			}
			continue
		}
		hashes += r.res.Hashes
		if win == nil && (r.res.Nonce != 0 || r.res.Value != 0) {
			tmp := r.res
			win = &tmp
			cancel()
		}
	}
	dur := time.Since(start)
	if win != nil {
		return WorkResult{Nonce: win.Nonce, Value: win.Value, Hashes: hashes, Duration: dur}, nil
	}
	if firstErr != nil {
		return WorkResult{}, firstErr
	}
	return WorkResult{Hashes: hashes, Duration: dur}, nil
}

// rawHashesTimed hashes flat out on one device for roughly target.
func (d *gpuDevice) rawHashesTimed(root [32]byte, target time.Duration) (uint64, error) {
	d.mu.Lock()
	defer d.mu.Unlock()
	if err := d.ensureReadyLocked(); err != nil {
		return 0, err
	}
	if err := d.setTaskArgs(root, ^uint64(0)); err != nil {
		return 0, err
	}
	base := uint64(0)
	if rc := cl.setKernelArg(d.kernel, 6, 8, unsafe.Pointer(&base)); rc != clSuccess {
		return 0, clError("clSetKernelArg", rc)
	}
	grid := d.grid
	start := time.Now()
	var hashes uint64
	for {
		for range 8 {
			if rc := d.enqueueKernel(grid); rc != clSuccess {
				return 0, clError("clEnqueueNDRangeKernel", rc)
			}
		}
		if rc := cl.finish(d.queue); rc != clSuccess {
			return 0, clError("clFinish", rc)
		}
		hashes += uint64(grid) * 8
		if time.Since(start) >= target {
			break
		}
	}
	return hashes, nil
}

// rawHashRateGPUs runs the raw benchmark on every device concurrently over a
// shared wall-clock window, so faster devices are not hidden by fixed work.
func rawHashRateGPUs(devs []*gpuDevice, root [32]byte) (uint64, time.Duration, error) {
	if len(devs) == 1 {
		return devs[0].rawHashRate(root)
	}
	gpuMultiMu.Lock()
	defer gpuMultiMu.Unlock()
	const target = 250 * time.Millisecond
	type result struct {
		hashes uint64
		err    error
	}
	ch := make(chan result, len(devs))
	start := time.Now()
	for _, d := range devs {
		go func(d *gpuDevice) {
			h, err := d.rawHashesTimed(root, target)
			ch <- result{hashes: h, err: err}
		}(d)
	}
	var hashes uint64
	var firstErr error
	for range devs {
		r := <-ch
		if r.err != nil {
			if firstErr == nil {
				firstErr = r.err
			}
			continue
		}
		hashes += r.hashes
	}
	dur := time.Since(start)
	if hashes == 0 && firstErr != nil {
		return 0, 0, firstErr
	}
	return hashes, dur, nil
}
