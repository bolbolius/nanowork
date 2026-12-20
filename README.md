# nanowork

AVX-512 blake2b in Go assembly, an OpenCL SIMT path for GPUs, plus a Nano work generator and a work server on top.

![Nano work_1 throughput by implementation](bench.svg)

About 12x faster than [nano-work-server](https://github.com/nanocurrency/nano-work-server) on the same CPU. The MX330 path is about 18% faster than nano-work-server's OpenCL build on this machine, and running the MX330 and the Iris Xe together reaches about 413 Mhash/s on a cold run. The CPU methods are 8-lane AVX-512 on amd64, AVX2 on amd64 (x/crypto's blake2b), 2-lane NEON on arm64, and scalar Go; auto picks the fastest available. The OpenCL path runs the same work_1 search on any OpenCL 1.2 GPU and falls back to the CPU when no device is available.

Write-ups: [Nano work in AVX-512](https://bolbolius.is-a.dev/blog/nano-work-in-avx512/) and [Tuning nanowork on CPU and OpenCL](https://bolbolius.is-a.dev/blog/tuning-nanowork/).

## Usage

    make                      # build ./nanowork
    ./nanowork -works 10      # generate works
    ./nanowork -bench         # throughput table
    ./nanowork -serve         # work server on 127.0.0.1:7076
    ./nanowork -gpu list      # OpenCL devices
    ./nanowork -gpu 0:0       # one GPU from the list
    ./nanowork -gpu hybrid    # all usable GPUs (same as auto)
    ./nanowork -gpu off       # CPU path
    ./nanowork -cpu avx2      # force a CPU method
    ./nanowork -cpu scalar    # pure Go
    go test -run '^$' -bench .

`-root` and `-difficulty` set the work target, `-threads` sets CPU workers, `-listen` sets the server address.

`-gpu` selects the GPU backend for generation: `auto` or `hybrid` (default) uses every usable OpenCL GPU, `off` disables GPUs, `list` prints devices, and a name substring or `platform:device` index as printed by `-gpu list` selects one. `-cpu` selects the CPU method: `auto` (default; AVX-512, then AVX2, then NEON, then scalar), `avx512`, `avx2`, `scalar`. AVX-512 and AVX2 are amd64 only; AVX2 runs x/crypto's blake2b AVX2 code. An explicit CPU method without a GPU selector forces the CPU. Passing both a GPU selector and a non-auto CPU method is an error. `-bench` uses the selected CPU method for its CPU rows and the selected GPU selector for its OpenCL rows.

## OpenCL GPU path

`work.cl` hashes one nonce per work-item with a scalar 64-bit state. Round-0 column Gs 1 through 3 depend only on the root, so the host precomputes their 12 outputs once per root and passes them as kernel arguments; the final round's dead diagonals are dropped. Work groups default to 512 items, bounded by device limits and the driver's preferred multiple, and each device's grid targets 2^19 work-items rounded up to a multiple of 6 work groups per compute unit. Generation uses the `nano_work_checked` kernel and queues 4 to 16 grids per readback, so later grids exit once the hit flag is set; raw benchmarks use `nano_work`. A hit claims a 32-bit atomic flag before writing its nonce and value, and the host recomputes every candidate with the Go scalar path before accepting it.

`auto` runs every usable GPU in parallel, each over its own random nonce range; the first valid hit cancels the others. A device that fails to open or compile is skipped in auto mode. More devices add throughput rather than reducing latency one-for-one, since the losing device finishes its in-flight batch.

OpenCL is loaded at run time with [purego](https://github.com/ebitengine/purego) (`libOpenCL.so.1` on Linux, `OpenCL.dll` on Windows). No headers, C compiler or `-lOpenCL` are needed to build, so `CGO_ENABLED=0` cross builds keep the GPU path. Missing OpenCL or a failed build falls back to the CPU path; an explicit `-gpu` name that cannot be opened is an error.

On this laptop (i5-1135G7, Iris Xe 80EU iGPU and MX330 dGPU, epoch 2 threshold, about 8.4M hashes per work, 100-work runs):

| device | raw Mhash/s | epoch 2 ms/work | Mhash/s |
|---|---:|---:|---:|
| NVIDIA GeForce MX330 (dGPU) | 314 | 26 | 309 |
| Mesa Intel Iris Xe (iGPU, rusticl) | 172 | 58 | 140 |
| both GPUs (`auto`) | 482 | 23 | 413 |

These numbers are from a cold 100-work run. On the MX330, nano-work-server's OpenCL build averaged about 260 Mhash/s across repeated 100- and 300-work runs: 258 Mhash/s pooled over 1000 works, with individual 100-work runs from 230 to 270. Cold and warm starts stayed within that spread, and the MX330's own rate is steady. The Iris Xe is the variable one. A cold run reached 172 Mhash/s raw and 140 Mhash/s for full work; warm or sustained runs come in lower, around 120 Mhash/s, and the hybrid total moves with it (a later run measured 383 Mhash/s with the Iris Xe at 116). Mesa's rusticl exposes only drivers named in `RUSTICL_ENABLE`; when the variable is unset, the code builds the list from the Mesa `*_dri.so` drivers installed on the machine before loading OpenCL.

## Releases

Tagging runs the workflow, tests, and publishes `linux/amd64`, `linux/arm64` and `windows/amd64` archives with sha256 files.

    git tag v0.1.0
    git push origin v0.1.0

## Work server

`-serve` speaks the nano-work-server API: `work_generate`, `work_validate`, `work_cancel`, `benchmark`, `status`. Responses match nano-work-server v0.3.0.

    curl -s -X POST 127.0.0.1:7076 -d '{"action":"work_generate","hash":"E89208...","difficulty":"fffff00000000000"}'

Without a difficulty it uses the epoch 1 threshold, like the original. Generation runs on the selected OpenCL GPU(s) when available, otherwise on the selected CPU method.

## How it works

Nano work_1 is `value = LE uint64 of blake2b-8(nonce_le || root)`, valid when `value >= threshold`. The root is the previous block hash, or the account public key for an account's first block. Thresholds are `fffffe0000000000` for epoch 2 and `fffffff800000000` for epoch 1.

Each attempt is one compression of 40 bytes, so `F8Asm` hashes eight nonces per call. `f_amd64.s` and `g_amd64.s` hold the AVX-512 assembly, `neon_arm64.s` the NEON kernel, `work.cl` the OpenCL kernel, `work.go` the generator, `server.go` the HTTP layer.

Tests check the assembly and the OpenCL kernel against the scalar reference, and two chain values against a node's `work_validate`.

## License

Copyright (C) 2026 Mahdi Babaei (Bolbolius). GPL-3.0-or-later, see [LICENSE](LICENSE).
