# nanowork

AVX-512 blake2b in Go assembly, plus a Nano work generator and a work server on top.

![Nano work_1 throughput by implementation](bench.svg)

About 7x faster than [nano-work-server](https://github.com/nanocurrency/nano-work-server) on the same CPU. In these benchmarks only its OpenCL build on a GPU is faster. The fast path is AVX-512 on amd64 and 2-lane NEON on arm64; other CPUs fall back to scalar Go at about 2 Mhash/s.

Longer write-up: [Nano work in AVX-512](https://bolbolius.is-a.dev/blog/nano-work-in-avx512/).

## Usage

    make                      # build ./nanowork
    ./nanowork -works 10      # generate works
    ./nanowork -bench         # throughput table
    ./nanowork -serve         # work server on 127.0.0.1:7076
    go test -run '^$' -bench .

`-root` and `-difficulty` set the work target, `-threads` sets workers, `-listen` sets the server address.

## Releases

Tagging runs the workflow, tests, and publishes `linux/amd64` and `windows/amd64` archives with sha256 files.

    git tag v0.1.0
    git push origin v0.1.0

The assembly is x86 only, so there is no arm64 build. Locally, `make` builds for the host. A one-off cross build is `CGO_ENABLED=0 GOOS=windows GOARCH=amd64 go build -o nanowork.exe .`

## Work server

`-serve` speaks the nano-work-server API: `work_generate`, `work_validate`, `work_cancel`, `benchmark`, `status`. Responses match nano-work-server v0.3.0.

    curl -s -X POST 127.0.0.1:7076 -d '{"action":"work_generate","hash":"E89208...","difficulty":"fffff00000000000"}'

Without a difficulty it uses the epoch 1 threshold, like the original.

## How it works

Nano work_1 is `value = LE uint64 of blake2b-8(nonce_le || root)`, valid when `value >= threshold`. The root is the previous block hash, or the account public key for an account's first block. Thresholds are `fffffe0000000000` for epoch 2 and `fffffff800000000` for epoch 1.

Each attempt is one compression of 40 bytes, so `F8Asm` hashes eight nonces per call. `g.s` and `f.s` hold the assembly, `work.go` the generator, `server.go` the HTTP layer.

Tests check the assembly against a scalar reference and two chain values against a node's `work_validate`.

## License

Copyright (C) 2026 Mahdi Babaei (Bolbolius). GPL-3.0-or-later, see [LICENSE](LICENSE).
