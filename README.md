<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="docs/logo.svg">
    <img src="docs/logo-light.svg" alt="malkin" width="560">
  </picture>
</p>

<p align="center"><b>Two CPU families. Nothing else.</b><br>
AVX-512 (Zen 4 / Zen 5, EPYC 9004/9005, Sapphire Rapids+) · Arm Neoverse-N1+ · one <code>docker run</code> · OpenAI and Anthropic API</p>

<p align="center">
  <a href="https://github.com/kekzl/malkin/actions/workflows/ci.yml"><img src="https://github.com/kekzl/malkin/actions/workflows/ci.yml/badge.svg" alt="CI"></a>
  <a href="https://github.com/kekzl/malkin/actions/workflows/codeql.yml"><img src="https://github.com/kekzl/malkin/actions/workflows/codeql.yml/badge.svg" alt="CodeQL"></a>
  <img src="https://img.shields.io/badge/C++-26-00599C?style=flat&logo=cplusplus" alt="C++26">
  <img src="https://img.shields.io/badge/LLVM-23-262D3A?style=flat&logo=llvm" alt="LLVM 23">
  <img src="https://img.shields.io/badge/ISA-AVX--512%20VNNI%20%7C%20NEON%20dotprod-9b5cff?style=flat" alt="ISA">
  <img src="https://img.shields.io/badge/license-MIT-blue?style=flat" alt="MIT">
</p>

**malkin is an LLM server for CPUs, built for two instruction sets only:** x86-64 with AVX-512 VNNI + BF16, and Armv8.2-A with dotprod (Neoverse-N1 and newer). Weights are repacked at load into panels for the CPU's dot-product instruction; prompt reading runs as a register-blocked VNNI GEMM, generation can verify draft tokens losslessly. On any other CPU it exits with the list of missing features.

### Measured on one Ryzen 7 9800X3D

| Qwen3, tokens/s, 8 threads | malkin prompt | llama.cpp prompt | | malkin answer | llama.cpp answer |
| --- | ---: | ---: | ---: | ---: | ---: |
| 4B Q8_0 | **506.7** | 116.83 | **4.34x** | 13.85 | 13.79 |
| 4B Q4_K_M | **513.5** | 241.07 | **2.13x** | 23.04 | 22.83 |
| 14B Q6_K | **167.4** | 116.31 | 1.44x | **5.32** | 4.69 |

<!-- [PROV: prompt columns: date=2026-10-29 hw=Ryzen7-9800X3D WSL2 branch=q6k-wide-epilogue cmd=malkin bench --ctx 4096 -pp 512 -tg 1 vs llama-bench -p 512 -n 0 -t 8 -r 1 (ghcr.io/ggml-org/llama.cpp:full build 8642541b2), interleaved with the main build, best of 3, host load 7-9 from other tenants. Answer columns: date=2026-10-29 commit=fee0379 cmd=`MALKIN_BUILD=build-q6 tools/bench_vs_llama.sh MODEL 16 128 3`, best of 3, host load 0.1 at the start (4B Q8_0), 12 at the end (14B)] -->

Prompt = 512-token prefill, answer = 128-token generation, same GGUF file in both engines. Answer speed without a draft model is memory-bound (both engines read every weight once per token; malkin streams 59-61 GB/s, `bench_layers`) and level with or ahead of llama.cpp; with a draft model (below) malkin generates the same tokens 1.85x to 2.38x faster.

**Same quality.** Perplexity on the same text and windows (`malkin ppl` vs `llama-perplexity -c 512`, 2040 tokens): 4B Q8_0 18.0245 vs 18.0256, 4B Q4_K_M 18.2496 vs 18.1540, 14B Q6_K 14.0375 vs 14.0468 (llama.cpp's error bar: ±1.41 and ±1.02).

**Answers with a draft model, lossless.** `--draft qwen3-0.6b-q4_k_m.gguf`: the draft proposes a chain of tokens plus its second choice at every step, the target checks the whole tree in one pass (same weight read as one token). Greedy output is byte-identical to plain decoding; sampled output follows the target's distribution exactly (rejection step, `tests/test_sampler.cpp`).

| Qwen3 target, Qwen3-0.6B Q4_K_M draft, tokens/s | llama.cpp | malkin | malkin + draft | |
| --- | ---: | ---: | ---: | ---: |
| 8B Q8_0 | 6.70 | 7.27 | **15.95** | **2.38x** |
| 4B-Instruct-2507 Q8_0 | 12.30 | 12.60 | **22.74** | **1.85x** |
| 14B Q6_K | 4.61 | 4.39 | **9.59** | **2.08x** |

<!-- [PROV: date=2026-10-29 hw=Ryzen7-9800X3D WSL2 commit=c4776b8 cmd=`tools/bench_decode.sh TARGET qwen3-0.6b-q4_k_m.gguf 200`: malkin run, 4 prompts (explanation, Python code, list, summary), 200 greedy tokens each, total tokens / total time; llama.cpp = llama-bench -p 0 -n 128 -t 8 -r 2 on the same GGUF; host load 5-10 from other tenants] -->

Four prompt types (explanation, code, list, summary), 200 greedy tokens each. llama.cpp column: `llama-bench` generation on its defaults (no draft). The 0.6B draft fits the original Qwen3 release (8B) better than the newer 4B-Instruct-2507 post-training (one-prompt runs: 55 % vs 47 % of drafts accepted). Draft from the Hugging Face weights: `llama.cpp:full --convert --outtype q8_0 Qwen3-0.6B`, then `--quantize ... Q4_K_M`.

**Against llama.cpp with its own draft** (`llama-speculative-simple --spec-type draft-simple`, same 0.6B Q4_K_M draft, greedy, same 4 prompts, best of draft length 4 / 8 / 16): Qwen3-8B Q8_0 10.32 tok/s, malkin + draft 15.95 tok/s, **1.55x** (`tools/bench_spec_llama.sh`).

**Concurrent requests, continuous batching.** `serve` decodes up to `--parallel` requests (default 4) in one forward pass per step: every weight is read once for all of them. Greedy answers are byte-identical to one request at a time (`tools/check_parallel.sh`).

| Qwen3, aggregate tokens/s, N requests of 128 tokens at once | slots | llama-server | malkin | |
| --- | ---: | ---: | ---: | ---: |
| 4B Q8_0, N = 1 | 4 | 12.83 | 14.01 | 1.09x |
| 4B Q8_0, N = 4 | 4 | 40.96 | **53.61** | **1.31x** |
| 4B Q8_0, N = 8 | 8 | 58.01 | **100.07** | **1.73x** |
| 14B Q6_K, N = 4 | 4 | 16.98 | **19.88** | **1.17x** |

<!-- [PROV: date=2026-10-29 hw=Ryzen7-9800X3D WSL2 branch=parallel-slots cmd=`tools/bench_parallel.sh URL N 128` against `malkin serve --ctx 4096 --parallel S` and `llama-server -t 8 -np S -c 4096*S` (ghcr.io/ggml-org/llama.cpp:full), interleaved, best of 2 (14B: 1 round), host load 5] -->

**Draft model with concurrent requests.** With `--draft`, every decoding request gets its own draft proposal in each step (draft passes batched across requests), and all trees are verified in the same target pass. Greedy answers stay byte-identical to plain decoding (`OUT=dir tools/check_parallel.sh`, 8 concurrent requests, with and without draft).

| Qwen3-8B Q8_0, aggregate tokens/s, N requests of 128 tokens, 8 slots | llama-server | malkin | malkin + draft | vs llama.cpp |
| --- | ---: | ---: | ---: | ---: |
| N = 1 | 7.05 | 7.53 | **22.30** | **3.16x** |
| N = 2 | 12.72 | 14.78 | **28.63** | **2.25x** |
| N = 4 | 23.42 | 29.41 | **50.17** | **2.14x** |
| N = 8 | 37.66 | 56.98 | **73.06** | **1.94x** |

<!-- [PROV: date=2026-10-29 hw=Ryzen7-9800X3D WSL2 branch=batched-spec cmd=`tools/bench_parallel.sh URL N 128` against `malkin serve --ctx 4096 --parallel 8 [--draft qwen3-0.6b-q4_k_m.gguf]` and `llama-server -t 8 -np 8 -c 32768` (ghcr.io/ggml-org/llama.cpp:full, no draft), interleaved, best of 2, host load 6-8] -->

### Measured on a 4-vCPU EPYC 9634 VPS

Shared cloud slice (netcup, 8 GB RAM, a production host), not bare metal: llama.cpp tg128 on the same file ranged 28.69-44.83 tok/s between rounds.

| Qwen3, 4 threads, best of 3 | pp512 malkin | pp512 llama.cpp | tg128 malkin | tg128 llama.cpp |
|---|---:|---:|---:|---:|
| 0.6B Q8_0 | **369.4** | 163.40 | 24.35 | **25.86** |
| 0.6B Q4_K_M | **328.0** | 184.04 | 26.08 | **39.86** |
| 1.7B Q4_K_M, `MALKIN_NO_WIDE=1` | **125.7** | 77.83 | 14.45 | **21.36** |

| Decode, 4 threads | EPYC VPS | 9800X3D |
|---|---:|---:|
| `bench_layers` Q8_0 / Q4_K / Q6_K, GB/s (1.7B shapes, 16 layers) | 32.49 / 25.45 / 18.26 | 63.78 / 66.93 / 54.02 |
| attention per token, 0.6B Q4_K_M (`MALKIN_PROFILE=1`) | 2.73 ms | 0.36 ms |
| 1.7B Q4_K_M plain / + 0.6B draft, tok/s (4 prompts) | 14.55 / 5.88 | 47.5 / 47.7-59.6 |

<!-- [PROV: date=2026-10-29 hw=EPYC 9634 4 vCPU KVM (kekz.org) image=main 2228899 (draft row: PR #19 build, merged as 206b2d7) cmd=`malkin bench --ctx 4096 -pp 512 -tg 128` vs `llama-bench -p 512 -n 128 -t 4 -r 1` (ghcr.io/ggml-org/llama.cpp:full-b11960), interleaved, best of 3, docker --memory 2g (1.7B: 2500m), host load 2-6 from the runs themselves, steal 0 at idle. 9800X3D column: same binaries, OMP_NUM_THREADS=4 / --threads 4, load 0.2-2] -->

### Measured on a 4-vCPU Neoverse-N1 VPS

Ampere Altra cloud slice (netcup, 8 GB RAM, a production host). NEON panel GEMM (`sdot` by lane, 16 rows per panel, compact panels only); prompt attention in blocks of 4 rows (token x head) per K/V row load.

| Qwen3, 4 threads, best of 3 | pp512 row path | pp512 now | pp512 llama.cpp | tg128 row path | tg128 now | tg128 llama.cpp |
|---|---:|---:|---:|---:|---:|---:|
| 0.6B Q8_0 | 31.0 | **209.3** | 202.15 | 14.48 | 20.54 | **27.52** |
| 0.6B Q4_K_M | 42.8 | 138.7 | **143.49** | 18.25 | 21.67 | **33.02** |
| 1.7B Q4_K_M | 16.7 | 52.7 | **54.91** | 9.64 | 11.47 | **14.26** |

| Neoverse-N1 VPS | row path | now |
|---|---:|---:|
| `bench_gemm` n=1, 1 thread, 2048x6144: Q8_0 / Q4_K / Q6_K ms (9800X3D: 0.11 / 0.08 / 0.16) | 2.62 / 1.58 / 2.05 | 1.29 / 0.90 / 1.88 |
| `bench_layers` Q8_0 / Q4_K / Q6_K GB/s (1.7B shapes, 16 layers) | no panels | 29.08 / 22.36 / 18.88 |
| attention share of a 512-token prompt (0.6B Q8_0, `MALKIN_PROFILE=1`; 53.2 % before blocks) | 68.3 % | 37.7 % |
| tg128 from an empty context, 0.6B Q8_0 (llama-bench measures there) | | 27.56-28.96 |
| 1.7B Q4_K_M plain / + 0.6B draft, tok/s (4 prompts) | 10.87 / 4.12 | |

<!-- [PROV: date=2026-10-29 hw=Neoverse-N1 4 vCPU KVM (netcup ARM, pkranefoer host) row path: image=main 978d083; now: branch attn-block, linux/arm64; kernel rows from the neon-panels build cmd=`malkin bench --ctx 4096 -pp 512 -tg 128` (tg after the prompt) vs `llama-bench -p 512 -n 128 -t 4 -r 1` (ghcr.io/ggml-org/llama.cpp:full-b11960, tg from an empty context), interleaved, best of 3, docker --memory 2500m, host load 3.4 at start, 3.9 at end (the runs themselves); llama.cpp tg ranged 26.26-33.02 between rounds] -->

### An 8B model in 6 GB on 4 cores

Qwen3-8B Q4_K_M (4795 MiB file) under `docker run --memory 6g --cpuset-cpus 0,2,4,6`, default settings apart from the two slots:

```bash
docker run --rm --memory 6g -p 127.0.0.1:8080:8080 -v /path/to/models:/models:ro \
  ghcr.io/kekzl/malkin:latest --model /models/Qwen3-8B-Q4_K_M.gguf --parallel 2 --ctx 2048
```

| 4 threads, 6 GB limit, 9800X3D | malkin | llama.cpp |
|---|---:|---:|
| Prompt, pp512 tok/s | **160.7-164.9** | 81.24 |
| Answer, tg64 tok/s | 11.37-11.54 | 11.21 |
| Two concurrent requests, aggregate tok/s | 22.50 | - |
| Anonymous memory after load, MiB | 4628 | - |
| Anonymous peak, 512-token prompt + 64 tokens, MiB | 4707 | - |
| KV cache for 2 x 2048 tokens when full, GiB | 0.29 | - |

Where the memory goes: 4544 MiB packed panels (the GGUF pages of packed weights are unmapped again), the KV cache as int8 with one scale per head row (half of BF16) in pages that become resident as the context fills, token embeddings read from the file row by row. Wide prompt panels (another 8061 MiB for this model, pp512 184.6 tok/s with 24 GB) are packed only if the free RAM covers them plus the KV cache plus 512 MiB; 0.1.0 packed them always and was OOM-killed here.

<!-- [PROV: date=2026-11-17 hw=Ryzen7-9800X3D WSL2 image=main df3f64a (wide row: branch lowmem-8b, --memory 24g) cmd=`malkin bench --threads 4 --parallel 2 --ctx 2048 -pp 512 -tg 64` in `docker run --memory 6g --memory-swap 6g --cpuset-cpus 0,2,4,6`, 2 rounds, vs `llama-bench -p 512 -n 64 -t 4 -r 2` (ghcr.io/ggml-org/llama.cpp:full) with the same docker limits; concurrent: `tools/bench_parallel.sh URL 2 128` (branch kv-q8); memory: cgroup memory.stat anon and /proc/PID/smaps of `malkin serve`; host load 0.2-3.3. Not measured on the EPYC or Neoverse VPS] -->

### Where malkin loses, and what it is not

- **Two ISAs.** No AVX2-only x86, no Apple, no SVE paths yet (Neoverse-V1/V2 run the N1 kernels).
- **Q6_K prompt reading** is 1.44x llama.cpp, not 2x: its scale per 16 weights needs a float multiply per 4 `vpdpbusd` on the same ports (one core: 0.43 TMAC/s, 0.51 in an ablation build without scales).
- **Answers without a draft model** are level with llama.cpp on the 9800X3D: memory bandwidth, not compute, sets the pace. llama.cpp can run a draft model too; the tables compare both engines on their defaults.
- **Small VMs.** On the 4-vCPU EPYC VPS answers are 6-35 % slower than llama.cpp: a fixed cost per token (attention 2.73 ms vs 0.36 ms on the 9800X3D) and Q4_K/Q6_K decode kernels below the Q8_0 bandwidth. A 0.6B draft slows a 1.7B target there 2.5x.
- **RAM.** Packed panels are copies of the weights: a model takes about its GGUF size in anonymous memory, K-quant models about 3x where the host has room for wide panels (Qwen3-1.7B Q4_K_M, 1223 MiB file: 3912 MiB with ctx 4096, 1788 MiB with `MALKIN_NO_WIDE=1`). The auto context fills half of what remains.
- **One architecture:** Qwen3 dense (`qwen3`). No MoE, no vision, no tool calls yet.
- **Neoverse** reads prompts within 5 % of llama.cpp (0.6B Q8_0 3.5 % faster) and answers 1.2-1.5x slower on a Neoverse-N1 VPS (table above; malkin tg runs after the 512-token prompt). Attention still took 38 % of prompt reading there (measured with the former BF16 KV cache; the int8 KV cache is not measured on a Neoverse yet).

## Quick start

```bash
docker run --rm -p 127.0.0.1:8080:8080 -v /path/to/models:/models:ro \
  ghcr.io/kekzl/malkin:latest --model /models/Qwen3-8B-Q8_0.gguf --draft /models/qwen3-0.6b-q4_k_m.gguf

curl -s localhost:8080/v1/chat/completions -H 'Content-Type: application/json' \
  -d '{"model":"x","messages":[{"role":"user","content":"Hello!"}],"max_tokens":64}'
```

| Install | How |
|---|---|
| Image | `ghcr.io/kekzl/malkin:<version>` or `:latest`, one manifest for `linux/amd64` and `linux/arm64` |
| Binary | `malkin-<version>-linux-{x86_64,aarch64}.tar.gz` from [Releases](https://github.com/kekzl/malkin/releases), unpack, run `bin/malkin` (libc++ and libomp bundled, needs glibc 2.38+) |
| Source | `docker build -t malkin:local .`; arm64 from an amd64 host, cross-compiled: `docker buildx build --platform linux/arm64 -t malkin:arm64 .` |

Release images and tarballs are signed keyless with cosign:

```bash
cosign verify ghcr.io/kekzl/malkin:latest --certificate-oidc-issuer https://token.actions.githubusercontent.com \
  --certificate-identity-regexp '^https://github\.com/kekzl/malkin/\.github/workflows/release\.yml@refs/tags/'
cosign verify-blob --bundle malkin-0.3.0-linux-x86_64.tar.gz.sigstore.json \
  --certificate-oidc-issuer https://token.actions.githubusercontent.com \
  --certificate-identity-regexp '^https://github\.com/kekzl/malkin/\.github/workflows/release\.yml@refs/tags/' \
  malkin-0.3.0-linux-x86_64.tar.gz
```

## What it serves

| Surface | Paths |
|---|---|
| OpenAI | `/v1/chat/completions`, `/v1/completions`, `/v1/models` (SSE streaming, `stream_options.include_usage`) |
| Anthropic | `/v1/messages` (SSE streaming, `thinking` blocks) |
| Retrieval | `/v1/embeddings` (Qwen3-Embedding: state of the appended `<\|endoftext\|>` token, L2-normalized; `dimensions`, `encoding_format` float or base64), `/v1/rerank` (Qwen3-Reranker: P("yes"), `top_n`, `instruction`, `return_documents`) |
| Ops | `/health` |

Hybrid reasoning models: `<think>` output goes to `reasoning_content` (OpenAI) or a `thinking` block (Anthropic); `chat_template_kwargs.enable_thinking=false` turns it off. The KV of the longest common token prefix with the previous request is reused. Responses carry `timings` (prefill and generation tokens/s, `draft_n`, `draft_n_accepted`).

## Models

| | Supported |
|---|---|
| Architecture | `qwen3` (dense) |
| Weights | F32, F16, BF16, Q8_0, Q4_K, Q5_K, Q6_K |
| Tokenizer | byte-level BPE (`gpt2`), pre-tokenizers `qwen2`, `llama-bpe` |
| Chat format | ChatML (`<|im_start|>`) |
| KV cache | int8, one scale per head row (half of BF16) |

## How it works

| Piece | What it does |
|---|---|
| Panels | 16 weight rows interleaved per 64-byte vector, one `vpdpbusd` lane per row; compact panels (about GGUF size) for generation, wide panels (one byte per weight) for K-quant prompt reading |
| GEMM | 2 panels x up to 6 tokens per call, activations as Q8 blocks of 32 with per-half sums for the K-quant minimum terms; work handed out dynamically per (panel pair, token chunk) |
| Attention | the query heads of one KV head (GQA) share every K/V row load; vectorized exp |
| Speculation | greedy: draft top-1 chain + top-2 sibling per depth, verified as a tree (each node attends to the prefix and its ancestors, RoPE at its depth), accepted path compacted in the KV cache; sampling: chain with the exact rejection step |
| Threads | one engine thread, one OpenMP pool; physical cores for both phases (prefill 348.1 vs 188.7 tok/s on 16 SMT threads, 9800X3D) |
| Memory | one panel buffer per model, GGUF pages of packed weights unmapped; KV cache int8 with one scale per head row, resident as the context fills; wide panels only where the RAM holds them |
| NUMA | panels first-touched in parallel while packing, so pages spread across EPYC NPS2/NPS4 nodes |

## CLI

```
malkin [serve] --model PATH [--host 0.0.0.0] [--port 8080] [--ctx N] [--threads N] [--threads-batch N]
               [--draft PATH] [--n-draft N]
malkin run     --model PATH -p TEXT [-n 512] [--temp 0] [--no-think] [--draft PATH]
malkin bench   --model PATH [-pp 512] [-tg 128]
malkin ppl     --model PATH -f FILE [--window 512]
```

| Environment | Effect |
|---|---|
| `MALKIN_NO_WIDE=1` | never pack wide prompt panels, also where the RAM would hold them (saves 1.09 bytes per Q4_K/Q5_K weight, 1.20 per Q6_K weight of RAM) |
| `MALKIN_NO_PACK=1` | row-by-row kernels only (A/B reference) |
| `MALKIN_KV_HUGE=1` | KV cache in huge pages (resident in 2 MiB steps; 8B pp1536 151.2-152.0 vs 146.8-150.1 tok/s with 4 KiB pages, main 150.4-151.1) |
| `MALKIN_PROFILE=1` | wall time per forward stage at exit |

## Build and test

Toolchain: C++26, LLVM 23 (clang, lld, libc++, libomp), CMake 4.4, Ninja 1.13, all in Docker.

```bash
docker build --target test .                          # x86 kernel + sampler tests (kernels skip without AVX-512 BF16)
docker build --target test --platform linux/arm64 .   # same through qemu, Neoverse-N1 CPU model
tests/api_smoke.sh http://127.0.0.1:8080              # 18 API checks against a running server
tools/bench_vs_llama.sh /path/model.gguf 512 128 2    # malkin vs llama.cpp, back to back
```

## Roadmap

1. Answer speed on Neoverse and small VMs (1.2-1.5x behind llama.cpp): attention over long contexts, Q4_K/Q6_K decode kernels; prompt attention blocks on AVX-512 too; Q6_K with 256-value activation blocks (one token-scale multiply per superblock).
2. Long context: adaptive-precision attention after [APA](https://github.com/kekzl/apa) (INT8 cold KV tiles, exact hot tiles).
3. Architectures: `qwen3moe`, Gemma, gpt-oss (MXFP4); tool calling, Jinja chat templates.

MIT. Sibling project for NVIDIA Blackwell GPUs: [imp](https://github.com/kekzl/imp).

## Author

Built by [Raph](https://github.com/kekzl), who also runs [AImeric](https://aimeric.de/?utm_source=github): online training on AI literacy, cyber security and data protection for companies (in German).
