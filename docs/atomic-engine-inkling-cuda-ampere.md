# Inkling 2 Mini on discrete CUDA (Ampere 10 GiB and under)

Status: **experimental admission patch, compile-checked only. No GPU run has
qualified this profile.** It opens the existing fixed-budget discrete CUDA
streaming loader to `inkling2_loop` models so a card like the RTX 3080 10 GB
can serve the AtomicChat Inkling 2 Mini GGUFs with MoE experts streamed from
SSD. Everything the Metal profile does with fused kernels falls back to the
generic graph on CUDA; no new CUDA kernels were needed because the fork's
CUDA backend already covers the AD quant types (IQ2_XXS, IQ3_S, IQ4_NL and
the fork-added Q2_0, all with mmq instances, dequant converts and get_rows).

This document mirrors the style of the other qualification records. The
numbers below are computed from the GGUF header of
`AtomicChat/Inkling-2-Mini-GGUF` revision `3095098` (AD-IQ2_M), not measured.

## Model geometry (from the GGUF metadata)

- 24 physical layers; loop core layers 6-18 repeated for 3 passes -> 48 KV cache slots.
- n_embd 2304, 24 query heads, 8 KV heads, head dim 128, sliding-window 1024 pattern.
- 128 experts, 8 used per token, expert FFN 1152 (fused gate_up 2304x2304,
  down 1152x2304 per expert).
- AD-IQ2_M totals: resident (non-expert) tensors **1.30 GiB**, expert tensors
  **6.92 GiB**, file ~8.7 GB. Resident means attention, embeddings, output
  head, norms, convs and loop control - everything except `*_exps` tensors.

## What blocked CUDA before this patch

Three explicit gates rejected the architecture; the machinery itself is
arch-generic (per-projection staged expert matmuls on the CUDA backend from
an observed allocation pool, the same path LFM2.5 and Qwen4Exp use):

1. `common/atomic-budget.cpp` - the discrete loader accepted only `lfm2moe`
   and `qwen4exp` and threw for everything else.
2. `src/llama-model.cpp` (`load_tensors`) - looped Inkling2 expert streaming
   required an engine budget on one `MTL0` Metal device.
3. `src/llama-expert-executor.cpp` - the expert quant-type gate admitted
   Q2_0 / IQ2_XXS / IQ3_S / IQ4_NL / Q5_0 only for Inkling-on-Metal or
   Qwen4Exp.

The patch admits `inkling2_loop` at all three, with `n_ubatch <= 8` (mirrors
the Qwen4Exp CUDA bound, keeps the staged expert wave small), and keeps the
full-offload requirement: all 48 cache slots on the one CUDA device. Full
offload is cheap here because streamed experts never allocate VRAM.

DSpark drafting (`-md`, `--spec-type draft-dspark`) is still Metal-only
(`budgeted Inkling2 DSpark requires streamed Inkling 2 Mini on Metal` in
`common/common.cpp`) and is rejected as before. Run without a draft.

## VRAM / RAM budget math for a 3080 10 GB (AD-IQ2_M, c 4096)

Engine-admitted VRAM (what `--engine-vram-mib` caps):

| Component | Size |
|---|---:|
| Resident weights | 1.30 GiB |
| KV cache, 48 slots x 4096 tok, q4_0 K + q4_0 V (flash attention on) | ~0.16-0.22 GiB |
| KV cache, q4_0 K + f16 V (flash attention off) | ~0.50 GiB |
| Compute/graph workspace (ub 8, batch 256) | ~0.3-0.6 GiB (estimate) |
| Expert staging wave (<= 8 rows, <= 2 MiB slices) | <0.1 GiB |

CUDA driver/runtime allocations are outside the engine ledger; allow roughly
0.7-1.0 GiB on Linux. Total lands around 3-4 GiB, well under 10 GiB, leaving
headroom for a desktop session. Suggested starting caps:
`--engine-ram-mib 4096 --engine-vram-mib 6144`. The RAM ledger carries the
existing 2 GiB runtime envelope plus host staging; expert bytes themselves
come from `pread` and the OS page cache, so keep at least 16 GB of system RAM
and expect the first cold pass to be slower than warm repeats.

Decode cost per token is expert reads: 8 experts x ~(1.37 MiB gate_up +
0.83 MiB down) x 24 physical layers ~= 420 MB worst case before cache hits.
On a ~2-3 GB/s NVMe that bounds decode near 5-10 tok/s, similar to the M3 Pro
8 GiB Metal result (~10 tok/s) in the release notes. AD-Q4_K experts are
~2.4x larger and stream correspondingly slower; AD-IQ2_XXS-Q2 and AD-IQ1_S
shrink the stream further at quality cost.

## Build (Linux, CUDA)

```sh
cmake -B build-cuda -DGGML_CUDA=ON -DCMAKE_CUDA_ARCHITECTURES=86
cmake --build build-cuda --target llama-server -j"$(nproc)"
```

Ampere is sm_86 (3080/3090); use `86` or leave the default native detection.
CUDA 12.x or 13.x toolkits both build this tree's sm_86 path.

## Launch (3080 10 GB)

```sh
./build-cuda/bin/llama-server \
  -m Inkling-2-Mini-AD-IQ2_M.gguf \
  --device CUDA0 -ngl 99 -fit off \
  --engine-ram-mib 4096 --engine-vram-mib 6144 \
  -c 4096 -b 256 -ub 8 -np 1 -t 8 -tb 8 \
  -fa on -ctk q4_0 -ctv q4_0 \
  --temp 0 --cache-ram 0 --ctx-checkpoints 0 --no-warmup --metrics \
  --alias inkling-2-mini --host 127.0.0.1 --port 8080
```

Notes:

- `-ngl 99` (anything above the 48 cache slots) is required; the looped model
  rejects partial offload with expert streaming.
- Flash attention and the per-head relative mask: Inkling's attention adds a
  per-head gathered bias (`kq_b`) into the FA mask. This tree's CUDA FA
  kernel selection (ggml/src/ggml-cuda/fattn.cu) admits masks with a head
  dimension via its non-GQA-optimized kernels, so `-fa on` is expected to
  run and keeps q4_0 V legal. **Verify before trusting it** (below). If the
  numbers drift or the op lands on CPU (watch the log for fallback), run
  `-fa off -ctk q4_0 -ctv f16` instead; non-FA forbids quantized V cache.
- Do not pass `-md`/DSpark flags; Metal-only today.
- `--engine-budget-mib` (the unified-memory flag from the Metal README) is
  not the discrete path; use the RAM/VRAM pair.

## Qualification procedure before any speed claim

1. Server starts and stays under both caps (`llamacpp:engine_memory_ram_*`
   and `llamacpp:engine_memory_vram_*` gauges via `--metrics`).
2. Correctness: 64 greedy tokens at temp 0 with `-fa on` must match the same
   64 tokens with `-fa off`, and ideally match a Metal or CPU reference run
   of the same GGUF and prompt.
3. Report TTFT/decode/peak RSS per the bench script style used for Metal
   (`tools/expert-source/bench-inkling-metal.py` is Metal-specific; a CUDA
   equivalent is future work).

## Known gaps

- Not run on any GPU yet. First target: any Ampere 10 GB (or smaller) card;
  a 16 GB Blackwell card can smoke-test the code path but says nothing about
  sm_86 numerics.
- Prefill at batch 256 streams the full expert set per wave; expect slow cold
  prompts (the Metal 8 GiB profile shows the same shape).
- The class-lru expert cache and the loop-age policy were tuned on Metal
  timing; hit rates on a discrete card are unmeasured.
- No upstream issue/PR filed; this lives in the fork only.
