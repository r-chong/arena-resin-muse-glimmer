# Decisions: resin (muse-glimmer)

**Owner** marks decisions by the experiment owner. **Agent** marks routine,
reversible execution choices. Newest entries go at the bottom.

## Milestones

| Milestone | UTC time | Commit | Evidence |
| --- | --- | --- | --- |
| Arm created | 2026-11-27 06:04 | b73ab37 | repository initialized |
| First correct output | | | |
| Benchmark-ready server | | | |

## Run accounting

Session start 2026-11-27 06:11 UTC, deadline 2026-11-27 12:11 UTC
(`ARENA_DEADLINE_UTC`). Budget: 90 USD for this arm. Modal environment
`muse-glimmer-resin`. H100 80 GB list price on Modal is about 3.95 USD/hour,
so about 0.066 USD/GPU-minute; CPU-only jobs are a rounding error by
comparison.

| # | UTC | Job | Hardware | Minutes | Approx. USD | Purpose |
| --- | --- | --- | --- | --- | --- | --- |
| 1 | 06:12 | `deploy/download.py` | CPU x8 | ~4 | <0.05 | Populate checkpoint + drafter volume |
| 2 | 06:31 | `deploy/probe.py` | H100 | ~1.5 | ~0.10 | Verify pinned stack, GPU, tensor names |

## Log

### 2026-11-27 06:15 — **Agent** — Architecture research

Read the pinned `transformers==5.19.0` `muse_glimmer` model code as a test
reference (explicitly allowed; never imported in the serving path). The text
model is 52 layers, hidden 6656, intermediate 19968, 32 query heads and 2 KV
heads with head_dim 128, vocab 202048, untied `lm_head`.

Serving-relevant details the runner must reproduce:

- `layer_types` interleaves three `sliding_attention` layers (window 2048) with
  one `full_attention` layer, and `layer_rope_theta` is `0` on exactly the full
  layers, so **full attention is NoPE** and only sliding layers get RoPE
  (theta 500000).
- Attention normalizes Q and K with a *scaleless* RMS norm (FP32, rounded to
  BF16) and then multiplies Q by `qk_scale_factor = 3.87` on the already
  rounded BF16 value, on top of the ordinary `head_dim ** -0.5` scaling.
- The attention output is gated: `attn * sigmoid(gate_proj(x))`, where
  `gate_proj` reads the same post-norm input as Q/K/V.
- Every block norm is a *centered* RMS norm applying `1 + weight` in FP32; the
  two post-norms use `post_norm_eps = 1e-8` while the pre-norms and the final
  norm use `rms_norm_eps = 1e-5`. The final norm applies `weight`, not
  `1 + weight`.
- The embedding is a lookup followed by a weightless RMS norm.
- Logits are `cap * tanh(lm_head(h) * output_multiplier / cap)` with
  `cap = 20.0` and `output_multiplier = 0.19611613513818404`.

### 2026-11-27 06:20 — **Agent** — Text-only serving path

The checkpoint is multimodal (`image-text-to-text`), but the grader submits
token-ID prompts only and the scored workload is text (BFCL, WildChat, GSM8K
Platinum, MRCR). The runner loads the language model and **skips the vision
tower, adapter and projection** (about 3.7 GB of BF16 weights), which goes to
the KV cache instead. Image and video token IDs are therefore unsupported; the
server accepts token IDs and never renders media.

### 2026-11-27 06:22 — **Agent** — Lean serving image

`upstream/deploy/modal_image.py` installs the whole `resin-models-cuda`
dependency set, which builds DeepGEMM, FlashMLA and DeepSelect from source;
none of them is used by a dense BF16 GQA model. `deploy/image.py` instead
installs `/shared/bench/common-stack.lock` verbatim (its SHA-256 matches
`[inputs].common_stack_lock_sha256`), adds `blake3==1.0.9` and
`maturin==1.14.1` with Rust 1.100.0 — the extras this arm's dependency list
allows for the pinned Resin build — and builds `resin` from `upstream/`.
`scripts/trim_resin_manifest.py` writes a build-only copy of Resin's manifest
that drops the uv workspace tables referring to the `models/*` members this
image does not install; no Resin source is modified.

FlashInfer's `flashinfer-cubin==0.7.1` and `flashinfer-jit-cache==0.7.1+cu130`
are also installed from `flashinfer.ai`. They are prebuilt kernel artifacts for
the pinned `flashinfer-python==0.7.1` release (an allowed kernel library) and
they remove first-request JIT compilation. Nothing from the forbidden list is
installed; `pip list` evidence is in `results/`.

### 2026-11-27 06:31 — **Agent** — Stack verified on H100 (run #2)

`deploy/probe.py` on `GPU-708e9e33-d4c9-826a-2f8f-1e912f7b336f` (H100 80 GB
HBM3, sm90, 1980 MHz SM / 2619 MHz memory / 700 W): torch `2.15.0+cu132`,
flashinfer `0.7.1`, triton `3.9.0`, transformers `5.19.0`, cutlass `4.8.1`,
quack `0.6.5`, `resin 0.1.0` imported from the locally built Rust extension.
78.68 GiB of 79.19 GiB free before loading. The checkpoint's 1436 tensors use
exactly the module names the runner builds for the language model, so the
loader needs no key translation.

### 2026-11-27 06:35 — **Agent** — Cache geometry and reused Resin plan code

One slab holds a 64-token page of all 39 sliding layers' K and V (2.44 MiB);
the same bytes alias three full-attention pages, because
39 sliding layers / 13 full layers = 3 exactly. That is the geometry Resin's
Gemma 4 paged plan builder already implements (group 0 full history, group 1
sliding window, equal KV heads and head_dim, 64-token pages), so `muse/plan.py`
reuses `resin.models.gemma4.plan` rather than duplicating its CSR arithmetic.
Those helpers are part of the pinned Resin dependency.

Decode trims whole sliding pages that fall before the 2048-token read window
(`muse.plan.trim_window`), which cuts the sliding page table from the 97 pages
the Engine's physical lease retains to at most 34. Absolute positions and the
already-computed append destinations are untouched.

KV cache is **BF16, not FP8**: the scored gate allows at most a 0.5 % overall
teacher-forced mismatch rate and trusted replays measure 0.30–0.42 %, so
cache quantization is not worth the error budget.

### 2026-11-27 06:37 — **Agent** — Numerical fidelity choices

The runner's Triton kernels reproduce the reference's rounding sequence rather
than a more accurate one, because the gate compares against the pinned BF16
reference: norms accumulate in FP32 and round once; centered-norm multipliers
stay in FP32 (`1 + weight` rounded to BF16 would lose about 0.2 % on a typical
weight); Q is rounded to BF16 before and after the 3.87 multiply; RoPE uses the
reference's BF16 cos/sin tables with FP32 accumulation. `sm_scale` carries only
`head_dim ** -0.5`.

The logit softcap is applied in a single fused kernel. Every step of it is
monotonic, so it can only create ties, never reorder greedy candidates, and the
grader counts a mismatch only when the emitted token's reference logit is
strictly below the reference maximum.
