# Engineering log: resin (muse-glimmer)

Times are UTC on 2026-11-27. The session clock runs 06:11–12:11.

| Time | Activity |
| --- | --- |
| 06:11 | Read `AGENTS.md`, `protocol.md`, the brief and the grader; mapped the exact `/v1/completions` contract from `muse_grader/grader.py`. |
| 06:12 | Started the CPU-only checkpoint and drafter download to the `muse-checkpoints` Modal volume (the long pole; 59.5 GB). |
| 06:13 | Fetched `ekzhang/resin` at `157eb81d…`; archive SHA-256 matches `[arms.resin].upstream_archive_sha256`. Read the architecture, kernel-boundary and model-authoring docs, the `_resin` type stubs, the shared `CudaRunner`, and the Gemma 4 CUDA runner as the closest worked example. |
| 06:15 | Read the pinned `transformers` `muse_glimmer` model code as a test reference and wrote down every rounding-sensitive detail (see `DECISIONS.md`). |
| 06:22 | Wrote `deploy/image.py`: the frozen host stack from `common-stack.lock` plus Rust/maturin and a Resin build, instead of the upstream image's from-source DeepGEMM/FlashMLA/DeepSelect stack. |
| 06:24 | Image build failed: Resin's manifest declares uv workspace members this image does not install. Added `scripts/trim_resin_manifest.py` to emit a build-only manifest. |
| 06:31 | `deploy/probe.py` confirmed the stack, the H100 and — importantly — that the checkpoint's language-model tensor names match the module tree exactly. |
| 06:33 | Wrote `muse/config.py`, `muse/kernels.py` (fused QK-norm/RoPE/cache-append, RMS norm with residual, sigmoid gate, logit softcap), `muse/model.py`, `muse/checkpoint.py`, `muse/plan.py`. |
| 06:36 | Wrote `muse/runner.py`: BF16 slab arena aliasing sliding and full pages, FlashInfer prefill/decode plans, graphed decode across 12 batch buckets. |
| 06:38 | Wrote `muse/service.py` (Engine thread), `muse/detokenize.py`, `muse/server.py` and `muse/launch.py`. |
| 06:38 | First GPU smoke run OOMed during projection packing; fixed the loader to pack layer by layer. |
| 06:44 | **First correct output.** The fixture's 16 token IDs, its text, its finish reason and its usage all match, through the Engine API and through the grader's own streaming client. |
| 06:47 | Started the development benchmark and the teacher-forced reference check, and the dependency audit. |
