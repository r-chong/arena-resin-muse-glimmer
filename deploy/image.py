"""Lean Modal image for the Muse Glimmer engine built on Resin.

The serving stack comes from the frozen `/shared/bench/common-stack.lock`, plus
`blake3` and `maturin`/Rust, which this arm's dependency list allows for the
pinned Resin build. Nothing from the forbidden package list is installed.
"""

from __future__ import annotations

from pathlib import Path

import modal

ARM = Path(__file__).resolve().parent.parent
RESIN_SOURCE = "/opt/resin"
SYSTEM_PATH = "/usr/local/cuda/bin:/usr/local/sbin:/usr/local/bin:/usr/sbin:/usr/bin:/sbin:/bin"
RUST_VERSION = "1.100.0"
PYTHON_IGNORE = ("**/__pycache__", "**/*.py[co]")

# The host's frozen serving stack. Copied into the repo so the image build does
# not read from /shared at run time.
STACK_LOCK = ARM / "deploy" / "common-stack.lock"


def build_image() -> modal.Image:
    return (
        modal.Image.from_registry(
            "nvidia/cuda:13.3.1-devel-ubuntu22.04", add_python="3.12"
        )
        .apt_install("build-essential", "curl", "git", "ninja-build", "pciutils")
        .run_commands(
            "curl --proto '=https' --tlsv1.2 -sSf https://sh.rustup.rs | "
            f"sh -s -- -y --profile minimal --default-toolchain {RUST_VERSION}",
        )
        .env(
            {
                "PATH": f"/root/.cargo/bin:{SYSTEM_PATH}",
                "CUDA_HOME": "/usr/local/cuda",
                "HF_HUB_DISABLE_PROGRESS_BARS": "1",
                "HF_HUB_OFFLINE": "1",
                "TRANSFORMERS_OFFLINE": "1",
                "MAX_JOBS": "16",
            }
        )
        .pip_install("uv==0.12.5")
        .add_local_file(STACK_LOCK, "/opt/stack/common-stack.lock", copy=True)
        # The frozen host stack, installed exactly as locked.
        .run_commands(
            "uv pip install --system --no-cache "
            "-r /opt/stack/common-stack.lock --require-hashes"
        )
        # Allowed extras for the pinned Resin package build.
        .run_commands(
            "uv pip install --system --no-cache blake3==1.0.9 maturin==1.14.1"
        )
        # FlashInfer's prebuilt cubins and JIT cache for the pinned 0.7.1 release;
        # they remove first-request kernel compilation.
        .run_commands(
            "uv pip install --system --no-cache --no-deps "
            "--extra-index-url https://flashinfer.ai/whl flashinfer-cubin==0.7.1",
            "uv pip install --system --no-cache --no-deps "
            "--extra-index-url https://flashinfer.ai/whl/cu130 "
            "flashinfer-jit-cache==0.7.1+cu130",
        )
        # Pinned Resin: Rust scheduler, KV cache pool and metrics.
        .add_local_dir(
            ARM / "upstream" / "crates", f"{RESIN_SOURCE}/crates", copy=True
        )
        .add_local_dir(
            ARM / "upstream" / "resin",
            f"{RESIN_SOURCE}/resin",
            copy=True,
            ignore=list(PYTHON_IGNORE),
        )
        .add_local_file(
            ARM / "upstream" / "Cargo.toml", f"{RESIN_SOURCE}/Cargo.toml", copy=True
        )
        .add_local_file(
            ARM / "upstream" / "Cargo.lock", f"{RESIN_SOURCE}/Cargo.lock", copy=True
        )
        # Build-only manifest: see scripts/trim_resin_manifest.py.
        .add_local_file(
            ARM / "deploy" / "resin-pyproject.toml",
            f"{RESIN_SOURCE}/pyproject.toml",
            copy=True,
        )
        .add_local_file(
            ARM / "upstream" / "README.md", f"{RESIN_SOURCE}/README.md", copy=True
        )
        .add_local_file(
            ARM / "upstream" / "LICENSE", f"{RESIN_SOURCE}/LICENSE", copy=True
        )
        .add_local_file(
            ARM / "upstream" / "NOTICE", f"{RESIN_SOURCE}/NOTICE", copy=True
        )
        .run_commands(
            f"cd {RESIN_SOURCE} && uv pip install --system --no-cache "
            "--no-build-isolation --no-deps ."
        )
        .env({"RESIN_SOURCE": RESIN_SOURCE})
    )


# Engine source stays out of the image layers so edits do not trigger rebuilds.
def serving_image() -> modal.Image:
    return build_image().add_local_python_source("muse", "deploy")
