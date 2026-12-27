"""GGUF FP16 preparation, imatrix calibration, quantization, and host telemetry helpers."""

from __future__ import annotations

import json
import os
import shutil
import subprocess
from dataclasses import dataclass
from pathlib import Path

from huggingface_hub import snapshot_download

from .corpus import write_corpora
from .models import QUANT_MATRIX, ModelSpec, QuantSpec


@dataclass
class BenchmarkRecord:
    record_id: str
    timestamp_utc: str
    model_slug: str
    model_name: str
    hf_source: str
    hf_target_repo: str
    params_b: float
    quant: str
    imatrix_used: bool
    bpw: float
    weight_bytes: int
    weight_gib: float
    hardware_id: str
    hardware_label: str
    backend: str
    memory_budget_gib: float
    status: str
    oom_reason: str | None
    pp512_tok_s: float | None
    pp512_std: float | None
    tg128_tok_s: float | None
    tg128_std: float | None
    ppl: float | None
    ppl_base_fp16: float | None
    mean_kld: float | None
    p99_kld: float | None
    median_kld: float | None
    max_kld: float | None
    rms_delta_p_pct: float | None
    same_top1_pct: float | None
    avg_watts: float | None
    joules_per_token: float | None
    peak_mem_mib: float | None


def default_cache_dir() -> Path:
    return Path.home() / ".cache" / "hf-bench"


def _idle_prefix() -> list[str]:
    chrt = shutil.which("chrt")
    ionice = shutil.which("ionice")
    prefix: list[str] = []
    if chrt:
        prefix.extend([chrt, "--idle", "0"])
    if ionice:
        prefix.extend([ionice, "-c3"])
    return prefix


def _run_logged(cmd: list[str], *, idle: bool = True) -> str:
    full_cmd = (_idle_prefix() + cmd) if idle else cmd
    print(f"+ {' '.join(full_cmd)}", flush=True)
    proc = subprocess.run(full_cmd, check=True, capture_output=True, text=True)
    return f"{proc.stdout}\n{proc.stderr}"


def _read_rapl_uj() -> int | None:
    rapl = Path("/sys/class/powercap/intel-rapl:0/energy_uj")
    try:
        return int(rapl.read_text(encoding="utf-8").strip())
    except (OSError, ValueError):
        return None


def _read_mem_available_mib() -> float | None:
    try:
        for line in Path("/proc/meminfo").read_text(encoding="utf-8").splitlines():
            if line.startswith("MemAvailable:"):
                kib = int(line.split()[1])
                return kib / 1024.0
    except (OSError, ValueError, IndexError):
        return None
    return None


def model_work_dir(cache_dir: Path, spec: ModelSpec) -> Path:
    d = cache_dir / "models" / spec.slug
    for sub in ("gguf", "quality", "bench"):
        (d / sub).mkdir(parents=True, exist_ok=True)
    return d


def load_quality(work: Path, qname: str) -> tuple[dict[str, float | None], float | None]:
    f16_file = work / "quality" / "F16.json"
    base_ppl: float | None = None
    if f16_file.exists():
        base_ppl = json.loads(f16_file.read_text(encoding="utf-8")).get("ppl")
    qfile = work / "quality" / f"{qname}.json"
    if not qfile.exists():
        return {}, base_ppl
    return json.loads(qfile.read_text(encoding="utf-8")), base_ppl


def prepare_f16(spec: ModelSpec, cache_dir: Path) -> Path:
    work = model_work_dir(cache_dir, spec)
    f16_path = work / "gguf" / f"{spec.display_name}-F16.gguf"
    if f16_path.exists() and f16_path.stat().st_size > 1024 * 1024:
        print(f"Reusing existing F16 GGUF: {f16_path}")
        return f16_path

    hf_cache = cache_dir / "hf-hub"
    hf_cache.mkdir(parents=True, exist_ok=True)
    print(f"Downloading safetensors for {spec.hf_source} into {hf_cache}...")
    snap_dir = snapshot_download(
        repo_id=spec.hf_source,
        cache_dir=str(hf_cache),
        ignore_patterns=["*.pth", "*.pt", "*.bin", "*.msgpack", "*.h5"],
    )

    convert_bin = os.environ.get("CONVERT_HF_TO_GGUF") or shutil.which("convert-hf-to-gguf")
    if not convert_bin:
        raise RuntimeError("convert-hf-to-gguf not found on PATH or CONVERT_HF_TO_GGUF")

    _run_logged([convert_bin, "--outtype", "f16", "--outfile", str(f16_path), snap_dir], idle=True)
    return f16_path


def build_imatrix(spec: ModelSpec, cache_dir: Path, f16_path: Path, threads: int = 6) -> Path:
    work = model_work_dir(cache_dir, spec)
    imatrix_path = work / "gguf" / "imatrix.gguf"
    if imatrix_path.exists() and imatrix_path.stat().st_size > 4096:
        print(f"Reusing existing imatrix: {imatrix_path}")
        return imatrix_path

    calib_path, _ = write_corpora(cache_dir / "corpora")
    _run_logged(
        [
            "llama-imatrix",
            "-m",
            str(f16_path),
            "-f",
            str(calib_path),
            "-c",
            "512",
            "--chunks",
            "12",
            "--parse-special",
            "--process-output",
            "-t",
            str(threads),
            "-o",
            str(imatrix_path),
        ],
        idle=True,
    )
    return imatrix_path


def quant_gguf_path(work: Path, spec: ModelSpec, qspec: QuantSpec) -> Path:
    return work / "gguf" / f"{spec.display_name}-{qspec.name}.gguf"


def quantize_all(
    spec: ModelSpec,
    cache_dir: Path,
    f16_path: Path,
    imatrix_path: Path,
    threads: int = 6,
) -> dict[str, Path]:
    work = model_work_dir(cache_dir, spec)
    outputs: dict[str, Path] = {}
    for qspec in QUANT_MATRIX:
        out_path = quant_gguf_path(work, spec, qspec)
        if out_path.exists() and out_path.stat().st_size > 1024 * 1024:
            print(f"Reusing {qspec.name}: {out_path}")
            outputs[qspec.name] = out_path
            continue
        cmd = ["llama-quantize"]
        if qspec.use_imatrix:
            cmd.extend(["--imatrix", str(imatrix_path)])
        cmd.extend([str(f16_path), str(out_path), qspec.gguf_type, str(threads)])
        _run_logged(cmd, idle=True)
        outputs[qspec.name] = out_path
    return outputs


