"""End-to-end local quality evaluation, CPU benchmarking, and pipeline orchestration."""

from __future__ import annotations

import json
import subprocess
import time
from dataclasses import asdict
from datetime import UTC, datetime
from pathlib import Path

from .corpus import write_corpora
from .models import MODELS, QUANT_MATRIX, ModelSpec
from .orin import (
    ORIN_NIX_EXPR,
    ORIN_RUNNER_PY,
    _ssh_cmd,
    _ssh_opts_and_env,
    bench_orin_all,
)
from .parsers import parse_llama_bench_json, parse_perplexity_output
from .quantize import (
    BenchmarkRecord,
    _idle_prefix,
    _read_mem_available_mib,
    _read_rapl_uj,
    _run_logged,
    build_imatrix,
    default_cache_dir,
    model_work_dir,
    prepare_f16,
    quant_gguf_path,
    quantize_all,
)

__all__ = [
    "ORIN_NIX_EXPR",
    "ORIN_RUNNER_PY",
    "BenchmarkRecord",
    "_load_quality",
    "_ssh_cmd",
    "_ssh_opts_and_env",
    "bench_local_all",
    "bench_orin_all",
    "build_imatrix",
    "default_cache_dir",
    "eval_quality_all",
    "model_work_dir",
    "prepare_f16",
    "quant_gguf_path",
    "quantize_all",
    "run_local_pipeline",
]


def eval_quality_all(
    spec: ModelSpec,
    cache_dir: Path,
    f16_path: Path,
    quant_paths: dict[str, Path],
    threads: int = 6,
    chunks: int = 6,
) -> None:
    work = model_work_dir(cache_dir, spec)
    _, eval_path = write_corpora(cache_dir / "corpora")
    base_logits = work / "quality" / "base-f16.logits"
    f16_json = work / "quality" / "F16.json"

    need_logits = any(not (work / "quality" / f"{qname}.json").exists() for qname in quant_paths)
    if not f16_json.exists() or (need_logits and not base_logits.exists()):
        out = _run_logged(
            [
                "llama-perplexity",
                "-m",
                str(f16_path),
                "-f",
                str(eval_path),
                "-c",
                "512",
                "--chunks",
                str(chunks),
                "-t",
                str(threads),
                "--save-all-logits",
                str(base_logits),
            ],
            idle=True,
        )
        metrics = parse_perplexity_output(out)
        f16_json.write_text(json.dumps(asdict(metrics), indent=2) + "\n", encoding="utf-8")

    for qname, qpath in quant_paths.items():
        qjson = work / "quality" / f"{qname}.json"
        if qjson.exists():
            print(f"Reusing quality metrics for {qname}")
            continue
        out = _run_logged(
            [
                "llama-perplexity",
                "-m",
                str(qpath),
                "-f",
                str(eval_path),
                "-c",
                "512",
                "--chunks",
                str(chunks),
                "-t",
                str(threads),
                "--kl-divergence-base",
                str(base_logits),
                "--kl-divergence",
            ],
            idle=True,
        )
        metrics = parse_perplexity_output(out)
        qjson.write_text(json.dumps(asdict(metrics), indent=2) + "\n", encoding="utf-8")

    # Remove multi-hundred-MiB temporary logits file once every quant is scored.
    if base_logits.exists():
        base_logits.unlink()


def _load_quality(work: Path, qname: str) -> tuple[dict[str, float | None], float | None]:
    f16_file = work / "quality" / "F16.json"
    base_ppl: float | None = None
    if f16_file.exists():
        base_ppl = json.loads(f16_file.read_text(encoding="utf-8")).get("ppl")
    qfile = work / "quality" / f"{qname}.json"
    if not qfile.exists():
        return {}, base_ppl
    return json.loads(qfile.read_text(encoding="utf-8")), base_ppl


def bench_local_all(
    spec: ModelSpec,
    cache_dir: Path,
    quant_paths: dict[str, Path],
    threads: int = 6,
) -> list[BenchmarkRecord]:
    work = model_work_dir(cache_dir, spec)
    records: list[BenchmarkRecord] = []
    qspec_by_name = {q.name: q for q in QUANT_MATRIX}

    for qname, qpath in quant_paths.items():
        out_json = work / "bench" / f"nixos-nvme-{qname}.json"
        if out_json.exists():
            print(f"Reusing local benchmark for {qname}")
            records.append(BenchmarkRecord(**json.loads(out_json.read_text(encoding="utf-8"))))
            continue

        qspec = qspec_by_name[qname]
        weight_bytes = qpath.stat().st_size
        weight_gib = round(weight_bytes / (1024.0**3), 3)
        bpw = round((weight_bytes * 8.0) / (spec.params_b * 1e9), 2)

        mem_before = _read_mem_available_mib()
        e_before = _read_rapl_uj()
        t0 = time.monotonic()
        proc = subprocess.run(
            [
                *_idle_prefix(),
                "llama-bench",
                "-m",
                str(qpath),
                "-p",
                "512",
                "-n",
                "128",
                "-r",
                "3",
                "-t",
                str(threads),
                "-o",
                "json",
            ],
            check=True,
            capture_output=True,
            text=True,
        )
        dt = max(0.001, time.monotonic() - t0)
        e_after = _read_rapl_uj()
        mem_after = _read_mem_available_mib()

        tp = parse_llama_bench_json(proc.stdout)
        avg_watts: float | None = None
        j_per_tok: float | None = None
        if e_before is not None and e_after is not None and e_after >= e_before:
            joules = (e_after - e_before) * 1e-6
            avg_watts = round(joules / dt, 2)
            if tp.tg128_tok_s > 0:
                j_per_tok = round(avg_watts / tp.tg128_tok_s, 4)

        weight_mib = weight_bytes / (1024.0 * 1024.0)
        delta_mib = (mem_before - mem_after) if (mem_before and mem_after and mem_before > mem_after) else 0.0
        peak_mem_mib = round(max(weight_mib + 180.0, delta_mib), 1)

        qual, base_ppl = _load_quality(work, qname)
        rec = BenchmarkRecord(
            record_id=f"{spec.slug}__nixos-nvme__{qname}",
            timestamp_utc=datetime.now(UTC).isoformat(),
            model_slug=spec.slug,
            model_name=spec.display_name,
            hf_source=spec.hf_source,
            hf_target_repo=spec.hf_target_repo,
            params_b=spec.params_b,
            quant=qname,
            imatrix_used=qspec.use_imatrix,
            bpw=bpw,
            weight_bytes=weight_bytes,
            weight_gib=weight_gib,
            hardware_id="nixos-nvme",
            hardware_label="Intel Core i3-1315U (Raptor Lake AVX2, 62 GiB)",
            backend="CPU (AVX2 / AlderLake ggml)",
            memory_budget_gib=62.0,
            status="ok",
            oom_reason=None,
            pp512_tok_s=round(tp.pp512_tok_s, 2),
            pp512_std=round(tp.pp512_std, 2),
            tg128_tok_s=round(tp.tg128_tok_s, 2),
            tg128_std=round(tp.tg128_std, 2),
            ppl=qual.get("ppl"),
            ppl_base_fp16=base_ppl,
            mean_kld=qual.get("mean_kld"),
            p99_kld=qual.get("p99_kld"),
            median_kld=qual.get("median_kld"),
            max_kld=qual.get("max_kld"),
            rms_delta_p_pct=qual.get("rms_delta_p_pct"),
            same_top1_pct=qual.get("same_top1_pct"),
            avg_watts=avg_watts,
            joules_per_token=j_per_tok,
            peak_mem_mib=peak_mem_mib,
        )
        out_json.write_text(json.dumps(asdict(rec), indent=2) + "\n", encoding="utf-8")
        records.append(rec)
    return records




def run_local_pipeline(model_slug: str, cache_dir: Path, threads: int = 6, drop_f16: bool = True) -> None:
    spec = MODELS[model_slug]
    f16_path = prepare_f16(spec, cache_dir)
    imatrix_path = build_imatrix(spec, cache_dir, f16_path, threads=threads)
    quant_paths = quantize_all(spec, cache_dir, f16_path, imatrix_path, threads=threads)
    eval_quality_all(spec, cache_dir, f16_path, quant_paths, threads=threads)
    bench_local_all(spec, cache_dir, quant_paths, threads=threads)
    if drop_f16 and f16_path.exists():
        print(f"Removing intermediate F16 GGUF ({f16_path}) to conserve ~/.cache space")
        f16_path.unlink()
