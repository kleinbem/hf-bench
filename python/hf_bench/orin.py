"""Remote Jetson Orin Nano (CUDA sm_87) SSH benchmarking and INA3221 power telemetry."""

from __future__ import annotations

import json
import os
import shlex
import subprocess
import sys
from dataclasses import asdict
from datetime import UTC, datetime
from pathlib import Path

from .models import QUANT_MATRIX, ModelSpec, QuantSpec
from .parsers import parse_llama_bench_json
from .quantize import BenchmarkRecord, model_work_dir, quant_gguf_path


def _load_quality_from_work(work: Path, qname: str) -> tuple[dict[str, float | None], float | None]:
    q_file = work / "quality" / f"{qname}.json"
    if not q_file.exists():
        return {}, None
    data = json.loads(q_file.read_text(encoding="utf-8"))
    return data, data.get("ppl_base_fp16")


# nixpkgs' default CUDA, which must match the Orin's JetPack driver (JetPack 7: CUDA 13).
ORIN_NIX_EXPR = """
let
  pkgs = import <nixpkgs> {
    config = {
      allowUnfree = true;
      cudaSupport = true;
      cudaCapabilities = [ "8.7" ];
    };
  };
in
pkgs.llama-cpp
""".strip()

ORIN_RUNNER_PY = """
import glob, json, os, subprocess, sys, threading, time

llama_bench = sys.argv[1]
model_path = sys.argv[2]

def read_orin_mw():
    # Tegra Orin Nano INA3221 hwmon exposes VDD_IN power or voltage*current.
    for hw in sorted(glob.glob("/sys/class/hwmon/hwmon*")):
        try:
            with open(os.path.join(hw, "name"), encoding="utf-8") as f:
                if f.read().strip() != "ina3221":
                    continue
        except OSError:
            continue
        p_path = os.path.join(hw, "power1_input")
        if os.path.exists(p_path):
            try:
                with open(p_path, encoding="utf-8") as f:
                    return float(f.read().strip()) / 1000.0
            except (OSError, ValueError):
                pass
        try:
            with open(os.path.join(hw, "in1_input"), encoding="utf-8") as fv:
                mv = float(fv.read().strip())
            with open(os.path.join(hw, "curr1_input"), encoding="utf-8") as fc:
                ma = float(fc.read().strip())
            return (mv * ma) / 1000.0
        except (OSError, ValueError):
            continue
    return None

def mem_avail_mib():
    with open("/proc/meminfo", encoding="utf-8") as f:
        for line in f:
            if line.startswith("MemAvailable:"):
                return int(line.split()[1]) / 1024.0
    return 0.0

samples = []
min_avail = mem_avail_mib()
baseline_avail = min_avail
stop = False

def sampler():
    global min_avail
    while not stop:
        mw = read_orin_mw()
        if mw is not None:
            samples.append(mw)
        ma = mem_avail_mib()
        if ma < min_avail:
            min_avail = ma
        time.sleep(0.2)

t = threading.Thread(target=sampler, daemon=True)
t.start()
proc = subprocess.run(
    [llama_bench, "-m", model_path, "-ngl", "99", "-p", "512", "-n", "128", "-r", "3", "-o", "json"],
    capture_output=True,
    text=True,
)
stop = True
t.join(timeout=1.0)

avg_w = (sum(samples) / len(samples) / 1000.0) if samples else None
used_delta_mib = max(0.0, baseline_avail - min_avail)
print("HF_BENCH_RESULT_JSON:" + json.dumps({
    "returncode": proc.returncode,
    "stdout": proc.stdout,
    "stderr": proc.stderr[-2000:],
    "avg_watts": avg_w,
    "used_delta_mib": used_delta_mib,
    "baseline_avail_mib": baseline_avail,
}))
""".strip()


def _ssh_opts_and_env() -> tuple[list[str], dict[str, str]]:
    env = {**os.environ, "SSH_ASKPASS": "/bin/false", "SSH_ASKPASS_REQUIRE": "force"}
    opts = ["-o", "BatchMode=yes"]
    notouch_key = Path.home() / ".ssh" / "id_ed25519_sk_rk_GitHubNoTouchV2"
    if notouch_key.exists():
        opts.extend(["-o", "IdentitiesOnly=yes", "-i", str(notouch_key)])
        existing = env.get("NIX_SSHOPTS", "").strip()
        key_flag = f"-o IdentitiesOnly=yes -i {shlex.quote(str(notouch_key))}"
        env["NIX_SSHOPTS"] = f"{existing} {key_flag}".strip() if existing else key_flag
    return opts, env


def _ssh_cmd(host: str, remote_args: list[str]) -> subprocess.CompletedProcess[str]:
    opts, env = _ssh_opts_and_env()
    return subprocess.run(
        ["ssh", *opts, host, *remote_args],
        env=env,
        check=False,
        capture_output=True,
        text=True,
    )


def bench_orin_all(
    spec: ModelSpec,
    cache_dir: Path,
    host: str = "orin-nano",
) -> list[BenchmarkRecord]:
    work = model_work_dir(cache_dir, spec)
    records: list[BenchmarkRecord] = []

    pending: list[tuple[QuantSpec, Path]] = []
    for qspec in QUANT_MATRIX:
        out_json = work / "bench" / f"orin-nano-{qspec.name}.json"
        qpath = quant_gguf_path(work, spec, qspec)
        if out_json.exists():
            print(f"Reusing Orin benchmark for {qspec.name}")
            records.append(BenchmarkRecord(**json.loads(out_json.read_text(encoding="utf-8"))))
        elif qpath.exists():
            pending.append((qspec, qpath))

    if not pending:
        return records

    # Open the Orin build/bench window inside try/finally so done is always touched on setup failure.
    prep_script = (
        "set -euo pipefail; "
        "touch /run/mesh-llm-build-window/start || true; "
        "for _ in $(seq 45); do systemctl is-active --quiet mesh-llm.service || break; sleep 2; done; "
        "py=$(command -v python3 || ls -1 /nix/store/*-python3-3.*/bin/python3 2>/dev/null | head -n1); "
        "if [ -z \"$py\" ]; then echo 'python3 not found on Orin' >&2; exit 1; fi; "
        "mem_total_kib=$(awk '/^MemTotal:/ {print $2}' /proc/meminfo); "
        "mem_avail_kib=$(awk '/^MemAvailable:/ {print $2}' /proc/meminfo); "
        'echo "REMOTE_INFO:$py:$mem_total_kib:$mem_avail_kib"'
    )
    try:
        prep = _ssh_cmd(host, ["bash", "-c", shlex.quote(prep_script)])
        if prep.returncode != 0:
            raise RuntimeError(f"SSH setup on {host} failed: {prep.stderr.strip()}")

        python_bin = "python3"
        mem_total_gib = 7.6
        mem_avail_gib = 6.6
        for line in prep.stdout.splitlines():
            if line.startswith("REMOTE_INFO:"):
                parts = line.split(":")
                python_bin = parts[1]
                mem_total_gib = round(int(parts[2]) / (1024.0 * 1024.0), 2)
                mem_avail_gib = round(int(parts[3]) / (1024.0 * 1024.0), 2)

        # Reuse an existing CUDA sm_87 llama-bench in /nix/store before falling back to nix-build.
        # Resolved to its store path, so a profile switch can't swap the binary after detection.
        locate_or_build = (
            "set -euo pipefail; "
            "for b in $(command -v llama-bench 2>/dev/null || true) /nix/store/*-llama-cpp-*/bin/llama-bench; do "
            '  if [ -x "$b" ] && "$b" --list-devices 2>&1 | grep -q CUDA0; then realpath "$b"; exit 0; fi; '
            "done; "
            f"out=$(systemd-run --user --wait --pipe --collect nix-build --no-out-link -E '{ORIN_NIX_EXPR}'); "
            'echo "$out/bin/llama-bench"'
        )
        build_res = _ssh_cmd(host, ["bash", "-c", shlex.quote(locate_or_build)])
        if build_res.returncode != 0:
            raise RuntimeError(f"Building/locating CUDA llama-bench on {host} failed: {build_res.stderr}")
        llama_bench_bin = build_res.stdout.strip().splitlines()[-1]
        # A reused llama-bench may predate the host's CUDA: label records with the one it links.
        cuda_res = _ssh_cmd(
            host,
            [
                "bash",
                "-c",
                shlex.quote(
                    f"nix-store -qR {shlex.quote(llama_bench_bin)} "
                    "| grep -oE 'cuda_cudart-[0-9]+[.][0-9]+' | head -n 1 | cut -d- -f2"
                ),
            ],
        )
        cuda_version = cuda_res.stdout.strip() or "unknown"
        orin_label = f"NVIDIA Jetson Orin Nano (Ampere sm_87 CUDA {cuda_version}, 8 GiB Unified)"
        orin_backend = f"CUDA {cuda_version} (Tegra sm_87)"
        print(f"Using Orin CUDA {cuda_version} llama-bench: {llama_bench_bin}")

        for qspec, qpath in pending:
            out_json = work / "bench" / f"orin-nano-{qspec.name}.json"
            weight_bytes = qpath.stat().st_size
            weight_gib = round(weight_bytes / (1024.0**3), 3)
            bpw = round((weight_bytes * 8.0) / (spec.params_b * 1e9), 2)
            qual, base_ppl = _load_quality_from_work(work, qspec.name)

            # Tegra CUDA context + KV/compute buffers require ~0.45 GiB above weight tensors.
            if weight_gib + 0.45 > mem_avail_gib:
                rec = BenchmarkRecord(
                    record_id=f"{spec.slug}__orin-nano__{qspec.name}",
                    timestamp_utc=datetime.now(UTC).isoformat(),
                    model_slug=spec.slug,
                    model_name=spec.display_name,
                    hf_source=spec.hf_source,
                    hf_target_repo=spec.hf_target_repo,
                    params_b=spec.params_b,
                    quant=qspec.name,
                    imatrix_used=qspec.use_imatrix,
                    bpw=bpw,
                    weight_bytes=weight_bytes,
                    weight_gib=weight_gib,
                    hardware_id="orin-nano",
                    hardware_label=orin_label,
                    backend=orin_backend,
                    memory_budget_gib=mem_total_gib,
                    status="oom",
                    oom_reason=(
                        f"Weights ({weight_gib:.2f} GiB) + CUDA/KV context exceed "
                        f"{mem_avail_gib:.2f} GiB available unified RAM"
                    ),
                    pp512_tok_s=None,
                    pp512_std=None,
                    tg128_tok_s=None,
                    tg128_std=None,
                    ppl=qual.get("ppl"),
                    ppl_base_fp16=base_ppl,
                    mean_kld=qual.get("mean_kld"),
                    p99_kld=qual.get("p99_kld"),
                    median_kld=qual.get("median_kld"),
                    max_kld=qual.get("max_kld"),
                    rms_delta_p_pct=qual.get("rms_delta_p_pct"),
                    same_top1_pct=qual.get("same_top1_pct"),
                    avg_watts=None,
                    joules_per_token=None,
                    peak_mem_mib=None,
                )
                out_json.write_text(json.dumps(asdict(rec), indent=2) + "\n", encoding="utf-8")
                records.append(rec)
                continue

            # Stream GGUF directly into Orin's NVMe-backed /nix/store (Orin / and /tmp are 4 GiB tmpfs).
            print(f"Staging {qpath.name} ({weight_gib} GiB) to ssh-ng://{host} /nix/store...")
            ssh_opts, ssh_env = _ssh_opts_and_env()
            add_proc = subprocess.run(
                ["nix", "--store", f"ssh-ng://{host}", "store", "add-file", str(qpath)],
                env=ssh_env,
                check=True,
                capture_output=True,
                text=True,
            )
            store_gguf = add_proc.stdout.strip()
            try:
                run_res = subprocess.run(
                    [
                        "ssh",
                        *ssh_opts,
                        host,
                        shlex.quote(python_bin),
                        "-",
                        shlex.quote(llama_bench_bin),
                        shlex.quote(store_gguf),
                    ],
                    env=ssh_env,
                    input=ORIN_RUNNER_PY,
                    check=False,
                    capture_output=True,
                    text=True,
                )
                payload = None
                for line in run_res.stdout.splitlines():
                    if line.startswith("HF_BENCH_RESULT_JSON:"):
                        payload = json.loads(line.removeprefix("HF_BENCH_RESULT_JSON:"))
                if not payload:
                    raise RuntimeError(f"Missing JSON result on Orin for {qspec.name}: {run_res.stderr}")

                if int(payload["returncode"]) != 0:
                    rec = BenchmarkRecord(
                        record_id=f"{spec.slug}__orin-nano__{qspec.name}",
                        timestamp_utc=datetime.now(UTC).isoformat(),
                        model_slug=spec.slug,
                        model_name=spec.display_name,
                        hf_source=spec.hf_source,
                        hf_target_repo=spec.hf_target_repo,
                        params_b=spec.params_b,
                        quant=qspec.name,
                        imatrix_used=qspec.use_imatrix,
                        bpw=bpw,
                        weight_bytes=weight_bytes,
                        weight_gib=weight_gib,
                        hardware_id="orin-nano",
                        hardware_label=orin_label,
                        backend=orin_backend,
                        memory_budget_gib=mem_total_gib,
                        status="oom",
                        oom_reason=f"CUDA allocation failed on 8 GiB unified RAM ({payload['stderr'][-160:].strip()})",
                        pp512_tok_s=None,
                        pp512_std=None,
                        tg128_tok_s=None,
                        tg128_std=None,
                        ppl=qual.get("ppl"),
                        ppl_base_fp16=base_ppl,
                        mean_kld=qual.get("mean_kld"),
                        p99_kld=qual.get("p99_kld"),
                        median_kld=qual.get("median_kld"),
                        max_kld=qual.get("max_kld"),
                        rms_delta_p_pct=qual.get("rms_delta_p_pct"),
                        same_top1_pct=qual.get("same_top1_pct"),
                        avg_watts=None,
                        joules_per_token=None,
                        peak_mem_mib=None,
                    )
                else:
                    tp = parse_llama_bench_json(payload["stdout"])
                    avg_w = round(float(payload["avg_watts"]), 2) if payload["avg_watts"] is not None else None
                    j_tok = round(avg_w / tp.tg128_tok_s, 4) if (avg_w and tp.tg128_tok_s > 0) else None
                    weight_mib = weight_bytes / (1024.0 * 1024.0)
                    peak_mib = round(max(weight_mib + 420.0, float(payload["used_delta_mib"])), 1)
                    rec = BenchmarkRecord(
                        record_id=f"{spec.slug}__orin-nano__{qspec.name}",
                        timestamp_utc=datetime.now(UTC).isoformat(),
                        model_slug=spec.slug,
                        model_name=spec.display_name,
                        hf_source=spec.hf_source,
                        hf_target_repo=spec.hf_target_repo,
                        params_b=spec.params_b,
                        quant=qspec.name,
                        imatrix_used=qspec.use_imatrix,
                        bpw=bpw,
                        weight_bytes=weight_bytes,
                        weight_gib=weight_gib,
                        hardware_id="orin-nano",
                        hardware_label=orin_label,
                        backend=orin_backend,
                        memory_budget_gib=mem_total_gib,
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
                        avg_watts=avg_w,
                        joules_per_token=j_tok,
                        peak_mem_mib=peak_mib,
                    )
                out_json.write_text(json.dumps(asdict(rec), indent=2) + "\n", encoding="utf-8")
                records.append(rec)
            finally:
                del_res = _ssh_cmd(host, [f"exec nix-store --delete {shlex.quote(store_gguf)}"])
                if del_res.returncode != 0:
                    err_msg = del_res.stderr.strip() or f"exit {del_res.returncode}"
                    print(
                        f"Warning: failed to delete staged GGUF {store_gguf} on {host}: {err_msg}",
                        file=sys.stderr,
                        flush=True,
                    )
    finally:
        print(f"Releasing Orin build window on {host}...")
        _ssh_cmd(host, ["bash", "-c", shlex.quote("touch /run/mesh-llm-build-window/done || true")])

    return records


