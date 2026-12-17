"""Single-threaded wall-clock benchmark for Huang et al. (IEEE TVT 2023).

Follows the exact measurement protocol of experiments/timings/timing_common.py:
  - OMP_NUM_THREADS=1, single thread
  - Warm-up runs discarded, then >= 1000 timed repetitions (tiny counts in --smoke)
  - Wall-clock timing with time.perf_counter_ns
  - Reports median, IQR (q3 - q1), q1, q3, mean, std, min, max, p5, p95, and raw samples.
  - A result is final only on an idle machine (1-minute load <= --max-load) with the `performance` governor.

Workloads (metrics M1 to M10 of results/comparison_summary.json):
  - Main comparison at m = 5 (SP2UBI workload)
  - Feature scaling at m in {5, 10, 20, 40} (M9)
  - Exact paper workload at n = 34 + single range proof at l_x = 24 (M10)

Usage:
  OMP_NUM_THREADS=1 python -m baselines.huang2023.bench_huang2023 [--smoke] [--reps 1000]
                                                                 [--warmup 10] [--max-load 0.5] [--out PATH]
"""
import argparse
from dataclasses import replace
from datetime import datetime, timezone
import glob
import json
import os
import platform
import secrets
import statistics
import time
from typing import Dict, List

import gmpy2
from gmpy2 import mpz

from .paillier_fo import setup_system
from .params import HUANG_M5, PUBLISHED_HUANG_2023, HuangParams
from .protocol import (
    driver_report,
    insurer_evaluate,
    insurer_setup_model,
    verify_driver_report,
    verify_insurer_eval,
    verify_model_params,
)
from .range_proof import prove_range, verify_range


def _rand_signed(bits: int) -> mpz:
    lim = (1 << bits) - 1
    return mpz(secrets.randbelow(2 * lim + 1) - lim)


def _cpu_model() -> str:
    try:
        for line in open("/proc/cpuinfo"):
            if line.startswith("model name"):
                return line.split(":", 1)[1].strip()
    except OSError:
        pass
    return platform.processor() or platform.machine()


def _governors() -> List[str]:
    out = set()
    for f in glob.glob("/sys/devices/system/cpu/cpu[0-9]*/cpufreq/scaling_governor"):
        try:
            out.add(open(f).read().strip())
        except OSError:
            pass
    return sorted(out) or ["unknown"]


def _load1():
    try:
        return os.getloadavg()[0]
    except (AttributeError, OSError):
        return None


def final_rule(env: Dict, workload_loads: Dict, max_load: float) -> Dict:
    """Idle machine and `performance` governor at the start, and no other load before each workload
    (the benchmark itself adds about 1 to the 1-minute load, hence max_load + 1 there)."""
    reasons = []
    req = os.environ.get("TIMING_REQUIRED_CPU", "")
    if req and req not in str(env.get("cpu", "")):
        reasons.append(f"CPU is not the {req}")
    if env.get("governors") != ["performance"]:
        reasons.append("governor not 'performance' on every core: " + ",".join(map(str, env.get("governors") or [])))
    load = env.get("load_1min")
    if not isinstance(load, (int, float)) or load > max_load:
        reasons.append(f"1-min load {load} > {max_load} at the start")
    for m, wl in workload_loads.items():
        if not isinstance(wl, (int, float)) or wl > max_load + 1.0:
            reasons.append(f"1-min load {wl} > {max_load + 1.0} before workload m={m}")
    return {"ok": not reasons, "reasons": reasons, "max_load": max_load}


def _env_info() -> Dict:
    return {
        "cpu": _cpu_model(),
        "os": f"{platform.system()} {platform.release()}",
        "governors": _governors(),
        "load_1min": _load1(),
        "nproc": os.cpu_count(),
        "python": platform.python_version(),
        "gmpy2": gmpy2.version(),
        "OMP_NUM_THREADS": os.environ.get("OMP_NUM_THREADS", "default"),
    }


def _percentile(sorted_s: List[float], p: float) -> float:
    n = len(sorted_s)
    if n == 1:
        return sorted_s[0]
    idx = min(n - 1, max(0, int(round(p * (n - 1)))))
    return sorted_s[idx]


def summarize_ns(samples_ns: List[int], keep_raw: bool = True) -> Dict:
    ms = [x / 1e6 for x in samples_ns]
    s = sorted(ms)
    n = len(s)
    if n >= 4:
        q = statistics.quantiles(s, n=4)
        q1, q3 = q[0], q[-1]
    else:
        q1, q3 = s[0], s[-1]
    med = statistics.median(s)
    out = {
        "n": n,
        "median_ms": med,
        "iqr_ms": q3 - q1,
        "q1_ms": q1,
        "q3_ms": q3,
        "mean_ms": statistics.fmean(s),
        "std_ms": statistics.stdev(s) if n > 1 else 0.0,
        "min_ms": s[0],
        "max_ms": s[-1],
        "p5_ms": _percentile(s, 0.05),
        "p95_ms": _percentile(s, 0.95),
    }
    if keep_raw:
        out["raw_ms"] = [round(x, 4) for x in ms]
    return out


def bench_workload(pp, sk, n_features: int, reps: int, warmup: int, keep_raw: bool = True) -> Dict:
    """Benchmark one feature dimension n_features with warm-up + reps timed iterations."""
    params = replace(HUANG_M5, n_features=n_features)
    params.validate()

    w_int = [_rand_signed(params.l_w) for _ in range(n_features)]
    eps_int = _rand_signed(params.l_eps)

    t0 = time.perf_counter_ns()
    model = insurer_setup_model(pp, w_int, eps_int, params)
    t1 = time.perf_counter_ns()
    assert verify_model_params(pp, model, params)
    t2 = time.perf_counter_ns()

    s_rep: List[int] = []
    s_v1: List[int] = []
    s_eval: List[int] = []
    s_v2: List[int] = []
    s_v_all: List[int] = []
    s_ins_total: List[int] = []
    s_e2e: List[int] = []

    dd_sizes: List[int] = []
    proof_dd_sizes: List[int] = []
    upload_sizes: List[int] = []
    eval_sizes: List[int] = []

    for i in range(warmup + reps):
        rec = i >= warmup
        x_int = [_rand_signed(params.l_x) for _ in range(n_features)]
        y_plain = sum(wi * xi for wi, xi in zip(w_int, x_int)) + eps_int
        expected_safe = 1 if y_plain >= 0 else 0

        ta = time.perf_counter_ns()
        rep = driver_report(pp, model, x_int, params)
        tb = time.perf_counter_ns()
        ok1 = verify_driver_report(pp, model, rep, params)
        tc = time.perf_counter_ns()
        ev = insurer_evaluate(pp, sk, rep.E_i_prime, params)
        td = time.perf_counter_ns()
        ok2 = verify_insurer_eval(pp, rep.E_i_prime, ev, params)
        te = time.perf_counter_ns()

        if not (ok1 and ok2 and ev.safe == expected_safe):
            raise RuntimeError(f"Protocol check failed at n={n_features}, iter={i}")

        if rec:
            d_rep = tb - ta
            d_v1 = tc - tb
            d_eval = td - tc
            d_v2 = te - td
            s_rep.append(d_rep)
            s_v1.append(d_v1)
            s_eval.append(d_eval)
            s_v2.append(d_v2)
            s_v_all.append(d_v1 + d_v2)
            s_ins_total.append(d_v1 + d_eval + d_v2)
            s_e2e.append(te - ta)

            if i == warmup or len(upload_sizes) < 20:
                dd_b = len(rep.dd_bytes())
                up_b = len(rep.to_bytes())
                ev_b = len(ev.to_bytes())
                dd_sizes.append(dd_b)
                proof_dd_sizes.append(up_b - dd_b)
                upload_sizes.append(up_b)
                eval_sizes.append(ev_b)

    upload_med = int(round(statistics.median(upload_sizes)))
    dd_med = int(round(statistics.median(dd_sizes)))
    proof_dd_med = int(round(statistics.median(proof_dd_sizes)))
    eval_med = int(round(statistics.median(eval_sizes)))

    return {
        "n_features": n_features,
        "reps": reps,
        "warmup": warmup,
        "setup_once_ms": {
            "model_commit_encrypt_prove_ms": (t1 - t0) / 1e6,
            "model_verify_ms": (t2 - t1) / 1e6,
            "model_serialized_B": len(model.to_bytes()),
        },
        "timings_ms": {
            "driver_time_rep": summarize_ns(s_rep, keep_raw),
            "verify1_pi_dd": summarize_ns(s_v1, keep_raw),
            "insurer_time_eval": summarize_ns(s_eval, keep_raw),
            "verify2_pi_ds": summarize_ns(s_v2, keep_raw),
            "verify_all_zk": summarize_ns(s_v_all, keep_raw),
            "insurer_total_no_blockchain": summarize_ns(s_ins_total, keep_raw),
            "end_to_end_record": summarize_ns(s_e2e, keep_raw),
        },
        "sizes_B": {
            "dd_ciphertexts_commitments_B": dd_med,
            "pi_dd_proof_B": proof_dd_med,
            "upload_per_record_B": upload_med,
            "upload_per_month_31_MB": round(upload_med * 31 / 1e6, 4),
            "upload_per_month_31_MiB": round(upload_med * 31 / (1024 * 1024), 4),
            "insurer_eval_record_B": eval_med,
            "server_storage_per_record_B": upload_med + eval_med,
            "vehicle_storage_per_record_B": dd_med + 16,  # DD_i + 128-bit AES key k_i (excluding raw trip info_i)
        },
    }


def bench_single_range_proof(pp, l_x: int, reps: int, warmup: int) -> Dict:
    """Benchmark one range proof at bit length l_x (for M10 comparison with Huang Fig. 12b)."""
    lim = mpz((1 << l_x) - 1)
    s_prove: List[int] = []
    s_verify: List[int] = []
    sizes: List[int] = []
    for i in range(warmup + reps):
        rec = i >= warmup
        x = _rand_signed(l_x)
        r = pp.fo_randomness()
        C = pp.fo_commit(x, r)
        t0 = time.perf_counter_ns()
        rp = prove_range(pp, C, x, r, -lim, lim, HUANG_M5.challenge_bits, HUANG_M5.zk_stat_bits)
        t1 = time.perf_counter_ns()
        ok = verify_range(pp, C, -lim, lim, rp, HUANG_M5.challenge_bits)
        t2 = time.perf_counter_ns()
        if not ok:
            raise RuntimeError("Range proof verification failed")
        if rec:
            s_prove.append(t1 - t0)
            s_verify.append(t2 - t1)
            if len(sizes) < 20:
                sizes.append(len(rp.to_bytes()))
    return {
        "l_x": l_x,
        "reps": reps,
        "prove": summarize_ns(s_prove, keep_raw=False),
        "verify": summarize_ns(s_verify, keep_raw=False),
        "proof_B": int(round(statistics.median(sizes))),
    }


def main():
    ap = argparse.ArgumentParser(description="Benchmark Huang et al. (IEEE TVT 2023)")
    ap.add_argument("--smoke", action="store_true", help="Tiny repetition counts for functional check")
    ap.add_argument("--reps", type=int, default=1000, help="Timed repetitions per workload (default 1000)")
    ap.add_argument("--warmup", type=int, default=10, help="Warm-up repetitions (default 10)")
    ap.add_argument("--dims", type=int, nargs="+", default=[5, 10, 20, 34, 40], help="Feature dimensions to benchmark")
    ap.add_argument("--max-load", type=float, default=0.5,
                    help="Largest 1-minute load at the start for a final result (default 0.5)")
    ap.add_argument("--out", default="baselines/huang2023/results/huang2023_bench.json")
    args = ap.parse_args()

    reps = 5 if args.smoke else args.reps
    warmup = 1 if args.smoke else args.warmup
    env_before = _env_info()
    start_utc = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")

    t_setup0 = time.perf_counter_ns()
    pp, sk = setup_system(zeta=HUANG_M5.zeta, tau=HUANG_M5.tau, safe_primes=not args.smoke)
    t_setup1 = time.perf_counter_ns()

    workloads = {}
    workload_loads = {}
    for m in args.dims:
        workload_loads[str(m)] = _load1()
        print(f"[huang2023] benchmarking m={m} (warmup={warmup}, reps={reps}, 1-min load {workload_loads[str(m)]}) ...",
              flush=True)
        workloads[str(m)] = bench_workload(pp, sk, m, reps=reps, warmup=warmup, keep_raw=(m == 5))
        workloads[str(m)]["load_1min_at_start"] = workload_loads[str(m)]

    rp_reps = 5 if args.smoke else min(reps, 1000)
    print(f"[huang2023] benchmarking single range proof l_x=24 (reps={rp_reps}) ...", flush=True)
    rp_lx24 = bench_single_range_proof(pp, HUANG_M5.l_x, reps=rp_reps, warmup=warmup)

    env_after = _env_info()
    rule = final_rule(env_before, workload_loads, args.max_load)
    final = rule["ok"] and not args.smoke
    status = "smoke" if args.smoke else ("final" if final else "provisional")

    out_obj = {
        "benchmark": "huang2023_per_record",
        "status": status,
        "final": final,
        "smoke": args.smoke,
        "start_utc": start_utc,
        "end_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "environment_before": env_before,
        "environment_after": env_after,
        "params": {
            "tau": HUANG_M5.tau,
            "zeta": HUANG_M5.zeta,
            "l_w": HUANG_M5.l_w,
            "l_eps": HUANG_M5.l_eps,
            "l_x": HUANG_M5.l_x,
            "l_r": HUANG_M5.l_r,
            "l_a": HUANG_M5.l_a,
            "l_b": HUANG_M5.l_b,
            "l_alpha": HUANG_M5.l_alpha,
            "l_beta": HUANG_M5.l_beta,
            "kappa": HUANG_M5.kappa,
            "challenge_bits": HUANG_M5.challenge_bits,
            "zk_stat_bits": HUANG_M5.zk_stat_bits,
            "safe_primes": not args.smoke,
        },
        "keygen_once_ms": (t_setup1 - t_setup0) / 1e6,
        "workloads": workloads,
        "single_range_proof_lx24": rp_lx24,
        "published_huang2023": PUBLISHED_HUANG_2023,
    }

    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    with open(args.out, "w") as f:
        json.dump(out_obj, f, indent=2)
    print(f"[huang2023] wrote {args.out} (status={status})"
          + ("" if final or args.smoke else " | " + "; ".join(rule["reasons"])), flush=True)


if __name__ == "__main__":
    main()
