"""Single-threaded timing of the RSU's per-crossing estimation (Algorithm 3, "Measure the speed from the radio signal").

Base estimator (highway sites), as in the evaluation (speedcheck_sim/tr37885/pipeline/stage2_evaluate.py, one_stat):
  frequency of each beacon at both heads (zero-padded periodogram, fdoa_from_samples); the least-squares fit with the
  head offset over the whole pass and over the window around the midpoint (site_accuracy.statistics); and the
  least-squares free fit of the consistency test (fit_pass_free).
Urban estimator (urban sites; speedcheck_sim/fdoa/urban.py): the pulse-pair frequency of each beacon, the fit with
  speed nodes, and the statistics over the core of the site.
Synthetic crossings: K = 40, 80 and 160 beacons at 10 Hz, 128 samples per beacon and head, constant speed (base: 20,
30 and 38 m/s; urban: 10 and 15 m/s), default site geometry, Gaussian noise.

A result is final only on an idle machine (1-minute load <= --max-load) with the `performance` governor.

Usage: OMP_NUM_THREADS=1 python experiments/timings/bench_fdoa_fit.py [--smoke] [--reps 200] [--out PATH]
"""
import argparse
import glob
import json
import os
import platform
import statistics
import sys
import time
from datetime import datetime, timezone

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, "..", ".."))
sys.path[:0] = [os.path.join(ROOT, "speedcheck_sim"), os.path.join(ROOT, "speedcheck_sim", "inhouse")]
from fdoa import urban as U  # noqa: E402
from fdoa.estimator import fdoa_from_samples, fit_pass_free, model  # noqa: E402
from fdoa.geometry import LAMBDA, Site  # noqa: E402
import site_accuracy as E1  # noqa: E402

E1.OFFSET_FIT = True               # offset fit, as in the evaluation
RATE_HZ, PACKET_S, M = 10.0, 1e-3, 128
SIGMA_FDOA_HZ = 1.0
BASE = {"K": (40, 80, 160), "v": (20.0, 30.0, 38.0)}
URBAN = {"K": (80, 160), "v": (10.0, 15.0)}


def governors():
    out = set()
    for f in glob.glob("/sys/devices/system/cpu/cpu[0-9]*/cpufreq/scaling_governor"):
        try:
            out.add(open(f).read().strip())
        except OSError:
            pass
    return sorted(out) or ["unknown"]


def cpu_model():
    try:
        for line in open("/proc/cpuinfo"):
            if line.startswith("model name"):
                return line.split(":", 1)[1].strip()
    except OSError:
        pass
    return platform.processor() or platform.machine()


def crossing(rng, site, v, K):
    """Beacon times, FDOA and the baseband samples of both heads of one constant-speed crossing."""
    t = np.arange(K) / RATE_HZ
    tau = t - 0.5 * (t[0] + t[-1])
    rho = float(np.hypot(site.pole_offset, site.dh))
    fd = model([site.D / 2, v, 0.0, rho], tau, site.D, False) + rng.normal(0.0, SIGMA_FDOA_HZ, K)
    ts = (np.arange(M) - M / 2) * PACKET_S / M
    f_a = 0.5 * fd
    y = np.stack([np.exp(2j * np.pi * f_a[:, None] * ts), np.exp(-2j * np.pi * f_a[:, None] * ts)])
    y = y + 0.1 * (rng.standard_normal(y.shape) + 1j * rng.standard_normal(y.shape))
    return t, fd, y, rho


def base_crossing(t, fd, y, v, site, rho):
    fdoa_from_samples(y, PACKET_S)
    vx, rd = np.full(t.size, v), np.full(t.size, rho)
    xd = site.D / 2 + v * (t - 0.5 * (t[0] + t[-1]))           # true positions, used only by the simulation output
    full = E1.statistics(t, fd, vx, xd, rd, site)
    p, tm = full[7], full[8]
    tc = tm + (site.D / 2 - p[0]) / max(p[1], 0.5)
    m = np.abs(t - tc) <= E1.HALF_WINDOW_S
    if m.sum() >= 12:
        E1.statistics(t[m], fd[m], vx[m], xd[m], rd[m], site)
    pf, _, _, okf = fit_pass_free(t, fd, site)
    return bool(full[6] and okf)


def urban_crossing(t, fd, y, v, site, rho):
    U.pulse_pair(y[0] * np.conj(y[1]), 1, PACKET_S)
    F = U.fit(t, fd, site, fo=0.0, rho=rho, node_s=U.NODE_S)
    U.statistics(F, fd, np.full(t.size, v), core=U.CORE, D=site.D)
    return bool(F["ok"])


def run(rng, site, kind, grid, reps, warmup):
    out = {}
    for K in grid["K"]:
        for v in grid["v"]:
            samples = []
            for i in range(warmup + reps):
                t, fd, y, rho = crossing(rng, site, v, K)
                t0 = time.perf_counter()
                ok = base_crossing(t, fd, y, v, site, rho) if kind == "base" else urban_crossing(t, fd, y, v, site, rho)
                dt = (time.perf_counter() - t0) * 1e3
                if not ok:
                    raise RuntimeError(f"{kind} fit failed at K={K}, v={v}")
                if i >= warmup:
                    samples.append(dt)
            s = sorted(samples)
            q = statistics.quantiles(s, n=4) if len(s) >= 4 else [s[0], statistics.median(s), s[-1]]
            out[f"K{K}_v{int(v)}"] = {"n": len(s), "median_ms": statistics.median(s), "q1_ms": q[0],
                                      "q3_ms": q[-1], "max_ms": s[-1]}
            print(f"{kind:5s} K={K:3d} v={v:4.1f} m/s: median {statistics.median(s):.2f} ms", flush=True)
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--reps", type=int, default=200)
    ap.add_argument("--warmup", type=int, default=5)
    ap.add_argument("--max-load", type=float, default=0.5)
    ap.add_argument("--out", default=os.path.join(HERE, "results", "fdoa_fit.json"))
    a = ap.parse_args()
    reps, warmup = (5, 1) if a.smoke else (a.reps, a.warmup)
    load0 = os.getloadavg()[0]
    env = {"cpu": cpu_model(), "governors": governors(), "load_1min": load0, "python": platform.python_version(),
           "numpy": np.__version__, "OMP_NUM_THREADS": os.environ.get("OMP_NUM_THREADS", "default")}
    req = os.environ.get("TIMING_REQUIRED_CPU", "")
    final = (not a.smoke and env["governors"] == ["performance"] and load0 <= a.max_load
             and (not req or req in env["cpu"]))
    site = Site()
    rng = np.random.default_rng(1)
    timings = {"base": run(rng, site, "base", BASE, reps, warmup), "urban": run(rng, site, "urban", URBAN, reps, warmup)}
    status = "smoke" if a.smoke else ("final" if final else "provisional")
    out = {"benchmark": "rsu_fdoa_estimation_per_crossing", "status": status, "final": final, "smoke": a.smoke,
           "start_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"), "environment": env,
           "params": {"rate_hz": RATE_HZ, "samples_per_beacon": M, "sigma_fdoa_hz": SIGMA_FDOA_HZ,
                      "site_D_m": site.D, "reps": reps, "warmup": warmup}, "timings_ms": timings}
    os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
    with open(a.out, "w") as f:
        json.dump(out, f, indent=2)
    print(f"wrote {a.out} (status={status})", flush=True)


if __name__ == "__main__":
    main()
