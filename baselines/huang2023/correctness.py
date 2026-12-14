"""Correctness & soundness verification suite for Huang et al. (IEEE TVT 2023).

Implements Section 3 of BASELINE-HUANG2023-INSTRUCTIONS.md:
  - Honest run: 10,000 random records (all honest proofs verify, decrypted score
    matches plaintext model output).
  - Soundness spot checks: >= 1,000 trials each (0 accepted) for:
      1) tampered score
      2) tampered feature
      3) tampered commitment
      4) tampered proof component
  - Writes results/correctness.json.

Usage:
  python -m baselines.huang2023.correctness [--smoke] [--honest N] [--soundness M]
                                            [--workers W] [--out PATH]
"""
import argparse
from concurrent.futures import ProcessPoolExecutor
from dataclasses import replace
from datetime import datetime, timezone
import json
import os
import secrets
import time
from typing import Dict, Tuple

from gmpy2 import mpz

from .paillier_fo import InsurerSecretKey, PublicParams, setup_system
from .params import HUANG_M5, HuangParams
from .protocol import (
    EncryptedModel,
    driver_report,
    insurer_evaluate,
    insurer_setup_model,
    verify_driver_report,
    verify_insurer_eval,
    verify_model_params,
)


def _rand_signed(bits: int) -> mpz:
    lim = (1 << bits) - 1
    return mpz(secrets.randbelow(2 * lim + 1) - lim)


# Worker globals (initialized once per process)
_G_PP: PublicParams | None = None
_G_SK: InsurerSecretKey | None = None
_G_MODEL: EncryptedModel | None = None
_G_W: Tuple[mpz, ...] = ()
_G_EPS: mpz = mpz(0)
_G_PARAMS: HuangParams = HUANG_M5


def _init_worker(pp_t, sk_t, model_t, w_t, eps_t, params):
    global _G_PP, _G_SK, _G_MODEL, _G_W, _G_EPS, _G_PARAMS
    _G_PP, _G_SK, _G_MODEL, _G_W, _G_EPS, _G_PARAMS = pp_t, sk_t, model_t, w_t, eps_t, params


def _honest_batch(count: int) -> Dict[str, int]:
    pp, sk, model, w, eps, params = _G_PP, _G_SK, _G_MODEL, _G_W, _G_EPS, _G_PARAMS
    verified_dd = 0
    verified_ds = 0
    score_match = 0
    for _ in range(count):
        x = [_rand_signed(params.l_x) for _ in range(params.n_features)]
        y_plain = sum(wi * xi for wi, xi in zip(w, x)) + eps
        expected_safe = 1 if y_plain >= 0 else 0

        rep = driver_report(pp, model, x, params)
        ok1 = verify_driver_report(pp, model, rep, params)
        if ok1:
            verified_dd += 1
        ev = insurer_evaluate(pp, sk, rep.E_i_prime, params)
        ok2 = verify_insurer_eval(pp, rep.E_i_prime, ev, params)
        if ok2:
            verified_ds += 1
        if ev.safe == expected_safe:
            score_match += 1
    return {"trials": count, "verified_dd": verified_dd, "verified_ds": verified_ds, "score_match": score_match}


def _soundness_batch(args: Tuple[int, int]) -> Dict[str, int]:
    """Run `count` soundness trials for each of the 4 tamper classes.

    Generates fresh honest records periodically (every 10 trials) and applies
    distinct random perturbations so each trial tests a distinct tampered instance.
    """
    count, refresh_every = args
    pp, sk, model, _, _, params = _G_PP, _G_SK, _G_MODEL, _G_W, _G_EPS, _G_PARAMS
    acc = {
        "tampered_score": 0,
        "tampered_feature": 0,
        "tampered_commitment": 0,
        "tampered_proof_component": 0,
    }
    rep = None
    ev = None
    for i in range(count):
        if rep is None or i % refresh_every == 0:
            x = [_rand_signed(params.l_x) for _ in range(params.n_features)]
            rep = driver_report(pp, model, x, params)
            ev = insurer_evaluate(pp, sk, rep.E_i_prime, params)

        delta = mpz(1 + secrets.randbelow(10_000))

        # 1. Tampered score (alternate between m_i, E_frak, and safe bit)
        mode = i % 3
        if mode == 0:
            bad_ev = replace(ev, m_i=(ev.m_i + delta) % pp.N)
        elif mode == 1:
            bad_ev = replace(ev, E_frak=(ev.E_frak * pp.paillier_one_plus_n_pow(delta)) % pp.N2)
        else:
            bad_ev = replace(ev, safe=1 - ev.safe)
        if verify_insurer_eval(pp, rep.E_i_prime, bad_ev, params):
            acc["tampered_score"] += 1

        # 2. Tampered feature (perturb E_i or E_i_prime)
        if i % 2 == 0:
            bad_rep = replace(rep, E_i=(rep.E_i * pp.paillier_one_plus_n_pow(delta)) % pp.N2)
        else:
            bad_rep = replace(rep, E_i_prime=(rep.E_i_prime * pp.paillier_one_plus_n_pow(delta)) % pp.N2)
        if verify_driver_report(pp, model, bad_rep, params):
            acc["tampered_feature"] += 1

        # 3. Tampered commitment (com_i, com_i_prime, C_x[j], C_a, C_b)
        cmode = i % 5
        if cmode == 0:
            bad_rep = replace(rep, com_i=(rep.com_i * pow(pp.g, int(delta % 97) + 1, pp.N)) % pp.N)
        elif cmode == 1:
            bad_rep = replace(rep, com_i_prime=(rep.com_i_prime * pow(pp.g, int(delta % 97) + 1, pp.N)) % pp.N)
        elif cmode == 2:
            j = i % params.n_features
            cx = list(rep.proof.C_x)
            cx[j] = (cx[j] * pow(pp.g, int(delta % 97) + 1, pp.N)) % pp.N
            bad_rep = replace(rep, proof=replace(rep.proof, C_x=tuple(cx)))
        elif cmode == 3:
            bad_rep = replace(rep, proof=replace(rep.proof, C_a=(rep.proof.C_a * pp.g) % pp.N))
        else:
            bad_rep = replace(rep, proof=replace(rep.proof, C_b=(rep.proof.C_b * pp.g) % pp.N))
        if verify_driver_report(pp, model, bad_rep, params):
            acc["tampered_commitment"] += 1

        # 4. Tampered proof component (Sigma response, challenge, or range proof)
        pmode = i % 4
        if pmode == 0:
            bad_rep = replace(rep, proof=replace(rep.proof, z_r=rep.proof.z_r + delta))
            accepted = verify_driver_report(pp, model, bad_rep, params)
        elif pmode == 1:
            bad_rep = replace(rep, proof=replace(rep.proof, e=rep.proof.e ^ int(delta & 0xFFFF)))
            accepted = verify_driver_report(pp, model, bad_rep, params)
        elif pmode == 2:
            bad_rp = replace(rep.proof.rp_r, z_x2=rep.proof.rp_r.z_x2 + delta)
            bad_rep = replace(rep, proof=replace(rep.proof, rp_r=bad_rp))
            accepted = verify_driver_report(pp, model, bad_rep, params)
        else:
            bad_ev = replace(ev, proof=replace(ev.proof, z_alpha=ev.proof.z_alpha + delta))
            accepted = verify_insurer_eval(pp, rep.E_i_prime, bad_ev, params)
        if accepted:
            acc["tampered_proof_component"] += 1

    return acc


def run_correctness(
    honest_trials: int,
    soundness_trials: int,
    workers: int,
    smoke: bool,
    out_path: str,
) -> Dict:
    params = HUANG_M5
    params.validate()
    t0 = time.perf_counter()

    # Safe primes for full run; fast primes for smoke check
    pp, sk = setup_system(zeta=params.zeta, tau=params.tau, safe_primes=not smoke)
    w_int = tuple(_rand_signed(params.l_w) for _ in range(params.n_features))
    eps_int = _rand_signed(params.l_eps)
    model = insurer_setup_model(pp, w_int, eps_int, params)
    model_ok = verify_model_params(pp, model, params)

    workers = max(1, min(workers, os.cpu_count() or 1))
    if workers == 1:
        _init_worker(pp, sk, model, w_int, eps_int, params)
        h_res = _honest_batch(honest_trials)
        s_res = _soundness_batch((soundness_trials, 10))
    else:
        h_chunks = [honest_trials // workers + (1 if i < honest_trials % workers else 0) for i in range(workers)]
        h_chunks = [c for c in h_chunks if c > 0]
        s_chunks = [soundness_trials // workers + (1 if i < soundness_trials % workers else 0) for i in range(workers)]
        s_chunks = [(c, 10) for c in s_chunks if c > 0]
        with ProcessPoolExecutor(
            max_workers=workers,
            initializer=_init_worker,
            initargs=(pp, sk, model, w_int, eps_int, params),
        ) as ex:
            h_parts = list(ex.map(_honest_batch, h_chunks))
            s_parts = list(ex.map(_soundness_batch, s_chunks))
        h_res = {k: sum(p[k] for p in h_parts) for k in h_parts[0]}
        s_res = {k: sum(p[k] for p in s_parts) for k in s_parts[0]}

    elapsed_s = time.perf_counter() - t0
    passed = (
        model_ok
        and h_res["verified_dd"] == honest_trials
        and h_res["verified_ds"] == honest_trials
        and h_res["score_match"] == honest_trials
        and all(v == 0 for v in s_res.values())
    )

    result = {
        "status": "smoke" if smoke else ("pass" if passed else "fail"),
        "smoke": smoke,
        "passed": passed,
        "timestamp_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "elapsed_s": round(elapsed_s, 3),
        "workers": workers,
        "params": {
            "tau": params.tau,
            "zeta": params.zeta,
            "l_w": params.l_w,
            "l_eps": params.l_eps,
            "l_x": params.l_x,
            "l_r": params.l_r,
            "l_a": params.l_a,
            "l_b": params.l_b,
            "l_alpha": params.l_alpha,
            "l_beta": params.l_beta,
            "n_features": params.n_features,
            "safe_primes": not smoke,
        },
        "model_params_proof_verified": model_ok,
        "honest": h_res,
        "soundness": {
            "trials_per_category": soundness_trials,
            "accepted": s_res,
        },
    }

    os.makedirs(os.path.dirname(os.path.abspath(out_path)), exist_ok=True)
    with open(out_path, "w") as f:
        json.dump(result, f, indent=2)
    return result


def main():
    ap = argparse.ArgumentParser(description="Huang et al. (2023) correctness and soundness suite")
    ap.add_argument("--smoke", action="store_true", help="Tiny counts for functional check")
    ap.add_argument("--honest", type=int, default=10_000, help="Number of honest records (default 10000)")
    ap.add_argument("--soundness", type=int, default=1_000, help="Soundness trials per category (default 1000)")
    ap.add_argument("--workers", type=int, default=os.cpu_count() or 1, help="Worker processes for correctness")
    ap.add_argument("--out", default="baselines/huang2023/results/correctness.json")
    args = ap.parse_args()

    honest = 20 if args.smoke else args.honest
    soundness = 10 if args.smoke else args.soundness
    res = run_correctness(honest, soundness, args.workers, args.smoke, args.out)
    print(json.dumps(res, indent=2))
    if not res["passed"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
