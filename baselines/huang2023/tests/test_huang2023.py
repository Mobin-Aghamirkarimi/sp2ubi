"""Unit tests for the Huang et al. (IEEE TVT 2023) baseline re-implementation.

Run with: pytest baselines/huang2023/tests/test_huang2023.py -v
"""
from dataclasses import replace
import pytest
from gmpy2 import mpz

from baselines.huang2023.params import HUANG_M5, HUANG_N34, HuangParams
from baselines.huang2023.paillier_fo import setup_system
from baselines.huang2023.range_proof import four_squares, prove_range, verify_range
from baselines.huang2023.protocol import (
    driver_report,
    insurer_evaluate,
    insurer_setup_model,
    quantize_features,
    quantize_model,
    verify_driver_report,
    verify_insurer_eval,
    verify_model_params,
)


@pytest.fixture(scope="module")
def sys_m5():
    """Shared 2048-bit keypair and m=5 encrypted model for fast unit testing."""
    HUANG_M5.validate()
    pp, sk = setup_system(zeta=HUANG_M5.zeta, tau=HUANG_M5.tau, safe_primes=False)
    w_int, eps_int = quantize_model([1.25, -0.5, 0.75, -1.1, 0.3], -0.2, HUANG_M5)
    model = insurer_setup_model(pp, w_int, eps_int, HUANG_M5)
    return pp, sk, w_int, eps_int, model


def test_params_validate():
    HUANG_M5.validate()
    HUANG_N34.validate()
    assert HUANG_M5.tau == 256
    assert HUANG_M5.zeta == 2048
    assert HUANG_M5.l_w == 17
    assert HUANG_M5.l_eps == 17
    assert HUANG_M5.l_x == 24
    assert HUANG_M5.kappa == 46


@pytest.mark.parametrize("u", [0, 1, 2, 3, 7, 15, 999983, (1 << 100) + 1234567, (1 << 600) - 99])
def test_four_squares(u):
    w1, w2, w3, w4 = four_squares(u)
    assert w1 * w1 + w2 * w2 + w3 * w3 + w4 * w4 == u


def test_paillier_and_nth_root(sys_m5):
    pp, sk, _, _, _ = sys_m5
    for val in [0, 1, 42, -123456, (1 << 200) + 7]:
        c, gamma = pp.paillier_encrypt(mpz(val))
        assert sk.decrypt_signed(pp, c) == mpz(val)
        D = (c * pp.paillier_one_plus_n_pow(-mpz(val))) % pp.N2
        assert sk.extract_nth_root(pp, D) == gamma


def test_range_proof_honest_and_tampered(sys_m5):
    pp, _, _, _, _ = sys_m5
    A, B = mpz(-(1 << 24) + 1), mpz((1 << 24) - 1)
    for x in [A, mpz(0), mpz(123456), mpz(-98765), B]:
        r = pp.fo_randomness()
        C = pp.fo_commit(x, r)
        rp = prove_range(pp, C, x, r, A, B)
        assert verify_range(pp, C, A, B, rp)
        # Tampered commitment
        assert not verify_range(pp, (C * pp.g) % pp.N, A, B, rp)
        # Tampered challenge
        assert not verify_range(pp, C, A, B, replace(rp, e=rp.e ^ 1))
        # Tampered response
        assert not verify_range(pp, C, A, B, replace(rp, z_x2=rp.z_x2 + 1))
        # Narrowed interval
        if x == B:
            assert not verify_range(pp, C, A, B - 1, rp)


def test_model_params_proof(sys_m5):
    pp, _, _, _, model = sys_m5
    assert verify_model_params(pp, model, HUANG_M5)
    # Tamper one encrypted weight
    bad_E = ( (model.E[0] * pp.paillier_one_plus_n_pow(mpz(1))) % pp.N2, *model.E[1:] )
    assert not verify_model_params(pp, replace(model, E=bad_E), HUANG_M5)


@pytest.mark.parametrize(
    "features,expected_safe",
    [
        ([2.0, 0.5, 3.0, 0.2, 1.0], 1),
        ([-2.0, 4.0, -1.5, 3.0, -2.0], 0),
        ([0.0, 0.0, 0.0, 0.0, 0.0], 0),  # intercept = -0.2 < 0
    ],
)
def test_protocol_end_to_end_honest(sys_m5, features, expected_safe):
    pp, sk, w_int, eps_int, model = sys_m5
    x_int = quantize_features(features, HUANG_M5)
    y_int = sum(wi * xi for wi, xi in zip(w_int, x_int)) + eps_int
    assert (1 if y_int >= 0 else 0) == expected_safe

    rep = driver_report(pp, model, x_int, HUANG_M5)
    assert verify_driver_report(pp, model, rep, HUANG_M5)

    ev = insurer_evaluate(pp, sk, rep.E_i_prime, HUANG_M5)
    assert verify_insurer_eval(pp, rep.E_i_prime, ev, HUANG_M5)
    assert ev.safe == expected_safe


def test_protocol_tamper_rejection(sys_m5):
    pp, sk, _, _, model = sys_m5
    x_int = quantize_features([1.0, -0.5, 2.0, 0.1, 0.4], HUANG_M5)
    rep = driver_report(pp, model, x_int, HUANG_M5)
    ev = insurer_evaluate(pp, sk, rep.E_i_prime, HUANG_M5)

    # 1. Tampered feature / ciphertext E_i or E_i_prime
    bad_E = (rep.E_i * pp.paillier_one_plus_n_pow(mpz(1))) % pp.N2
    assert not verify_driver_report(pp, model, replace(rep, E_i=bad_E), HUANG_M5)
    bad_Ep = (rep.E_i_prime * pp.paillier_one_plus_n_pow(mpz(1))) % pp.N2
    assert not verify_driver_report(pp, model, replace(rep, E_i_prime=bad_Ep), HUANG_M5)

    # 2. Tampered commitment
    bad_com = (rep.com_i * pp.g) % pp.N
    assert not verify_driver_report(pp, model, replace(rep, com_i=bad_com), HUANG_M5)

    # 3. Tampered driver proof component
    bad_pr_dd = replace(rep.proof, z_r=rep.proof.z_r + 1)
    assert not verify_driver_report(pp, model, replace(rep, proof=bad_pr_dd), HUANG_M5)

    # 4. Tampered score m_i or safe bit
    assert not verify_insurer_eval(pp, rep.E_i_prime, replace(ev, m_i=(ev.m_i + 1) % pp.N), HUANG_M5)
    assert not verify_insurer_eval(pp, rep.E_i_prime, replace(ev, safe=1 - ev.safe), HUANG_M5)

    # 5. Tampered insurer proof component
    bad_pr_ds = replace(ev.proof, z_alpha=ev.proof.z_alpha + 1)
    assert not verify_insurer_eval(pp, rep.E_i_prime, replace(ev, proof=bad_pr_ds), HUANG_M5)
