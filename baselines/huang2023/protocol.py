"""Faithful re-implementation of Huang et al. (IEEE TVT 2023), Protocol 1 and
zero-knowledge proofs pi_Params (Fig. 5), pi_DD_i (Fig. 6), and pi_DS_i (Fig. 7).

Scope: per-record (per-trip) cryptography without the consortium blockchain
(omitting Hyperledger Fabric v2.1 strictly favours Huang et al.).
"""
from dataclasses import dataclass
from typing import List, Sequence, Tuple

from gmpy2 import mpz, powmod, invert, gcd

from .paillier_fo import (
    InsurerSecretKey,
    PublicParams,
    fiat_shamir_challenge,
    modexp,
    rand_bits,
    rand_coprime,
    rand_exact_bits,
    serialize_ints,
)
from .params import HuangParams
from .range_proof import RangeProof, prove_range, verify_range

DOMAIN_PARAMS = b"HUANG2023-PI-PARAMS-V1"
DOMAIN_DD = b"HUANG2023-PI-DD-V1"
DOMAIN_DS = b"HUANG2023-PI-DS-V1"


def quantize_model(weights: Sequence[float], intercept: float, params: HuangParams) -> Tuple[List[mpz], mpz]:
    """Fixed-point quantization (Section VI-B, p. 3789): multiply by scale=10^4 and round."""
    s = params.scale
    w_int = [mpz(round(float(w) * s)) for w in weights]
    eps_int = mpz(round(float(intercept) * s))
    w_lim = (1 << params.l_w) - 1
    e_lim = (1 << params.l_eps) - 1
    for w in w_int:
        if abs(w) > w_lim:
            raise ValueError(f"Quantized weight {w} exceeds [-{w_lim}, {w_lim}]")
    if abs(eps_int) > e_lim:
        raise ValueError(f"Quantized intercept {eps_int} exceeds [-{e_lim}, {e_lim}]")
    return w_int, eps_int


def quantize_features(features: Sequence[float], params: HuangParams) -> List[mpz]:
    """Fixed-point quantization of driving features (Section VI-B, p. 3789)."""
    s = params.scale
    x_int = [mpz(round(float(x) * s)) for x in features]
    x_lim = (1 << params.l_x) - 1
    for x in x_int:
        if abs(x) > x_lim:
            raise ValueError(f"Quantized feature {x} exceeds [-{x_lim}, {x_lim}]")
    return x_int


# ---------------------------------------------------------------------------
# Phase 1: Insurer committed & encrypted model parameters + pi_Params (Fig. 5)
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class ModelParamsProof:
    e: mpz
    z_w: Tuple[mpz, ...]
    z_r: Tuple[mpz, ...]
    z_gamma: Tuple[mpz, ...]
    range_proofs: Tuple[RangeProof, ...]

    def to_bytes(self) -> bytes:
        base = serialize_ints([self.e, *self.z_w, *self.z_r, *self.z_gamma])
        rp_bytes = b"".join(rp.to_bytes() for rp in self.range_proofs)
        return base + len(self.range_proofs).to_bytes(4, "big") + rp_bytes


@dataclass(frozen=True)
class EncryptedModel:
    C: Tuple[mpz, ...]          # (C_1, ..., C_n, C_{n+1}) FO commitments
    E: Tuple[mpz, ...]          # (E_1, ..., E_n, E_{n+1}) Paillier ciphertexts
    proof: ModelParamsProof     # pi_Params (Fig. 5)

    def to_bytes(self) -> bytes:
        return serialize_ints([*self.C, *self.E]) + self.proof.to_bytes()


def insurer_setup_model(
    pp: PublicParams,
    w_int: Sequence[mpz],
    eps_int: mpz,
    params: HuangParams,
) -> EncryptedModel:
    """Section IV-A (p. 3782) & Fig. 5 (p. 3783): commit and encrypt model (w, eps) + pi_Params."""
    vals = [mpz(v) for v in w_int] + [mpz(eps_int)]
    m_total = len(vals)
    rs = [pp.fo_randomness() for _ in range(m_total)]
    C = tuple(pp.fo_commit(vals[j], rs[j]) for j in range(m_total))
    enc_pairs = [pp.paillier_encrypt(vals[j]) for j in range(m_total)]
    E = tuple(p[0] for p in enc_pairs)
    gammas = [p[1] for p in enc_pairs]

    cb = params.challenge_bits
    sb = params.zk_stat_bits
    r_bits = pp.zeta + pp.tau + 1
    w_bits = max(params.l_w, params.l_eps) + 1

    t_w = [rand_bits(w_bits + cb + sb) for _ in range(m_total)]
    t_r = [rand_bits(r_bits + cb + sb) for _ in range(m_total)]
    t_g = [rand_coprime(pp.N) for _ in range(m_total)]

    T_C = [pp.fo_commit(t_w[j], t_r[j]) for j in range(m_total)]
    T_E = [(pp.paillier_one_plus_n_pow(t_w[j]) * powmod(t_g[j], pp.N, pp.N2)) % pp.N2 for j in range(m_total)]

    e = fiat_shamir_challenge(DOMAIN_PARAMS, [pp.N, pp.g, pp.h, *C, *E, *T_C, *T_E], bits=cb)
    z_w = tuple(t_w[j] + e * vals[j] for j in range(m_total))
    z_r = tuple(t_r[j] + e * rs[j] for j in range(m_total))
    z_gamma = tuple((t_g[j] * powmod(gammas[j], e, pp.N)) % pp.N for j in range(m_total))

    w_lim = mpz((1 << params.l_w) - 1)
    e_lim = mpz((1 << params.l_eps) - 1)
    rps = []
    for j in range(m_total):
        lim = w_lim if j < m_total - 1 else e_lim
        rps.append(prove_range(pp, C[j], vals[j], rs[j], -lim, lim, cb, sb))

    proof = ModelParamsProof(e=e, z_w=z_w, z_r=z_r, z_gamma=z_gamma, range_proofs=tuple(rps))
    return EncryptedModel(C=C, E=E, proof=proof)


def verify_model_params(pp: PublicParams, model: EncryptedModel, params: HuangParams) -> bool:
    """Verify pi_Params (Fig. 5)."""
    m_total = len(model.C)
    if len(model.E) != m_total or len(model.proof.range_proofs) != m_total:
        return False
    pr = model.proof
    cb = params.challenge_bits
    if pr.e < 0 or pr.e.bit_length() > cb:
        return False
    for c in model.C:
        if c <= 0 or c >= pp.N or gcd(c, pp.N) != 1:
            return False
    for e_ct in model.E:
        if e_ct <= 0 or e_ct >= pp.N2 or gcd(e_ct, pp.N) != 1:
            return False
    for zg in pr.z_gamma:
        if zg <= 0 or zg >= pp.N or gcd(zg, pp.N) != 1:
            return False

    T_C = []
    T_E = []
    try:
        for j in range(m_total):
            tc = (pp.fo_commit(pr.z_w[j], pr.z_r[j]) * powmod(invert(model.C[j], pp.N), pr.e, pp.N)) % pp.N
            te = (
                pp.paillier_one_plus_n_pow(pr.z_w[j])
                * powmod(pr.z_gamma[j], pp.N, pp.N2)
                * powmod(invert(model.E[j], pp.N2), pr.e, pp.N2)
            ) % pp.N2
            T_C.append(tc)
            T_E.append(te)
    except ZeroDivisionError:
        return False

    e_check = fiat_shamir_challenge(DOMAIN_PARAMS, [pp.N, pp.g, pp.h, *model.C, *model.E, *T_C, *T_E], bits=cb)
    if e_check != pr.e:
        return False

    w_lim = mpz((1 << params.l_w) - 1)
    e_lim = mpz((1 << params.l_eps) - 1)
    for j in range(m_total):
        lim = w_lim if j < m_total - 1 else e_lim
        if not verify_range(pp, model.C[j], -lim, lim, pr.range_proofs[j], cb):
            return False
    return True


# ---------------------------------------------------------------------------
# Phase 2: Driver Reporting Driving Data (Protocol 1 Step 1 + pi_DD_i, Fig. 6)
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class DriverProofDD:
    C_x: Tuple[mpz, ...]           # Auxiliary FO commitments for x_{i,1..n}
    C_a: mpz                       # Auxiliary FO commitment for a_i
    C_b: mpz                       # Auxiliary FO commitment for b_i
    e: mpz                         # Fiat-Shamir challenge
    z_x: Tuple[mpz, ...]           # Responses for x_{i,1..n}
    z_rho_x: Tuple[mpz, ...]       # Responses for rho_{x,1..n}
    z_r: mpz                       # Response for r_i
    z_v: mpz                       # Response for v_i
    z_a: mpz                       # Response for a_i
    z_rho_a: mpz                   # Response for rho_a
    z_r_prime: mpz                 # Response for r'_i = a_i * r_i
    z_v_prime: mpz                 # Response for v'_i = a_i * v_i
    z_b: mpz                       # Response for b_i
    z_rho_b: mpz                   # Response for rho_b
    rp_x: Tuple[RangeProof, ...]   # n range proofs for x_{i,j}
    rp_r: RangeProof               # Range proof for r_i
    rp_a: RangeProof               # Range proof for a_i
    rp_b: RangeProof               # Range proof for b_i

    def to_bytes(self) -> bytes:
        base = serialize_ints([
            *self.C_x, self.C_a, self.C_b, self.e,
            *self.z_x, *self.z_rho_x,
            self.z_r, self.z_v, self.z_a, self.z_rho_a,
            self.z_r_prime, self.z_v_prime, self.z_b, self.z_rho_b,
        ])
        rps = [*self.rp_x, self.rp_r, self.rp_a, self.rp_b]
        return base + len(rps).to_bytes(4, "big") + b"".join(rp.to_bytes() for rp in rps)


@dataclass(frozen=True)
class DriverReport:
    E_i: mpz                       # Enc(w . x_i + eps + r_i)
    E_i_prime: mpz                 # Enc(a_i * y_i + b_i)
    com_i: mpz                     # g^{r_i} * h^{v_i} mod N
    com_i_prime: mpz               # com_i^{a_i} = g^{r'_i} * h^{v'_i} mod N
    proof: DriverProofDD           # pi_DD_i (Fig. 6)

    def dd_bytes(self) -> bytes:
        return serialize_ints([self.E_i, self.E_i_prime, self.com_i, self.com_i_prime])

    def to_bytes(self) -> bytes:
        return self.dd_bytes() + self.proof.to_bytes()


def driver_report(
    pp: PublicParams,
    model: EncryptedModel,
    x_int: Sequence[mpz],
    params: HuangParams,
) -> DriverReport:
    """Protocol 1 Step 1 (p. 3783) + pi_DD_i (Fig. 6): Time-Rep."""
    n = len(x_int)
    assert len(model.E) == n + 1, f"Expected {n + 1} encrypted model params, got {len(model.E)}"
    xs = [mpz(v) for v in x_int]

    # Step 1.1: r_i in [2^(l_r-1), 2^l_r - 1]
    r_i = rand_exact_bits(params.l_r, strict_lower=False)

    # Step 1.2: E_i = prod_{j=1}^n E_j^{x_{i,j}} * E_{n+1} * (1+N)^{r_i} mod N^2
    E_i = (model.E[n] * pp.paillier_one_plus_n_pow(r_i)) % pp.N2
    for j in range(n):
        E_i = (E_i * modexp(model.E[j], xs[j], pp.N2)) % pp.N2

    # Step 1.3: a_i in (2^(l_a-1), 2^l_a - 1], b_i in (2^(l_b-1), 2^l_b - 1]
    a_i = rand_exact_bits(params.l_a, strict_lower=True)
    b_i = rand_exact_bits(params.l_b, strict_lower=True)

    # Step 1.4: r'_i = a_i * r_i, E'_i = E_i^{a_i} * (1+N)^{-r'_i} * (1+N)^{b_i} mod N^2
    r_prime = a_i * r_i
    E_i_prime = (powmod(E_i, a_i, pp.N2) * pp.paillier_one_plus_n_pow(b_i - r_prime)) % pp.N2

    # Step 1.5: v_i in [0, 2^tau * N), v'_i = a_i * v_i, com_i = g^{r_i} h^{v_i}, com'_i = com_i^{a_i}
    v_i = pp.fo_randomness()
    v_prime = a_i * v_i
    com_i = pp.fo_commit(r_i, v_i)
    com_i_prime = powmod(com_i, a_i, pp.N)

    # Step 1.6: pi_DD_i (Fig. 6) — auxiliary FO commitments for range-proofed witnesses
    rho_x = [pp.fo_randomness() for _ in range(n)]
    C_x = tuple(pp.fo_commit(xs[j], rho_x[j]) for j in range(n))
    rho_a = pp.fo_randomness()
    C_a = pp.fo_commit(a_i, rho_a)
    rho_b = pp.fo_randomness()
    C_b = pp.fo_commit(b_i, rho_b)

    cb = params.challenge_bits
    sb = params.zk_stat_bits
    fo_r_bits = pp.zeta + pp.tau + 1

    # Statistical-ZK masks
    t_x = [rand_bits(params.l_x + 1 + cb + sb) for _ in range(n)]
    t_rho_x = [rand_bits(fo_r_bits + cb + sb) for _ in range(n)]
    t_r = rand_bits(params.l_r + 1 + cb + sb)
    t_v = rand_bits(fo_r_bits + cb + sb)
    t_a = rand_bits(params.l_a + 1 + cb + sb)
    t_rho_a = rand_bits(fo_r_bits + cb + sb)
    t_rp = rand_bits(params.l_a + params.l_r + 1 + cb + sb)
    t_vp = rand_bits(params.l_a + fo_r_bits + 1 + cb + sb)
    t_b = rand_bits(params.l_b + 1 + cb + sb)
    t_rho_b = rand_bits(fo_r_bits + cb + sb)

    # Sigma announcements
    T_com = pp.fo_commit(t_r, t_v)
    T_comp_a = powmod(com_i, t_a, pp.N)
    T_comp_open = pp.fo_commit(t_rp, t_vp)

    T_E = pp.paillier_one_plus_n_pow(t_r)
    for j in range(n):
        T_E = (T_E * powmod(model.E[j], t_x[j], pp.N2)) % pp.N2

    T_Ep = (powmod(E_i, t_a, pp.N2) * pp.paillier_one_plus_n_pow(t_b - t_rp)) % pp.N2

    T_Cx = [pp.fo_commit(t_x[j], t_rho_x[j]) for j in range(n)]
    T_Ca = pp.fo_commit(t_a, t_rho_a)
    T_Cb = pp.fo_commit(t_b, t_rho_b)

    e = fiat_shamir_challenge(
        DOMAIN_DD,
        [
            pp.N, pp.g, pp.h, E_i, E_i_prime, com_i, com_i_prime,
            *C_x, C_a, C_b,
            T_com, T_comp_a, T_comp_open, T_E, T_Ep, *T_Cx, T_Ca, T_Cb,
        ],
        bits=cb,
    )

    # Integer responses
    z_x = tuple(t_x[j] + e * xs[j] for j in range(n))
    z_rho_x = tuple(t_rho_x[j] + e * rho_x[j] for j in range(n))
    z_r = t_r + e * r_i
    z_v = t_v + e * v_i
    z_a = t_a + e * a_i
    z_rho_a = t_rho_a + e * rho_a
    z_r_prime = t_rp + e * r_prime
    z_v_prime = t_vp + e * v_prime
    z_b = t_b + e * b_i
    z_rho_b = t_rho_b + e * rho_b

    # Range proofs: x_{i,j} in [-2^lx+1, 2^lx-1], r_i, a_i, b_i
    x_lim = mpz((1 << params.l_x) - 1)
    rp_x = tuple(prove_range(pp, C_x[j], xs[j], rho_x[j], -x_lim, x_lim, cb, sb) for j in range(n))
    rp_r = prove_range(pp, com_i, r_i, v_i, mpz(1) << (params.l_r - 1), (mpz(1) << params.l_r) - 1, cb, sb)
    rp_a = prove_range(pp, C_a, a_i, rho_a, (mpz(1) << (params.l_a - 1)) + 1, (mpz(1) << params.l_a) - 1, cb, sb)
    rp_b = prove_range(pp, C_b, b_i, rho_b, (mpz(1) << (params.l_b - 1)) + 1, (mpz(1) << params.l_b) - 1, cb, sb)

    proof = DriverProofDD(
        C_x=C_x, C_a=C_a, C_b=C_b, e=e,
        z_x=z_x, z_rho_x=z_rho_x,
        z_r=z_r, z_v=z_v, z_a=z_a, z_rho_a=z_rho_a,
        z_r_prime=z_r_prime, z_v_prime=z_v_prime, z_b=z_b, z_rho_b=z_rho_b,
        rp_x=rp_x, rp_r=rp_r, rp_a=rp_a, rp_b=rp_b,
    )
    return DriverReport(E_i=E_i, E_i_prime=E_i_prime, com_i=com_i, com_i_prime=com_i_prime, proof=proof)


def verify_driver_report(
    pp: PublicParams,
    model: EncryptedModel,
    report: DriverReport,
    params: HuangParams,
) -> bool:
    """Verify1 (Section IV-A p. 3782, Fig. 6 p. 3783): verify pi_DD_i."""
    n = len(model.E) - 1
    pr = report.proof
    if len(pr.C_x) != n or len(pr.z_x) != n or len(pr.z_rho_x) != n or len(pr.rp_x) != n:
        return False
    cb = params.challenge_bits
    if pr.e < 0 or pr.e.bit_length() > cb:
        return False

    # Group membership checks
    for elem in (report.com_i, report.com_i_prime, *pr.C_x, pr.C_a, pr.C_b):
        if elem <= 0 or elem >= pp.N or gcd(elem, pp.N) != 1:
            return False
    for ct in (report.E_i, report.E_i_prime):
        if ct <= 0 or ct >= pp.N2 or gcd(ct, pp.N) != 1:
            return False

    try:
        com_inv = invert(report.com_i, pp.N)
        comp_inv = invert(report.com_i_prime, pp.N)
        E_adj = (report.E_i * invert(model.E[n], pp.N2)) % pp.N2
        E_adj_inv = invert(E_adj, pp.N2)
        Ep_inv = invert(report.E_i_prime, pp.N2)

        T_com = (pp.fo_commit(pr.z_r, pr.z_v) * powmod(com_inv, pr.e, pp.N)) % pp.N
        T_comp_a = (modexp(report.com_i, pr.z_a, pp.N) * powmod(comp_inv, pr.e, pp.N)) % pp.N
        T_comp_open = (pp.fo_commit(pr.z_r_prime, pr.z_v_prime) * powmod(comp_inv, pr.e, pp.N)) % pp.N

        T_E = (pp.paillier_one_plus_n_pow(pr.z_r) * powmod(E_adj_inv, pr.e, pp.N2)) % pp.N2
        for j in range(n):
            T_E = (T_E * modexp(model.E[j], pr.z_x[j], pp.N2)) % pp.N2

        T_Ep = (
            modexp(report.E_i, pr.z_a, pp.N2)
            * pp.paillier_one_plus_n_pow(pr.z_b - pr.z_r_prime)
            * powmod(Ep_inv, pr.e, pp.N2)
        ) % pp.N2

        T_Cx = [
            (pp.fo_commit(pr.z_x[j], pr.z_rho_x[j]) * powmod(invert(pr.C_x[j], pp.N), pr.e, pp.N)) % pp.N
            for j in range(n)
        ]
        T_Ca = (pp.fo_commit(pr.z_a, pr.z_rho_a) * powmod(invert(pr.C_a, pp.N), pr.e, pp.N)) % pp.N
        T_Cb = (pp.fo_commit(pr.z_b, pr.z_rho_b) * powmod(invert(pr.C_b, pp.N), pr.e, pp.N)) % pp.N
    except ZeroDivisionError:
        return False

    e_check = fiat_shamir_challenge(
        DOMAIN_DD,
        [
            pp.N, pp.g, pp.h, report.E_i, report.E_i_prime, report.com_i, report.com_i_prime,
            *pr.C_x, pr.C_a, pr.C_b,
            T_com, T_comp_a, T_comp_open, T_E, T_Ep, *T_Cx, T_Ca, T_Cb,
        ],
        bits=cb,
    )
    if e_check != pr.e:
        return False

    # Verify all n + 3 range proofs
    x_lim = mpz((1 << params.l_x) - 1)
    for j in range(n):
        if not verify_range(pp, pr.C_x[j], -x_lim, x_lim, pr.rp_x[j], cb):
            return False
    if not verify_range(pp, report.com_i, mpz(1) << (params.l_r - 1), (mpz(1) << params.l_r) - 1, pr.rp_r, cb):
        return False
    if not verify_range(pp, pr.C_a, (mpz(1) << (params.l_a - 1)) + 1, (mpz(1) << params.l_a) - 1, pr.rp_a, cb):
        return False
    if not verify_range(pp, pr.C_b, (mpz(1) << (params.l_b - 1)) + 1, (mpz(1) << params.l_b) - 1, pr.rp_b, cb):
        return False
    return True


# ---------------------------------------------------------------------------
# Phase 3: IC Evaluating Driving Safety (Protocol 1 Step 2 + pi_DS_i, Fig. 7)
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class InsurerProofDS:
    C_alpha: mpz
    C_beta: mpz
    e: mpz
    z_alpha: mpz
    z_rho_alpha: mpz
    z_beta: mpz
    z_rho_beta: mpz
    z_upsilon: mpz
    z_Z: mpz
    rp_alpha: RangeProof
    rp_beta: RangeProof

    def to_bytes(self) -> bytes:
        base = serialize_ints([
            self.C_alpha, self.C_beta, self.e,
            self.z_alpha, self.z_rho_alpha, self.z_beta, self.z_rho_beta,
            self.z_upsilon, self.z_Z,
        ])
        return base + self.rp_alpha.to_bytes() + self.rp_beta.to_bytes()


@dataclass(frozen=True)
class InsurerEvalResult:
    m_i: mpz                       # Decrypted randomized score alpha_i*(a_i*y_i + b_i) + beta_i mod N
    E_frak: mpz                    # (E'_i)^{alpha_i} * (1+N)^{beta_i} mod N^2
    U_i: mpz                       # (1+N)^{m_i} * Upsilon_i^N mod N^2
    D_i: mpz                       # E_frak * U_i^{-1} mod N^2
    safe: int                      # Check(m_i): 1 if y_i >= 0, else 0
    proof: InsurerProofDS          # pi_DS_i (Fig. 7)

    def to_bytes(self) -> bytes:
        return serialize_ints([self.m_i, self.E_frak, self.U_i, self.D_i, self.safe]) + self.proof.to_bytes()


def insurer_evaluate(
    pp: PublicParams,
    sk: InsurerSecretKey,
    E_i_prime: mpz,
    params: HuangParams,
) -> InsurerEvalResult:
    """Protocol 1 Step 2 (p. 3783) + pi_DS_i (Fig. 7, p. 3784): Time-Eval."""
    # Step 2.2: alpha_i in (2^(l_alpha-1), 2^l_alpha - 1], beta_i in (2^(l_beta-1), 2^l_beta - 1]
    alpha_i = rand_exact_bits(params.l_alpha, strict_lower=True)
    beta_i = rand_exact_bits(params.l_beta, strict_lower=True)

    # Step 2.3: E_frak = (E'_i)^{alpha_i} * (1+N)^{beta_i} mod N^2
    E_frak = (powmod(E_i_prime, alpha_i, pp.N2) * pp.paillier_one_plus_n_pow(beta_i)) % pp.N2

    # Step 2.4: Decrypt E_frak to m_i in [0, N)
    m_i = sk.decrypt(pp, E_frak)

    # Step 2.5: U_i = (1+N)^{m_i} * Upsilon_i^N mod N^2
    U_i, upsilon_i = pp.paillier_encrypt(m_i)

    # Step 2.6: D_i = E_frak * U_i^{-1} mod N^2
    D_i = (E_frak * invert(U_i, pp.N2)) % pp.N2

    # Step 2.7: Z_i = D_i^{N^{-1} mod phi(N)} mod N
    Z_i = sk.extract_nth_root(pp, D_i)

    # Step 2.8: pi_DS_i (Fig. 7)
    rho_alpha = pp.fo_randomness()
    C_alpha = pp.fo_commit(alpha_i, rho_alpha)
    rho_beta = pp.fo_randomness()
    C_beta = pp.fo_commit(beta_i, rho_beta)

    cb = params.challenge_bits
    sb = params.zk_stat_bits
    fo_r_bits = pp.zeta + pp.tau + 1

    t_alpha = rand_bits(params.l_alpha + 1 + cb + sb)
    t_rho_alpha = rand_bits(fo_r_bits + cb + sb)
    t_beta = rand_bits(params.l_beta + 1 + cb + sb)
    t_rho_beta = rand_bits(fo_r_bits + cb + sb)
    t_upsilon = rand_coprime(pp.N)
    t_Z = rand_coprime(pp.N)

    T_D = powmod(t_Z, pp.N, pp.N2)
    T_Efrak = (powmod(E_i_prime, t_alpha, pp.N2) * pp.paillier_one_plus_n_pow(t_beta)) % pp.N2
    T_U = powmod(t_upsilon, pp.N, pp.N2)
    T_Calpha = pp.fo_commit(t_alpha, t_rho_alpha)
    T_Cbeta = pp.fo_commit(t_beta, t_rho_beta)

    e = fiat_shamir_challenge(
        DOMAIN_DS,
        [
            pp.N, pp.g, pp.h, E_i_prime, m_i, E_frak, U_i, D_i,
            C_alpha, C_beta,
            T_D, T_Efrak, T_U, T_Calpha, T_Cbeta,
        ],
        bits=cb,
    )

    z_alpha = t_alpha + e * alpha_i
    z_rho_alpha = t_rho_alpha + e * rho_alpha
    z_beta = t_beta + e * beta_i
    z_rho_beta = t_rho_beta + e * rho_beta
    z_upsilon = (t_upsilon * powmod(upsilon_i, e, pp.N)) % pp.N
    z_Z = (t_Z * powmod(Z_i, e, pp.N)) % pp.N

    rp_alpha = prove_range(
        pp, C_alpha, alpha_i, rho_alpha,
        (mpz(1) << (params.l_alpha - 1)) + 1, (mpz(1) << params.l_alpha) - 1, cb, sb,
    )
    rp_beta = prove_range(
        pp, C_beta, beta_i, rho_beta,
        (mpz(1) << (params.l_beta - 1)) + 1, (mpz(1) << params.l_beta) - 1, cb, sb,
    )

    proof = InsurerProofDS(
        C_alpha=C_alpha, C_beta=C_beta, e=e,
        z_alpha=z_alpha, z_rho_alpha=z_rho_alpha,
        z_beta=z_beta, z_rho_beta=z_rho_beta,
        z_upsilon=z_upsilon, z_Z=z_Z,
        rp_alpha=rp_alpha, rp_beta=rp_beta,
    )
    safe = pp.check_sign(m_i)
    return InsurerEvalResult(m_i=m_i, E_frak=E_frak, U_i=U_i, D_i=D_i, safe=safe, proof=proof)


def verify_insurer_eval(
    pp: PublicParams,
    E_i_prime: mpz,
    eval_res: InsurerEvalResult,
    params: HuangParams,
) -> bool:
    """Verify2 + Check (Section IV-A p. 3782, Fig. 7 p. 3784): verify pi_DS_i and Check(m_i)."""
    pr = eval_res.proof
    cb = params.challenge_bits
    if pr.e < 0 or pr.e.bit_length() > cb:
        return False
    if eval_res.m_i < 0 or eval_res.m_i >= pp.N:
        return False
    if eval_res.safe != pp.check_sign(eval_res.m_i):
        return False

    for elem in (pr.C_alpha, pr.C_beta, pr.z_upsilon, pr.z_Z):
        if elem <= 0 or elem >= pp.N or gcd(elem, pp.N) != 1:
            return False
    for ct in (E_i_prime, eval_res.E_frak, eval_res.U_i, eval_res.D_i):
        if ct <= 0 or ct >= pp.N2 or gcd(ct, pp.N) != 1:
            return False

    try:
        # Check D_i == E_frak * U_i^{-1} mod N^2
        if (eval_res.E_frak * invert(eval_res.U_i, pp.N2)) % pp.N2 != eval_res.D_i:
            return False

        T_D = (powmod(pr.z_Z, pp.N, pp.N2) * powmod(invert(eval_res.D_i, pp.N2), pr.e, pp.N2)) % pp.N2
        T_Efrak = (
            modexp(E_i_prime, pr.z_alpha, pp.N2)
            * pp.paillier_one_plus_n_pow(pr.z_beta)
            * powmod(invert(eval_res.E_frak, pp.N2), pr.e, pp.N2)
        ) % pp.N2
        U_adj = (eval_res.U_i * pp.paillier_one_plus_n_pow(-eval_res.m_i)) % pp.N2
        T_U = (powmod(pr.z_upsilon, pp.N, pp.N2) * powmod(invert(U_adj, pp.N2), pr.e, pp.N2)) % pp.N2
        T_Calpha = (pp.fo_commit(pr.z_alpha, pr.z_rho_alpha) * powmod(invert(pr.C_alpha, pp.N), pr.e, pp.N)) % pp.N
        T_Cbeta = (pp.fo_commit(pr.z_beta, pr.z_rho_beta) * powmod(invert(pr.C_beta, pp.N), pr.e, pp.N)) % pp.N
    except ZeroDivisionError:
        return False

    e_check = fiat_shamir_challenge(
        DOMAIN_DS,
        [
            pp.N, pp.g, pp.h, E_i_prime, eval_res.m_i, eval_res.E_frak, eval_res.U_i, eval_res.D_i,
            pr.C_alpha, pr.C_beta,
            T_D, T_Efrak, T_U, T_Calpha, T_Cbeta,
        ],
        bits=cb,
    )
    if e_check != pr.e:
        return False

    if not verify_range(
        pp, pr.C_alpha, (mpz(1) << (params.l_alpha - 1)) + 1, (mpz(1) << params.l_alpha) - 1, pr.rp_alpha, cb
    ):
        return False
    if not verify_range(
        pp, pr.C_beta, (mpz(1) << (params.l_beta - 1)) + 1, (mpz(1) << params.l_beta) - 1, pr.rp_beta, cb
    ):
        return False
    return True
