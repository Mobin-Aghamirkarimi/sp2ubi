"""Zero-knowledge integer range proofs over Fujisaki-Okamoto commitments.

Implements a square-decomposition range proof over Z_N^* (Lipmaa / Boudot /
Couteau-Peters-Pointcheval [26], EUROCRYPT 2017, cited in Huang et al.
Section IV-B, p. 3784).

Given an FO commitment C = g^x * h^r mod N and public interval [A, B], the
prover proves x in [A, B] by showing u = (x - A)*(B - x) >= 0 via Lagrange's
four-square decomposition u = w1^2 + w2^2 + w3^2 + w4^2 in a single batched
Fiat-Shamir Sigma protocol with compact challenge-verification encoding.
"""
from dataclasses import dataclass
import secrets
from typing import Tuple

import gmpy2
from gmpy2 import mpz, powmod, invert, gcd, is_prime, isqrt, is_square

from .paillier_fo import (
    PublicParams,
    fiat_shamir_challenge,
    modexp,
    rand_bits,
    serialize_ints,
)

DOMAIN_RANGE = b"HUANG2023-FO-RANGE-PROOF-V1"


def _cornacchia_two_squares(p: mpz) -> Tuple[mpz, mpz]:
    """Given prime p == 1 (mod 4), return (a, b) with a^2 + b^2 = p."""
    # Find quadratic non-residue and square root of -1 mod p
    exp = (p - 1) >> 2
    r = mpz(0)
    for cand in range(2, 1000):
        x = powmod(mpz(cand), exp, p)
        if (x * x) % p == p - 1:
            r = x
            break
    if r == 0:
        while True:
            cand = mpz(2 + secrets.randbelow(int(p) - 3))
            x = powmod(cand, exp, p)
            if (x * x) % p == p - 1:
                r = x
                break
    if r > (p >> 1):
        r = p - r
    limit = isqrt(p)
    a, b = p, r
    while b > limit:
        a, b = b, a % b
    c_sq = p - b * b
    c = isqrt(c_sq)
    assert b * b + c * c == p
    return b, c


def four_squares(u: int | mpz) -> Tuple[mpz, mpz, mpz, mpz]:
    """Decompose any non-negative integer u into u = w1^2 + w2^2 + w3^2 + w4^2.

    Uses the Rabin-Shallit randomized reduction to a prime p == 1 (mod 4)
    followed by Cornacchia's algorithm. Runs in < 1 ms even for 1200-bit u.
    """
    u = mpz(u)
    if u < 0:
        raise ValueError("Cannot decompose negative integer into four squares")
    if u == 0:
        return mpz(0), mpz(0), mpz(0), mpz(0)

    # Factor out powers of 4
    scale = mpz(1)
    while (u & 3) == 0:
        u >>= 2
        scale <<= 1

    if is_square(u):
        return scale * isqrt(u), mpz(0), mpz(0), mpz(0)

    # Small values: direct search
    if u < 10_000:
        s1 = isqrt(u)
        for w1 in range(int(s1), -1, -1):
            r1 = u - w1 * w1
            s2 = isqrt(r1)
            for w2 in range(int(s2), -1, -1):
                r2 = r1 - w2 * w2
                s3 = isqrt(r2)
                for w3 in range(int(s3), -1, -1):
                    r3 = r2 - w3 * w3
                    if is_square(r3):
                        return (
                            scale * mpz(w1),
                            scale * mpz(w2),
                            scale * mpz(w3),
                            scale * isqrt(r3),
                        )

    # Randomized Rabin-Shallit: pick w1 near isqrt(u) so remainder is ~half bit-length
    s = isqrt(u)
    # Try small offsets first (remainder ~ 2*delta*sqrt(u)), then wider random offsets
    for attempt in range(50_000):
        if attempt < 512:
            delta = attempt
        else:
            delta = secrets.randbelow(int(min(s, mpz(1) << 40)) + 1)
        w1 = s - delta
        if w1 < 0:
            w1 = mpz(0)
        rem1 = u - w1 * w1
        if rem1 == 0:
            return scale * w1, mpz(0), mpz(0), mpz(0)
        if is_square(rem1):
            return scale * w1, scale * isqrt(rem1), mpz(0), mpz(0)

        s2 = isqrt(rem1)
        # Ensure p = rem1 - w2^2 == 1 (mod 4)
        # Check parity / mod 4 of rem1 to choose valid w2 parity
        w2 = mpz(secrets.randbelow(int(s2) + 1))
        # Adjust w2 by at most 2 so (rem1 - w2^2) % 4 == 1
        p = rem1 - w2 * w2
        if (p & 3) != 1:
            if w2 > 0 and ((rem1 - (w2 - 1) * (w2 - 1)) & 3) == 1:
                w2 -= 1
                p = rem1 - w2 * w2
            elif w2 + 1 <= s2 and ((rem1 - (w2 + 1) * (w2 + 1)) & 3) == 1:
                w2 += 1
                p = rem1 - w2 * w2
            else:
                continue

        if p <= 1:
            continue
        if is_prime(p, 25):
            w3, w4 = _cornacchia_two_squares(p)
            return scale * w1, scale * w2, scale * w3, scale * w4

    raise RuntimeError("four_squares failed to find decomposition")


@dataclass(frozen=True)
class RangeProof:
    """Compact non-interactive FO range proof for x in [A, B]."""
    C_u: mpz
    C_w: Tuple[mpz, mpz, mpz, mpz]
    e: mpz
    z_x2: mpz
    z_r: mpz
    z_ru: mpz
    z_w: Tuple[mpz, mpz, mpz, mpz]
    z_rk: Tuple[mpz, mpz, mpz, mpz]
    z_rsq: mpz

    def to_bytes(self) -> bytes:
        return serialize_ints([
            self.C_u,
            *self.C_w,
            self.e,
            self.z_x2,
            self.z_r,
            self.z_ru,
            *self.z_w,
            *self.z_rk,
            self.z_rsq,
        ])


def _sample_mask(secret_bits: int, challenge_bits: int, stat_bits: int) -> mpz:
    """Sample non-negative masking integer for statistical zero-knowledge over Z."""
    return rand_bits(secret_bits + challenge_bits + stat_bits)


def prove_range(
    pp: PublicParams,
    C: mpz,
    x: mpz,
    r: mpz,
    A: mpz,
    B: mpz,
    challenge_bits: int = 128,
    stat_bits: int = 80,
) -> RangeProof:
    """Prove x in [A, B] for FO commitment C = g^x * h^r mod N."""
    x = mpz(x)
    r = mpz(r)
    A = mpz(A)
    B = mpz(B)
    if x < A or x > B:
        raise ValueError(f"Witness x={x} out of range [{A}, {B}]")

    x1 = x - A
    x2 = B - x
    u = x1 * x2
    w1, w2, w3, w4 = four_squares(u)
    ws = (w1, w2, w3, w4)

    # Derived commitments: C1 commits to (x-A, r), C2 commits to (B-x, -r)
    C1 = (C * modexp(pp.g, -A, pp.N)) % pp.N
    C2 = (modexp(pp.g, B, pp.N) * invert(C, pp.N)) % pp.N

    # Fresh FO commitments to w1..w4 and u = x1*x2
    rks = tuple(pp.fo_randomness() for _ in range(4))
    C_w = tuple(pp.fo_commit(ws[k], rks[k]) for k in range(4))
    r_u = pp.fo_randomness()
    C_u = (powmod(C1, x2, pp.N) * powmod(pp.h, r_u, pp.N)) % pp.N

    # Randomness linking prod C_wk^{w_k} * h^{r_sq} == C_u
    r_sq = r * x2 + r_u - sum(ws[k] * rks[k] for k in range(4))

    # Bit bounds for statistical zero-knowledge masks
    span_bits = max(1, (B - A).bit_length())
    r_bits = pp.zeta + pp.tau + 1
    w_bits = span_bits + 1
    rsq_bits = max(r_bits + span_bits + 3, r_sq.bit_length() + 1)

    t_x2 = _sample_mask(span_bits, challenge_bits, stat_bits)
    t_r = _sample_mask(r_bits, challenge_bits, stat_bits)
    t_ru = _sample_mask(r_bits, challenge_bits, stat_bits)
    t_w = tuple(_sample_mask(w_bits, challenge_bits, stat_bits) for _ in range(4))
    t_rk = tuple(_sample_mask(r_bits, challenge_bits, stat_bits) for _ in range(4))
    t_rsq = _sample_mask(rsq_bits, challenge_bits, stat_bits)

    # Sigma announcements
    T2 = (powmod(pp.g, t_x2, pp.N) * powmod(pp.h_inv, t_r, pp.N)) % pp.N
    Tu = (powmod(C1, t_x2, pp.N) * powmod(pp.h, t_ru, pp.N)) % pp.N
    Tw = tuple((powmod(pp.g, t_w[k], pp.N) * powmod(pp.h, t_rk[k], pp.N)) % pp.N for k in range(4))
    Tsq = powmod(pp.h, t_rsq, pp.N)
    for k in range(4):
        Tsq = (Tsq * powmod(C_w[k], t_w[k], pp.N)) % pp.N

    e = fiat_shamir_challenge(
        DOMAIN_RANGE,
        [pp.N, pp.g, pp.h, C, A, B, C_u, *C_w, T2, Tu, *Tw, Tsq],
        bits=challenge_bits,
    )

    # Integer responses z = t + e * witness
    z_x2 = t_x2 + e * x2
    z_r = t_r + e * r
    z_ru = t_ru + e * r_u
    z_w = tuple(t_w[k] + e * ws[k] for k in range(4))
    z_rk = tuple(t_rk[k] + e * rks[k] for k in range(4))
    z_rsq = t_rsq + e * r_sq

    return RangeProof(
        C_u=C_u,
        C_w=C_w,
        e=e,
        z_x2=z_x2,
        z_r=z_r,
        z_ru=z_ru,
        z_w=z_w,
        z_rk=z_rk,
        z_rsq=z_rsq,
    )


def verify_range(
    pp: PublicParams,
    C: mpz,
    A: mpz,
    B: mpz,
    proof: RangeProof,
    challenge_bits: int = 128,
) -> bool:
    """Verify a RangeProof that C commits to x in [A, B]."""
    A = mpz(A)
    B = mpz(B)
    if A > B:
        return False
    # Basic group membership checks (must be units in Z_N^*)
    for elem in (C, proof.C_u, *proof.C_w):
        if elem <= 0 or elem >= pp.N or gcd(elem, pp.N) != 1:
            return False
    if proof.e < 0 or proof.e.bit_length() > challenge_bits:
        return False

    try:
        C1 = (C * modexp(pp.g, -A, pp.N)) % pp.N
        C2 = (modexp(pp.g, B, pp.N) * invert(C, pp.N)) % pp.N
        C2_inv = invert(C2, pp.N)
        Cu_inv = invert(proof.C_u, pp.N)
        Cw_inv = tuple(invert(c, pp.N) for c in proof.C_w)
    except ZeroDivisionError:
        return False

    # Reconstruct announcements T* from (e, z*)
    T2 = (modexp(pp.g, proof.z_x2, pp.N) * modexp(pp.h_inv, proof.z_r, pp.N) * powmod(C2_inv, proof.e, pp.N)) % pp.N
    Tu = (modexp(C1, proof.z_x2, pp.N) * modexp(pp.h, proof.z_ru, pp.N) * powmod(Cu_inv, proof.e, pp.N)) % pp.N
    Tw = tuple(
        (modexp(pp.g, proof.z_w[k], pp.N) * modexp(pp.h, proof.z_rk[k], pp.N) * powmod(Cw_inv[k], proof.e, pp.N)) % pp.N
        for k in range(4)
    )
    Tsq = (modexp(pp.h, proof.z_rsq, pp.N) * powmod(Cu_inv, proof.e, pp.N)) % pp.N
    for k in range(4):
        Tsq = (Tsq * modexp(proof.C_w[k], proof.z_w[k], pp.N)) % pp.N

    e_check = fiat_shamir_challenge(
        DOMAIN_RANGE,
        [pp.N, pp.g, pp.h, C, A, B, proof.C_u, *proof.C_w, T2, Tu, *Tw, Tsq],
        bits=challenge_bits,
    )
    return e_check == proof.e
