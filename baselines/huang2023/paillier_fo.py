"""Paillier cryptosystem (2048-bit safe-prime RSA modulus) and Fujisaki-Okamoto
integer commitments over Z_N^*, accelerated with gmpy2.

Implements Section III-A (pp. 3779-3780) and Section IV-A (p. 3782) of
Huang et al. (IEEE TVT 2023).
"""
from dataclasses import dataclass
import hashlib
import secrets
from typing import Iterable, Tuple

import gmpy2
from gmpy2 import mpz, powmod, invert, gcd, is_prime, lcm


def rand_below(n: int) -> mpz:
    return mpz(secrets.randbelow(int(n)))


def rand_bits(bits: int) -> mpz:
    """Uniform integer in [0, 2^bits - 1]."""
    return mpz(secrets.randbits(bits))


def rand_exact_bits(bits: int, strict_lower: bool = False) -> mpz:
    """Uniform integer in [2^(bits-1), 2^bits - 1] (or (2^(bits-1), 2^bits - 1] if strict_lower)."""
    low = (1 << (bits - 1)) + (1 if strict_lower else 0)
    span = (1 << bits) - low
    return mpz(low + secrets.randbelow(span))


def rand_coprime(N: mpz) -> mpz:
    N_int = int(N)
    while True:
        r = mpz(1 + secrets.randbelow(N_int - 1))
        if gcd(r, N) == 1:
            return r


def _gen_safe_prime(bits: int) -> Tuple[mpz, mpz]:
    """Generate a safe prime p = 2*p' + 1 of exact bit length `bits`."""
    while True:
        q = mpz(secrets.randbits(bits - 1)) | (mpz(1) << (bits - 2)) | mpz(1)
        if not is_prime(q, 25):
            continue
        p = (q << 1) + 1
        if is_prime(p, 25):
            return p, q


def _gen_regular_prime(bits: int) -> mpz:
    """Fast prime generation (used only when safe_primes=False in unit tests)."""
    while True:
        p = mpz(secrets.randbits(bits)) | (mpz(1) << (bits - 1)) | mpz(1)
        if is_prime(p, 25):
            return p


def modexp(base: mpz, exp: mpz, mod: mpz) -> mpz:
    """Compute base^exp mod `mod`, supporting negative exponents via modular inverse."""
    if exp >= 0:
        return powmod(base, exp, mod)
    return powmod(invert(base, mod), -exp, mod)


@dataclass(frozen=True)
class PublicParams:
    """Public parameters (N, N^2, g, h, tau, zeta) shared by all parties."""
    N: mpz
    N2: mpz
    g: mpz
    h: mpz
    g_inv: mpz
    h_inv: mpz
    tau: int
    zeta: int

    def fo_commit(self, m: mpz, r: mpz) -> mpz:
        """FO commitment C = g^m * h^r mod N (Section III-A.2, p. 3780)."""
        gm = powmod(self.g, m, self.N) if m >= 0 else powmod(self.g_inv, -m, self.N)
        hr = powmod(self.h, r, self.N) if r >= 0 else powmod(self.h_inv, -r, self.N)
        return (gm * hr) % self.N

    def fo_randomness(self) -> mpz:
        """Sample r uniformly from [0, 2^tau * N) (Section III-A.2, p. 3780)."""
        return rand_below(int(self.N) << self.tau)

    def paillier_one_plus_n_pow(self, m: mpz) -> mpz:
        """Exact identity (1 + N)^m mod N^2 = (1 + (m mod N) * N) mod N^2."""
        return (mpz(1) + (m % self.N) * self.N) % self.N2

    def paillier_encrypt(self, m: mpz, gamma: mpz | None = None) -> Tuple[mpz, mpz]:
        """Enc(m) = (1 + N)^m * gamma^N mod N^2 (Section III-A.1, p. 3779)."""
        if gamma is None:
            gamma = rand_coprime(self.N)
        c = (self.paillier_one_plus_n_pow(m) * powmod(gamma, self.N, self.N2)) % self.N2
        return c, gamma

    def check_sign(self, m_i: mpz) -> int:
        """Huang et al. Check(m_i) (Section IV-B, p. 3784):
        Returns 1 (safe, y_i >= 0) if Len(m_i) << zeta (m_i < N/2), else 0 (unsafe, y_i < 0).
        """
        return 1 if m_i < (self.N >> 1) else 0


@dataclass(frozen=True)
class InsurerSecretKey:
    """IC private key sk = (p, q, lambda, phi(N)) with precomputed CRT helpers."""
    p: mpz
    q: mpz
    lam: mpz
    phi: mpz
    p2: mpz
    q2: mpz
    hp: mpz
    hq: mpz
    q2_inv_p2: mpz
    n_inv_phi: mpz
    q_inv_p: mpz

    def decrypt(self, pp: PublicParams, c: mpz) -> mpz:
        """CRT-accelerated Paillier decryption returning m in [0, N)."""
        # Decrypt mod p^2 and mod q^2, then recombine via Garner's CRT
        cp = powmod(c % self.p2, self.p - 1, self.p2)
        mp = (((cp - 1) // self.p) * self.hp) % self.p
        cq = powmod(c % self.q2, self.q - 1, self.q2)
        mq = (((cq - 1) // self.q) * self.hq) % self.q
        h = ((mp - mq) * self.q_inv_p) % self.p
        return mq + h * self.q

    def decrypt_signed(self, pp: PublicParams, c: mpz) -> mpz:
        """Decrypt and map [0, N) to signed [-N/2, N/2)."""
        m = self.decrypt(pp, c)
        if m >= (pp.N >> 1):
            return m - pp.N
        return m

    def extract_nth_root(self, pp: PublicParams, D: mpz) -> mpz:
        """Extract Z_i = D^(N^-1 mod phi(N)) mod N (Protocol 1 Step 2.7, p. 3783)."""
        ep = self.n_inv_phi % (self.p - 1)
        eq = self.n_inv_phi % (self.q - 1)
        zp = powmod(D % self.p, ep, self.p)
        zq = powmod(D % self.q, eq, self.q)
        h = ((zp - zq) * self.q_inv_p) % self.p
        return zq + h * self.q


def setup_system(zeta: int = 2048, tau: int = 256, safe_primes: bool = True) -> Tuple[PublicParams, InsurerSecretKey]:
    """One-time system setup (Section IV-A, p. 3782).

    Generates RSA modulus N = p*q of bit length `zeta` (with safe primes p, q when
    safe_primes=True as specified), large-order generators g, h in QR_N, and IC's sk.
    """
    half = zeta // 2
    while True:
        if safe_primes:
            p, _ = _gen_safe_prime(half)
            q, _ = _gen_safe_prime(zeta - half)
        else:
            p = _gen_regular_prime(half)
            q = _gen_regular_prime(zeta - half)
        if p == q:
            continue
        N = p * q
        if N.bit_length() == zeta:
            break

    N2 = N * N
    phi = (p - 1) * (q - 1)
    lam = lcm(p - 1, q - 1)

    # Large-order generators g, h in QR_N (squares of random units mod N)
    def _rand_qr() -> mpz:
        while True:
            x = rand_coprime(N)
            sq = (x * x) % N
            if sq != 1 and gcd(sq - 1, N) == 1:
                return sq

    g = _rand_qr()
    h = _rand_qr()
    while h == g:
        h = _rand_qr()

    pp = PublicParams(
        N=N,
        N2=N2,
        g=g,
        h=h,
        g_inv=invert(g, N),
        h_inv=invert(h, N),
        tau=tau,
        zeta=zeta,
    )

    p2 = p * p
    q2 = q * q
    # L_p((1+N)^(p-1) mod p^2) = ((1 + (p-1)N) - 1) / p = (p-1)*q mod p
    hp = invert(((p - 1) * q) % p, p)
    hq = invert(((q - 1) * p) % q, q)
    q2_inv_p2 = invert(q2, p2)
    n_inv_phi = invert(N, phi)
    q_inv_p = invert(q, p)

    sk = InsurerSecretKey(
        p=p, q=q, lam=lam, phi=phi,
        p2=p2, q2=q2, hp=hp, hq=hq,
        q2_inv_p2=q2_inv_p2, n_inv_phi=n_inv_phi, q_inv_p=q_inv_p,
    )
    return pp, sk


# ---------------------------------------------------------------------------
# Fiat-Shamir hash & compact binary serialization
# ---------------------------------------------------------------------------

def int_to_bytes_signed(x: int | mpz) -> bytes:
    """Compact signed big-endian representation: 1-byte sign (0 pos, 1 neg) + 4-byte length + magnitude."""
    xi = int(x)
    sign = 1 if xi < 0 else 0
    mag = -xi if sign else xi
    blen = (mag.bit_length() + 7) // 8
    raw = mag.to_bytes(blen, "big") if blen > 0 else b""
    return bytes([sign]) + blen.to_bytes(4, "big") + raw


def serialize_ints(vals: Iterable[int | mpz]) -> bytes:
    """Compact deterministic binary serialization of a sequence of integers."""
    parts = [int_to_bytes_signed(v) for v in vals]
    return len(parts).to_bytes(4, "big") + b"".join(parts)


def fiat_shamir_challenge(domain: bytes, items: Iterable[int | mpz], bits: int = 128) -> mpz:
    """Hash domain separator and integer transcript items to a `bits`-bit challenge."""
    h = hashlib.sha256()
    h.update(domain)
    for v in items:
        h.update(int_to_bytes_signed(v))
    digest = h.digest()
    nbytes = (bits + 7) // 8
    val = int.from_bytes(digest[:nbytes], "big")
    mask = (1 << bits) - 1
    return mpz(val & mask)
