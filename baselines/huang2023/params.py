"""Parameters of Huang et al. (IEEE TVT 2023), 'Blockchain-Assisted Personalized
Car Insurance With Privacy Preservation and Fraud Resistance'.

All values are taken directly from Section III-B (p. 3780), Section IV-A/B
(pp. 3782-3784), and Section VI-B (pp. 3788-3789) of the paper.
"""
from dataclasses import dataclass


@dataclass(frozen=True)
class HuangParams:
    # Security & modulus parameters (Section IV-A p. 3782, Section VI-B p. 3788)
    tau: int = 256       # FO commitment randomness parameter r in [0, 2^tau * N)
    zeta: int = 2048     # RSA / Paillier modulus bit length (N = p*q, safe primes)

    # Fixed-point scaling: 4 decimal digits (Section VI-B p. 3789)
    scale: int = 10_000
    l_w: int = 17        # |w_j| <= 2^l_w - 1
    l_eps: int = 17      # |eps| <= 2^l_eps - 1
    l_x: int = 24        # |x_{i,j}| <= 2^l_x - 1

    # Masking bit lengths (Section VI-B p. 3788)
    l_r: int = 300       # r_i in [2^(l_r-1), 2^l_r - 1]
    l_a: int = 300       # a_i in (2^(l_a-1), 2^l_a - 1]
    l_b: int = 250       # b_i in (2^(l_b-1), 2^l_b - 1]
    l_alpha: int = 600   # alpha_i in (2^(l_alpha-1), 2^l_alpha - 1]
    l_beta: int = 350    # beta_i in (2^(l_beta-1), 2^l_beta - 1]

    # Fiat-Shamir challenge & statistical ZK hiding bits for integer Sigma proofs
    challenge_bits: int = 128   # 128-bit challenge (2^-128 soundness, matches 128-bit security)
    zk_stat_bits: int = 80      # 80-bit statistical hiding margin for integer responses

    # Feature dimensions
    n_features: int = 5         # Default comparison workload: SP2UBI m=5 (+ intercept)

    @property
    def kappa(self) -> int:
        """Section III-B p. 3780: kappa >= max(l_w + l_x + 5, l_eps + 5)."""
        return max(self.l_w + self.l_x + 5, self.l_eps + 5)

    def validate(self) -> None:
        """Verify all correctness conditions from Section IV-B (p. 3784) & V-A (p. 3786)."""
        k = self.kappa
        assert self.l_r > k, f"l_r ({self.l_r}) must be > kappa ({k})"
        assert self.l_b > k, f"l_b ({self.l_b}) must be > kappa ({k})"
        assert self.l_a > self.l_b, f"l_a ({self.l_a}) must be > l_b ({self.l_b})"
        assert self.l_beta > self.l_a + k, f"l_beta ({self.l_beta}) must be > l_a + kappa ({self.l_a + k})"
        assert self.l_alpha > self.l_beta, f"l_alpha ({self.l_alpha}) must be > l_beta ({self.l_beta})"
        assert self.l_alpha + self.l_a + k + 100 < self.zeta, "overflow risk mod N"


# Paper's exact parameter sets
HUANG_M5 = HuangParams(n_features=5)     # SP2UBI workload (m = 5 features + intercept)
HUANG_N34 = HuangParams(n_features=34)   # Huang et al. Table II workload (Grab dataset, n = 34)

# Published reference numbers from Huang et al. (IEEE TVT 2023), Table II & Fig. 12 (p. 3789)
PUBLISHED_HUANG_2023 = {
    "citation": "Huang et al., IEEE Trans. Veh. Technol., vol. 72, no. 3, pp. 3777-3792, Mar. 2023",
    "n_features": 34,
    "tau": 256,
    "zeta": 2048,
    "l_w": 17,
    "l_eps": 17,
    "l_x": 24,
    "trials": 20,
    "driver_device": "Android smartphone (Kirin 980, 6 GB RAM), Java prototype",
    "ic_device": "Mac laptop (Dual-Core Intel Core i7, 16 GB RAM), Java prototype",
    "blockchain": "Hyperledger Fabric v2.1 (2s block time, RAFT)",
    "table_ii_ms": {
        "time_rep_plaintext_ms": 112.0,
        "time_rep_scheme_ms": 3708.0,
        "time_eval_plaintext_ms": 84.0,
        "time_eval_scheme_ms": 1995.0,
    },
    "fig_12b_range_proof_lx24_ms": {
        "prove_mean_approx_ms": 75.0,
        "verify_mean_approx_ms": 50.0,
        "note": "Read from Fig. 12(b) bar chart (100 trials, Kirin 980 / Java); exact values not tabulated.",
    },
    "upload_raw_trip_kb": 327.0,
    "upload_note": "327 KB includes ~1500 raw encrypted trip telemetry records (DA_i); on-chain storage is hashes (~hundreds of bytes).",
}
