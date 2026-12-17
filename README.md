# SP2UBI

Reference implementation and evaluation code of **SP2UBI: Secure and privacy-preserving usage-based insurance**. The
repository contains the protocol of the four entities (OBU, RSU, TSP, insurer) with its risk path (BFV under one
insurer key, homomorphic MAC with two tag blocks, BBS04 group signatures with a dealer-free opening key, receipts,
settlement and dispute) and its speed-verification path (roadside FDOA speed check with two-party exponential
ElGamal), the tests, the speed-check simulation, the re-implementation of the scheme of Huang et al. used in the
comparison, and the scripts and stored results behind every number of the evaluation.

## Requirements

- Linux x86-64 and **Python 3.12**. The `openfhe` wheel (1.5.1.0.24.4) contains a CPython 3.12 extension only; on
  another Python version it installs but fails at import.
- `curl` for the download script.
- Optional, for single parts:
  - SageMath and the lattice estimator (malb/lattice-estimator, commit 53da598) for
    the lattice-security estimate;
  - Octave 8.4.0 and QuaDRiGa v2.8.1 (git 2778666) with the patch in `speedcheck_sim/`
    for a full rerun of the speed-check simulation (eclipse-sumo 1.28.0 is in `requirements/speedcheck_sim.lock`).

## Installation

All commands run from the repository root.

```
python3.12 -m venv .venv
.venv/bin/pip install -r requirements/core.lock
bash data/fetch_so2021.sh          # synthetic telematics data set of So et al. (2021)
```

The other parts use their own pinned environments, created the same way:

| Environment | Lock file | Used for |
|---|---|---|
| `.venv` | `requirements/core.lock` | implementation, tests, HomMAC checks, dating, sizes, evaluation-key check, derived values, risk-path timings |
| `.venv-riskmodel` | `requirements/riskmodel.lock` | risk-model fit |
| `.venv-speed` | `requirements/speed.lock` | Fig. 2, speed-path timings, figures of the Huang et al. comparison |
| `.venv-paillier` | `requirements/paillier.lock` | Paillier baseline and the Huang et al. re-implementation (created by `experiments/timings/setup_envs.sh`) |
| `.venv-sim` | `requirements/speedcheck_sim.lock` | speed-check simulation |

For example: `python3.12 -m venv .venv-riskmodel && .venv-riskmodel/bin/pip install -r requirements/riskmodel.lock`.

The data set is not redistributed. `data/fetch_so2021.sh` downloads it from the page of its authors (override the
address with `SO2021_URL`, or put the file at `data/telematics_syn-032021.csv` by hand). The
stage-2 records of the speed-check simulation are included; see `speedcheck_sim/README.md`.

## Documentation

`docs/` describes the columns of the data files behind the detection results and gives notes on the speed path.

## Tests

```
.venv/bin/python -m pytest -q tests
```

136 tests (short). Without the data set the five tests that need it are skipped (131 passed, 5 skipped). The tests
exercise the protocol and the deviations of a TSP named in the paper: a substituted model, and altered, replayed,
dropped or injected records. `.venv/bin/python scripts/run_epoch_demo.py` runs one honest epoch and every deviation
and prints what the insurer detects. Further tests: `.venv/bin/python -m pytest -q experiments/sizes` (sizes of the
simpler designs) and `.venv-sim/bin/python -m pytest -q speedcheck_sim/tests` (speed-check pipeline components and the
urban estimator; 32 tests, of which the two QuaDRiGa tests are skipped without Octave).

## Results and how to reproduce them

Each script writes its result into the `results/` folder next to it; the stored files there are the results the paper
reports. Runtime: short (minutes), medium (up to about an hour), long (hours).

| Paper item | Command | Expected result | Runtime |
|---|---|---|---|
| Protocol tests (Section 7.1) | `.venv/bin/python -m pytest -q tests` | all tests pass | short |
| Numerical check of Theorem 3 (Section 6.6) | `.venv/bin/python experiments/hommac_checks/hommac_checks.py` | `hommac_checks.json` | medium |
| Dating of a single record (Table 5) | `.venv/bin/python experiments/dating/record_classes.py`, then `insurer_alone_dating.py`, then `coalition_dating.py` (same folder) | the three result files | medium |
| Risk model (Section 7.1) | `.venv-riskmodel/bin/python experiments/risk_model/fit_risk_model.py` | `integer_model.json` (Gini 0.495) | medium |
| Parameters and sizes (Section 7.1, Table 7) | `.venv/bin/python experiments/sizes/<script>.py` for `risk_path_sizes`, `simpler_designs_sizes`, `settlement_sizes`, `baseline_params`, `speed_beacon_emission`, `smudging_scale_range` | the files of `experiments/sizes/results/` | short |
| Lattice security (Section 7.1) | `SAGE=<sage> LATTICE_ESTIMATOR=<checkout> bash experiments/lattice_security/run_per_attack.sh`, then `.venv/bin/python experiments/lattice_security/summarize_per_attack.py` | `estimate_summary.json`, minimum 242.6 bits | long |
| Timings, sizes and derived values (Table 7, Section 7.2) | `.venv/bin/python paper_values/derived_values.py` | `paper_values/paper_values.csv` | short |
| New timings on your machine | `bash experiments/timings/setup_envs.sh`, then `bash experiments/timings/run_timings.sh --out <dir>` | timing files of your machine | hardware-dependent |
| RSU speed estimation per crossing (Table 8) | `OMP_NUM_THREADS=1 .venv-speed/bin/python experiments/timings/bench_fdoa_fit.py` | `experiments/timings/results/fdoa_fit.json` | short |
| Comparison with Huang et al. (Table 9) | `bash baselines/huang2023/run.sh` (`--smoke` for a quick check) | `baselines/huang2023/results/` | long |
| Fig. 2 (FDOA principle) | `.venv-speed/bin/python experiments/figures/plot_fdoa_principle.py` | `fig_fdoa_principle.pdf` | short |
| Fig. 3 (detection rates) | `.venv-sim/bin/python speedcheck_sim/tr37885/reports/detection_figure.py --check` | `detection_figure.csv` | short |
| Table 12, urban estimator, Table 6 (matching) | see `speedcheck_sim/README.md` | stored report files | short (stored outputs) to very long (full runs) |

## Speed-check simulation

`speedcheck_sim/` holds the roadside speed-check evaluation: the FDOA geometry and the two estimators (`fdoa/`: the base
estimator in `estimator.py`, the urban estimator in `urban.py`), the simulations on our channel model (`inhouse/`) and
the TR 37.885 pipeline with QuaDRiGa and SUMO (`tr37885/`), with the stored outputs (`results/`). The paper's numbers regenerate in minutes from the stored outputs. Full runs need Octave
8.4.0, QuaDRiGa v2.8.1 patched by `speedcheck_sim/tr37885/quadriga/patch/build_patched_tree.sh` (QuaDRiGa has its own
license and is not included) and eclipse-sumo 1.28.0, and take several days on many cores. Commands and the legend of
the stored data: `speedcheck_sim/README.md`.

## Layout

| Folder | Content |
|---|---|
| `sp2ubi/` | reference implementation: entities, BFV layer, HomMAC, BBS04, opening-key generation, commitments, proofs, speed-verification path, risk model, simulated daily records |
| `models/` | the integer risk model used by the implementation |
| `tests/` | unit and protocol tests |
| `scripts/` | epoch demonstration |
| `data/` | download script of the data set |
| `experiments/risk_model/` | fit of the additive Poisson risk model and its quantization |
| `experiments/hommac_checks/` | numerical checks of the HomMAC and of the verdict channel |
| `experiments/dating/` | record classes and dating of a single record by the insurer and by an insurer and TSP coalition |
| `experiments/sizes/` | object and message sizes, simpler designs, settlement, speed beacons, smudging scale, baseline parameters |
| `experiments/lattice_security/` | lattice-estimator run and the evaluation-key error check |
| `experiments/timings/` | timing scripts of the risk path, the baselines, the TSP throughput and the speed path; stored timings |
| `experiments/figures/` | FDOA principle figure |
| `paper_values/` | derived sizes, channel times, storage and timing values |
| `baselines/huang2023/` | re-implementation of the scheme of Huang et al. (IEEE TVT 2023) and the measured comparison |
| `speedcheck_sim/` | speed-check simulation (FDOA channel models, base and urban estimator, TR 37.885 pipeline, stored results) |

## Reproducibility notes

- Every random experiment whose numbers the paper prints is seeded; the seeds are in the scripts or in the stored
  configuration files. The exceptions are `check_evalkey_sigma.py`, whose key generation draws fresh randomness, and
  the tests, which draw fresh keys (their pass or fail outcome does not depend on the keys).
- The timings are hardware-dependent. The stored timing files in `experiments/timings/results/` were measured on the
  authors' laptop, an Intel Core i7-1195G7 (governor `performance`, idle machine; `machine.txt`), and are the values the
  paper reports. `run_timings.sh` records the CPU, governor and load with every result, and `check_machine.sh` checks the
  machine before a run.
- The data set of So et al. (2021) is not redistributed; `data/fetch_so2021.sh` downloads it.
- Where a regenerated file differs from the stored one, the table above or `speedcheck_sim/README.md`
  states the difference (floating-point digits of the risk-model CSV files, creation dates of the report PDFs, input
  paths and provenance records).

## License

Apache License 2.0 (`LICENSE`). Third-party components and their terms are listed in `NOTICE`: the QuaDRiGa patch in
`speedcheck_sim/` stays under the QuaDRiGa Software License, and the data set stays under the terms of its authors.

## Citation

See `CITATION.cff`.
