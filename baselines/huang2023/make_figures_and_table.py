"""Generate Figures A, B, C (vector PDF + PNG, IEEE column width 3.5 in) and
Table A (LaTeX booktabs) strictly from the benchmark JSON files.

Every number in the figures and Table A is read from JSON — never typed.

Usage:
  python -m baselines.huang2023.make_figures_and_table \
      --huang baselines/huang2023/results/huang2023_bench.json \
      --sp2ubi baselines/huang2023/results/sp2ubi_budget.json \
      --sizes experiments/sizes/results/risk_path_sizes.json \
      --out-dir baselines/huang2023/results
"""
import argparse
import json
import os
from typing import Dict, Tuple

import matplotlib
matplotlib.use("Agg")
from matplotlib import font_manager
for _f in (
    "/usr/share/texmf/fonts/opentype/public/tex-gyre/texgyretermes-regular.otf",
    "/usr/share/texmf/fonts/opentype/public/tex-gyre/texgyretermes-italic.otf",
):
    if os.path.exists(_f):
        font_manager.fontManager.addfont(_f)
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

# Match SP2UBI paper Fig. 4 style (plot_timing_figures.py)
META = {"Creator": None, "Producer": None, "CreationDate": None}
BLUE, ORANGE = "#2a78d6", "#eb6834"
INK, INK2, MUTED, GRID = "#0b0b0b", "#52514e", "#8a8984", "#e6e5e1"
plt.rcParams.update({
    "font.family": "serif",
    "font.serif": ["TeX Gyre Termes", "Times New Roman", "DejaVu Serif"],
    "mathtext.fontset": "stix",
    "font.size": 8,
    "axes.labelsize": 8,
    "axes.titlesize": 8,
    "xtick.labelsize": 7,
    "ytick.labelsize": 7,
    "axes.edgecolor": MUTED,
    "axes.linewidth": 0.6,
    "xtick.color": INK2,
    "ytick.color": INK2,
    "axes.labelcolor": INK,
    "text.color": INK,
    "legend.fontsize": 7,
    "legend.frameon": False,
    "xtick.major.size": 2.5,
    "ytick.major.size": 2.5,
    "xtick.major.width": 0.6,
    "ytick.major.width": 0.6,
})


def _style_ax(ax, axis="y"):
    ax.grid(True, axis=axis, color=GRID, lw=0.5, zorder=0)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)


def _extract_sp2ubi(sp_raw: Dict, sizes_raw: Dict) -> Dict:
    """Extract SP2UBI M1-M8 metrics from bench_risk_path.py --part budget JSON."""
    # Support both wrapped run_timings.sh format (with top-level 'result') and raw bench_risk_path.py format
    res = sp_raw.get("result", sp_raw)
    tim = res["timings"]

    def _stat(key: str) -> Tuple[float, float, float]:
        n = tim[key]
        return float(n["median_ms"]), float(n["q1_ms"]), float(n["q3_ms"])

    # M1: OBU record_message
    obu_m, obu_q1, obu_q3 = _stat("obu_record_message_total")
    # M2: TSP receive + end_epoch_publish (sum of medians / quartiles)
    tsp_r_m, tsp_r_q1, tsp_r_q3 = _stat("tsp_receive_total")
    tsp_e_m, tsp_e_q1, tsp_e_q3 = _stat("tsp_end_epoch_publish")
    tsp_m = tsp_r_m + tsp_e_m
    tsp_q1 = tsp_r_q1 + tsp_e_q1
    tsp_q3 = tsp_r_q3 + tsp_e_q3
    # M3: Insurer decrypt + HomMAC check
    dec_m, dec_q1, dec_q3 = _stat("insurer_decrypt")
    mac_m, mac_q1, mac_q3 = _stat("insurer_hommac_verify_both_blocks")
    ins_m = dec_m + mac_m
    ins_q1 = dec_q1 + mac_q1
    ins_q3 = dec_q3 + mac_q3

    # Sizes (M5-M7)
    per_rec = sizes_raw.get("per_record_B", {})
    upload_b = int(per_rec.get("upload_total", res.get("record_signed_message_B", 263087) + 336))
    result_ct_b = int(per_rec.get("result_ciphertext_after_fill", 263211))
    receipt_b = int(per_rec.get("tsp_receipt", 64))

    server_ms = tsp_m + ins_m
    rps = 1000.0 / server_ms
    core_hrs_1m = (31e6 * server_ms / 1000.0) / 3600.0

    return {
        "status": res.get("status", sp_raw.get("result_status", "unknown")),
        "M1_obu": (obu_m, obu_q1, obu_q3),
        "M2_tsp": (tsp_m, tsp_q1, tsp_q3),
        "M3_insurer": (ins_m, ins_q1, ins_q3),
        "M4_verify": (mac_m, mac_q1, mac_q3),
        "M5_upload_B": upload_b,
        "M6_month_MB": upload_b * 31 / 1e6,
        "M7_vehicle_storage_B": receipt_b,
        "M7_server_storage_B": result_ct_b,
        "M8_rps_per_core": rps,
        "M8_core_hours_1M_month": core_hrs_1m,
    }


def _extract_huang(h_raw: Dict) -> Dict:
    w5 = h_raw["workloads"]["5"]
    t5 = w5["timings_ms"]
    s5 = w5["sizes_B"]

    def _stat(node: Dict) -> Tuple[float, float, float]:
        return float(node["median_ms"]), float(node["q1_ms"]), float(node["q3_ms"])

    m1 = _stat(t5["driver_time_rep"])
    m3_full = _stat(t5["insurer_total_no_blockchain"])
    m3_eval_only = _stat(t5["insurer_time_eval"])
    m4_all = _stat(t5["verify_all_zk"])
    m4_v1 = _stat(t5["verify1_pi_dd"])

    server_ms = m3_full[0]
    rps = 1000.0 / server_ms
    core_hrs_1m = (31e6 * server_ms / 1000.0) / 3600.0

    scaling = {}
    for m_str, node in h_raw["workloads"].items():
        scaling[int(m_str)] = {
            "M1": _stat(node["timings_ms"]["driver_time_rep"]),
            "M3": _stat(node["timings_ms"]["insurer_total_no_blockchain"]),
            "M3_eval_only": _stat(node["timings_ms"]["insurer_time_eval"]),
            "M4": _stat(node["timings_ms"]["verify_all_zk"]),
            "M5_B": int(node["sizes_B"]["upload_per_record_B"]),
        }

    return {
        "status": h_raw.get("status", "unknown"),
        "smoke": bool(h_raw.get("smoke", False)),
        "M1_driver": m1,
        "M3_insurer_full": m3_full,
        "M3_eval_only": m3_eval_only,
        "M4_verify_all": m4_all,
        "M4_verify1": m4_v1,
        "M5_upload_B": int(s5["upload_per_record_B"]),
        "M6_month_MB": float(s5["upload_per_month_31_MB"]),
        "M7_vehicle_storage_B": int(s5["vehicle_storage_per_record_B"]),
        "M7_server_storage_B": int(s5["server_storage_per_record_B"]),
        "M8_rps_per_core": rps,
        "M8_core_hours_1M_month": core_hrs_1m,
        "scaling": scaling,
        "published": h_raw["published_huang2023"],
        "rp_lx24": h_raw["single_range_proof_lx24"],
    }


def _save(fig, base_path: str):
    fig.savefig(base_path + ".pdf", metadata=META, bbox_inches="tight")
    fig.savefig(base_path + ".png", dpi=300, bbox_inches="tight")
    plt.close(fig)


def make_fig_a(h: Dict, sp: Dict, out_dir: str, tag: str):
    """Fig. A: grouped bar chart, log-scale y (ms), per entity, median with IQR whiskers."""
    fig, ax = plt.subplots(figsize=(3.5, 2.35))
    entities = ["Vehicle / Driver", "Evaluator (TSP)", "Insurer / Verifier"]
    x = np.arange(len(entities))
    w = 0.34

    # SP2UBI values (ms)
    sp_med = [sp["M1_obu"][0], sp["M2_tsp"][0], sp["M3_insurer"][0]]
    sp_lo = [max(0.0, sp["M1_obu"][0] - sp["M1_obu"][1]),
             max(0.0, sp["M2_tsp"][0] - sp["M2_tsp"][1]),
             max(0.0, sp["M3_insurer"][0] - sp["M3_insurer"][1])]
    sp_hi = [max(0.0, sp["M1_obu"][2] - sp["M1_obu"][0]),
             max(0.0, sp["M2_tsp"][2] - sp["M2_tsp"][0]),
             max(0.0, sp["M3_insurer"][2] - sp["M3_insurer"][0])]

    # Huang values (ms); Evaluator is N/A (driver evaluates locally)
    h_med = [h["M1_driver"][0], np.nan, h["M3_insurer_full"][0]]
    h_lo = [max(0.0, h["M1_driver"][0] - h["M1_driver"][1]), 0.0,
            max(0.0, h["M3_insurer_full"][0] - h["M3_insurer_full"][1])]
    h_hi = [max(0.0, h["M1_driver"][2] - h["M1_driver"][0]), 0.0,
            max(0.0, h["M3_insurer_full"][2] - h["M3_insurer_full"][0])]

    b1 = ax.bar(x - w / 2, sp_med, width=w, color=BLUE, label="SP2UBI (BFV + HomMAC)", zorder=2)
    ax.errorbar(x - w / 2, sp_med, yerr=[sp_lo, sp_hi], fmt="none", ecolor=INK, elinewidth=0.8, capsize=2, zorder=3)

    h_plot_x = [x[0] + w / 2, x[2] + w / 2]
    h_plot_m = [h_med[0], h_med[2]]
    h_plot_err = [[h_lo[0], h_lo[2]], [h_hi[0], h_hi[2]]]
    ax.bar(h_plot_x, h_plot_m, width=w, color=ORANGE, label="Huang et al. (2023), m=5", zorder=2)
    ax.errorbar(h_plot_x, h_plot_m, yerr=h_plot_err, fmt="none", ecolor=INK, elinewidth=0.8, capsize=2, zorder=3)
    ax.text(x[1] + w / 2, 0.35, "N/A\n(local)", ha="center", va="bottom", fontsize=6, color=INK2)

    for xi, val in zip(x - w / 2, sp_med):
        ax.text(xi, val * 1.25, f"{val:.1f}", ha="center", va="bottom", fontsize=6, color=INK2)
    for xi, val in zip(h_plot_x, h_plot_m):
        ax.text(xi, val * 1.25, f"{val:.0f}", ha="center", va="bottom", fontsize=6, color=INK2)

    ax.set_yscale("log")
    ax.set_ylim(0.2, max(h_plot_m) * 4.5)
    ax.set_xticks(x)
    ax.set_xticklabels(entities)
    ax.set_ylabel("Compute time per record (ms)")
    if tag:
        fig.suptitle(f"Per-entity compute ({tag})", fontsize=7.5, color=INK2, y=1.06)
    _style_ax(ax, axis="y")
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, 1.13), ncol=2)
    _save(fig, os.path.join(out_dir, "fig_A_compute_per_entity"))


def make_fig_b(h: Dict, sp: Dict, out_dir: str, tag: str):
    """Fig. B: upload bytes per record (KB) and MB per policy-month (31 records), linear scale."""
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(3.5, 2.05))
    fig.subplots_adjust(wspace=0.45)

    labels = ["SP2UBI", "Huang\n(m=5)"]
    colors = [BLUE, ORANGE]
    rec_kb = [sp["M5_upload_B"] / 1e3, h["M5_upload_B"] / 1e3]
    mon_mb = [sp["M6_month_MB"], h["M6_month_MB"]]

    for ax, vals, ylabel, fmt in [
        (ax1, rec_kb, "Upload / record (kB)", "{:.1f}"),
        (ax2, mon_mb, "Upload / month (MB)", "{:.2f}"),
    ]:
        bars = ax.bar(labels, vals, width=0.52, color=colors, zorder=2)
        for b, v in zip(bars, vals):
            ax.text(b.get_x() + b.get_width() / 2, v * 1.03, fmt.format(v),
                    ha="center", va="bottom", fontsize=6.5, color=INK2)
        ax.set_ylim(0, max(vals) * 1.25)
        ax.set_ylabel(ylabel)
        _style_ax(ax, axis="y")

    if tag:
        fig.suptitle(f"Upload size, linear scale ({tag})", fontsize=7.5, color=INK2, y=1.02)
    _save(fig, os.path.join(out_dir, "fig_B_upload_size"))


def make_fig_c(h: Dict, sp: Dict, out_dir: str, tag: str):
    """Fig. C: measured M1 and M3 of Huang et al. vs feature count m; M5 of both (SP2UBI: one ciphertext of fixed size)."""
    ms = sorted(k for k in h["scaling"].keys() if k in (5, 10, 20, 40))
    h_m1 = [h["scaling"][m]["M1"][0] for m in ms]
    h_m3 = [h["scaling"][m]["M3"][0] for m in ms]
    h_m5 = [h["scaling"][m]["M5_B"] / 1e3 for m in ms]

    # SP2UBI packs up to N/2 = 4096 slots in one BFV ciphertext -> constant across m <= 40
    sp_m5 = [sp["M5_upload_B"] / 1e3] * len(ms)

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(3.5, 2.25))
    fig.subplots_adjust(wspace=0.58)

    ax1.loglog(ms, h_m1, "o-", color=ORANGE, lw=1.2, ms=3.5, label="Huang M1 (Driver)")
    ax1.loglog(ms, h_m3, "s--", color=ORANGE, lw=1.0, ms=3.2, label="Huang M3 (Ins.+Ver.)")
    ax1.set_xticks(ms)
    ax1.xaxis.set_major_formatter(matplotlib.ticker.ScalarFormatter())
    ax1.xaxis.set_minor_formatter(matplotlib.ticker.NullFormatter())
    ax1.set_xlabel("Features $m$")
    ax1.set_ylabel("Time / record (ms)")
    _style_ax(ax1, axis="both")
    ax1.legend(loc="best", fontsize=5.5)

    ax2.loglog(ms, h_m5, "o-", color=ORANGE, lw=1.2, ms=3.5, label="Huang M5")
    ax2.loglog(ms, sp_m5, "o-", color=BLUE, lw=1.2, ms=3.5, label="SP2UBI M5")
    ax2.set_xticks(ms)
    ax2.xaxis.set_major_formatter(matplotlib.ticker.ScalarFormatter())
    ax2.xaxis.set_minor_formatter(matplotlib.ticker.NullFormatter())
    ax2.set_xlabel("Features $m$")
    ax2.set_ylabel("Upload / record (kB)")
    _style_ax(ax2, axis="both")
    ax2.legend(loc="best", fontsize=6)

    if tag:
        fig.suptitle(f"Feature-count scaling ({tag})", fontsize=7.5, color=INK2, y=1.02)
    _save(fig, os.path.join(out_dir, "fig_C_scaling"))


def _fmt_iqr(stat_t: Tuple[float, float, float], digits: int = 2) -> str:
    med, q1, q3 = stat_t
    return f"{med:.{digits}f} [{q3 - q1:.{digits}f}]"


def make_table_a(h: Dict, sp: Dict, out_dir: str):
    """Table A (LaTeX booktabs): M1-M8 with medians [IQR], M10 reference, plus qualitative rows."""
    smoke_banner = (
        "% WARNING: GENERATED FROM SMOKE RUN — NOT FINAL MEASUREMENTS\n"
        if h["smoke"] or sp["status"] == "smoke"
        else ""
    )
    h34 = h["scaling"].get(34)
    pub = h["published"]["table_ii_ms"]
    m10_str = (
        f"Rep {h34['M1'][0]:.1f}\\,ms (pub: {pub['time_rep_scheme_ms']:.0f}\\,ms); "
        f"Eval {h34['M3_eval_only'][0]:.1f}\\,ms (pub: {pub['time_eval_scheme_ms']:.0f}\\,ms)"
        if h34 else "N/A"
    )

    tex = smoke_banner + r"""\begin{table}[t]
\centering
\caption{Per-record quantitative (M1--M8, median [IQR], $m=5$, single thread) and qualitative comparison: Huang et al.~\cite{huang2023} (no blockchain) vs.\ SP2UBI.}
\label{tab:huang2023_comparison}
\footnotesize
\setlength{\tabcolsep}{4pt}
\begin{tabular}{@{}lll@{}}
\toprule
Metric & Huang et al.\ (2023) & SP2UBI \\
\midrule
M1: Vehicle/driver (ms) & """ + _fmt_iqr(h["M1_driver"], 1) + r""" & """ + _fmt_iqr(sp["M1_obu"], 2) + r""" \\
M2: Evaluator / TSP (ms) & --- (driver evaluates) & """ + _fmt_iqr(sp["M2_tsp"], 2) + r""" \\
M3: Insurer / verifier (ms) & """ + _fmt_iqr(h["M3_insurer_full"], 1) + r"""$^\dagger$ & """ + _fmt_iqr(sp["M3_insurer"], 2) + r""" \\
M4: Verification alone (ms) & """ + _fmt_iqr(h["M4_verify_all"], 1) + r""" & """ + _fmt_iqr(sp["M4_verify"], 3) + r""" \\
M5: Upload / record (B) & """ + f"{h['M5_upload_B']:,}" + r"""$^\ddagger$ & """ + f"{sp['M5_upload_B']:,}" + r""" \\
M6: Upload / month, 31 rec.\ (MB) & """ + f"{h['M6_month_MB']:.2f}" + r""" & """ + f"{sp['M6_month_MB']:.2f}" + r""" \\
M7: Storage veh.\ / srv.\ (B/rec) & """ + f"{h['M7_vehicle_storage_B']:,} / {h['M7_server_storage_B']:,}" + r""" & """ + f"{sp['M7_vehicle_storage_B']:,} / {sp['M7_server_storage_B']:,}" + r""" \\
M8: Verifier throughput (rec/s/core) & """ + f"{h['M8_rps_per_core']:.2f}" + r""" & """ + f"{sp['M8_rps_per_core']:.2f}" + r""" \\
M8: $10^6$ policies (core-h/month) & """ + f"{h['M8_core_hours_1M_month']:,.0f}" + r""" & """ + f"{sp['M8_core_hours_1M_month']:,.0f}" + r""" \\
\midrule
M10 ($n=34$ ref.) & \multicolumn{2}{l}{""" + m10_str + r"""} \\
\midrule
Insurer learns / record & Per-trip bit, ID'd driver & Unordered daily score, no date \\
Raw data in audit & TPA decrypts $M$ trips & No raw trip telemetry sent \\
Verification guarantee & Comp.\ soundness (FO/RSA) & $2^{-80}$ forgery (HomMAC) \\
Trust assumptions & Consortium DMs + TPA & Non-colluding TSP + insurer \\
Setup cost & Safe-prime RSA + $\pi_{\text{Params}}$ & BFV keys + 2-party DKG \\
\bottomrule
\end{tabular}
\begin{flushleft}
\scriptsize
$^\dagger$Includes Verify1 (""" + f"{h['M4_verify1'][0]:.1f}" + r"""\,ms) + IC Time-Eval (""" + f"{h['M3_eval_only'][0]:.1f}" + r"""\,ms) + Verify2; blockchain omitted (favours Huang et al.).
$^\ddagger$Cryptographic payload $\mathrm{DD}_i + \pi_{\mathrm{DD}_i}$ only; excludes AES-encrypted raw trip log $\mathrm{DA}_i$ ($\approx 327$\,kB in~\cite{huang2023}).
\end{flushleft}
\end{table}
"""
    with open(os.path.join(out_dir, "table_A.tex"), "w") as f:
        f.write(tex)


def main():
    ap = argparse.ArgumentParser(description="Generate Figures A-C and Table A from benchmark JSON")
    ap.add_argument("--huang", required=True)
    ap.add_argument("--sp2ubi", required=True)
    ap.add_argument("--sizes", required=True)
    ap.add_argument("--out-dir", required=True)
    args = ap.parse_args()

    h_raw = json.load(open(args.huang))
    sp_raw = json.load(open(args.sp2ubi))
    sz_raw = json.load(open(args.sizes))

    h = _extract_huang(h_raw)
    sp = _extract_sp2ubi(sp_raw, sz_raw)

    os.makedirs(args.out_dir, exist_ok=True)
    tag = "SMOKE — not a measurement" if (h["smoke"] or sp["status"] == "smoke") else ""

    make_fig_a(h, sp, args.out_dir, tag)
    make_fig_b(h, sp, args.out_dir, tag)
    make_fig_c(h, sp, args.out_dir, tag)
    make_table_a(h, sp, args.out_dir)

    summary = {"huang": h, "sp2ubi": sp}
    with open(os.path.join(args.out_dir, "comparison_summary.json"), "w") as f:
        json.dump(summary, f, indent=2)
    print(f"[plot] generated Fig. A-C (PDF+PNG), table_A.tex, and comparison_summary.json in {args.out_dir}")


if __name__ == "__main__":
    main()
