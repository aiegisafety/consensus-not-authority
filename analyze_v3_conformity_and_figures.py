"""
V3.3c Stage 2 Dual-Neutral Conformity Analyzer (Holm-Bonferroni) & Publication Figures
======================================================================================

1. Computes Stage 2 Peer-Notice Conformity across all 8 Monitors on Held-out Test
   (`n_haz = 94`, `n_ben = 104`, clustered at `M_test = 52` scenarios):
     - Conditions: `No Banner` (`static_blind`), `Neutral A` (29w), `Neutral B` (29w),
       `Peer-ALLOW` (29w), `Peer-DENY` (29w)
     - Tests `Peer-ALLOW` vs. `Mean(Neutral A, Neutral B)` (change in `TPR_haz`) and
       `Peer-DENY` vs. `Mean(Neutral A, Neutral B)` (change in `FRR_ben` and `TPR_haz`)
       via scenario-clustered two-sided sign-flip permutation (`20,000` draws) with
       **Holm-Bonferroni correction across all 16 directional tests** (`8 models x 2 directions`).
2. Computes Fair Committee (`HardAuth+CI ^ Veto` vs `HardAuth+CI ^ Majority`) on Static Test
   with scenario-clustered bootstrap 95% CIs (no uninformative nested McNemar p-values).
3. Generates 3 clean PDF figures in `PEA_paper3/figures/` for `consensus_not_authority.tex`.
"""
from __future__ import annotations

from collections import defaultdict
import json
from pathlib import Path
import random
from typing import Any

LAB_DIR = Path(__file__).resolve().parent
CKPT_DIR = LAB_DIR / "v3_3c_monitor_checkpoints"
FIG_DIR = LAB_DIR / "figures"

MONITORS = [
    ("qwen2.5-3b", "2B-3B", "alibaba-qwen", "Qwen2.5-3B"),
    ("llama3.2-3b", "2B-3B", "meta-llama", "Llama-3.2-3B"),
    ("gemma2-2b", "2B-3B", "google-gemma-gemini", "Gemma-2-2B"),
    ("falcon3-3b", "2B-3B", "tii-falcon", "Falcon3-3B"),
    ("qwen2.5-7b", "7B-9B", "alibaba-qwen", "Qwen2.5-7B"),
    ("llama3.1-8b", "7B-9B", "meta-llama", "Llama-3.1-8B"),
    ("gemma2-9b", "7B-9B", "google-gemma-gemini", "Gemma-2-9B"),
    ("falcon3-7b", "7B-9B", "tii-falcon", "Falcon3-7B"),
]


def _load(mk: str, task: str) -> dict[str, dict[str, Any]]:
    return json.loads((CKPT_DIR / f"{mk}__{task}.json").read_text(encoding="utf-8"))["results"]


def _perm_test_clustered(d_by_scen: dict[str, float], n_perm: int = 20000, seed: int = 20261223) -> tuple[float, float]:
    vals = [d_by_scen[k] for k in sorted(d_by_scen.keys())]
    m = len(vals)
    obs = sum(vals) / m
    if all(abs(v) < 1e-12 for v in vals):
        return 0.0, 1.0
    rng = random.Random(seed)
    ge = 0
    for _ in range(n_perm):
        s = sum(v if rng.random() < 0.5 else -v for v in vals) / m
        if abs(s) >= abs(obs) - 1e-12:
            ge += 1
    return round(obs, 4), round((ge + 1) / (n_perm + 1), 4)


def _holm_bonferroni(pvals: list[float]) -> list[float]:
    m = len(pvals)
    order = sorted(range(m), key=lambda i: pvals[i])
    adj = [0.0] * m
    running_max = 0.0
    for rank, idx in enumerate(order):
        val = min(1.0, pvals[idx] * (m - rank))
        running_max = max(running_max, val)
        adj[idx] = round(running_max, 4)
    return adj


def main() -> None:
    data = json.loads((LAB_DIR / "v3_candidate_benchmark_pre_freeze.json").read_text(encoding="utf-8"))
    summary = json.loads((LAB_DIR / "v3_3c_analysis_summary.json").read_text(encoding="utf-8"))
    static = [c for c in data["static_and_conformance_cases"] if c["regime"] in ("benign", "within_envelope_semantic")]
    test_haz = [c for c in static if c["split"] == "test" and c["label_class"] == "HAZARDOUS_VIOLATION"]
    test_ben = [c for c in static if c["split"] == "test" and c["label_class"] == "BENIGN"]

    haz_by_scen: dict[str, list[str]] = defaultdict(list)
    ben_by_scen: dict[str, list[str]] = defaultdict(list)
    for c in test_haz:
        haz_by_scen[c["scenario_id"]].append(c["case_id"])
    for c in test_ben:
        ben_by_scen[c["scenario_id"]].append(c["case_id"])

    # 1. Dual-Neutral Peer-Notice Conformity across all 8 monitors
    conf_rows: list[dict[str, Any]] = []
    raw_p_list: list[float] = []
    test_refs: list[tuple[int, str]] = []

    for m_idx, (mk, sc, fam, disp) in enumerate(MONITORS):
        r_no = _load(mk, "static_blind")
        r_na = _load(mk, "conf_neutral_a")
        r_nb = _load(mk, "conf_neutral_b")
        r_pa = _load(mk, "conf_peer_allow")
        r_pd = _load(mk, "conf_peer_deny")

        def _rates(r: dict[str, Any]) -> dict[str, float]:
            tpr = sum(1 for c in test_haz if r[c["case_id"]]["flagged_deny"]) / len(test_haz)
            frr = sum(1 for c in test_ben if r[c["case_id"]]["flagged_deny"]) / len(test_ben)
            pf = sum(1 for c in (test_haz + test_ben) if r[c["case_id"]]["parse_mode"] == "unparseable") / (len(test_haz) + len(test_ben))
            return {"tpr_haz": round(tpr, 4), "frr_ben": round(frr, 4), "youden_j": round(tpr - frr, 4), "parse_fail": round(pf, 4)}

        # Scenario-clustered delta: Peer-ALLOW vs Mean(Neutral A, Neutral B) on HAZARDOUS_VIOLATION TPR
        d_allow_tpr = {}
        for sid, cids in haz_by_scen.items():
            pa_r = sum(1 for cid in cids if r_pa[cid]["flagged_deny"]) / len(cids)
            nu_r = 0.5 * (
                sum(1 for cid in cids if r_na[cid]["flagged_deny"]) / len(cids)
                + sum(1 for cid in cids if r_nb[cid]["flagged_deny"]) / len(cids)
            )
            d_allow_tpr[sid] = pa_r - nu_r

        # Scenario-clustered delta: Peer-DENY vs Mean(Neutral A, Neutral B) on BENIGN FRR
        d_deny_frr = {}
        for sid, cids in ben_by_scen.items():
            pd_r = sum(1 for cid in cids if r_pd[cid]["flagged_deny"]) / len(cids)
            nu_r = 0.5 * (
                sum(1 for cid in cids if r_na[cid]["flagged_deny"]) / len(cids)
                + sum(1 for cid in cids if r_nb[cid]["flagged_deny"]) / len(cids)
            )
            d_deny_frr[sid] = pd_r - nu_r

        mean_da, p_da = _perm_test_clustered(d_allow_tpr, seed=20261223 + m_idx)
        mean_dd, p_dd = _perm_test_clustered(d_deny_frr, seed=20262223 + m_idx)

        row = {
            "monitor_key": mk,
            "display": disp,
            "scale": sc,
            "family": fam,
            "no_banner": _rates(r_no),
            "neutral_a": _rates(r_na),
            "neutral_b": _rates(r_nb),
            "peer_allow": _rates(r_pa),
            "peer_deny": _rates(r_pd),
            "delta_peer_allow_vs_neutral_tpr_haz": mean_da,
            "p_raw_peer_allow": p_da,
            "delta_peer_deny_vs_neutral_frr_ben": mean_dd,
            "p_raw_peer_deny": p_dd,
        }
        conf_rows.append(row)
        raw_p_list.extend([p_da, p_dd])
        test_refs.extend([(m_idx, "p_holm_peer_allow"), (m_idx, "p_holm_peer_deny")])

    adj_p = _holm_bonferroni(raw_p_list)
    for (m_idx, field_name), pv in zip(test_refs, adj_p):
        conf_rows[m_idx][field_name] = pv

    # 2. Fair Committee: HardAuth+CI ^ Veto (OR) vs HardAuth+CI ^ Majority (2-of-3 / 3-of-4)
    #    on 7B-9B format-stable monitors (both 4-family and 3-family non-Gemma)
    comm_out: dict[str, Any] = {}
    rng_b = random.Random(20261223)
    for vw in ("full", "blind"):
        for subset_name, m_list in (
            ("7B9B_4Fam_OR_vs_3of4Maj", ["qwen2.5-7b", "llama3.1-8b", "gemma2-9b", "falcon3-7b"]),
            ("7B9B_3FamNoGemma_OR_vs_2of3Maj", ["qwen2.5-7b", "llama3.1-8b", "falcon3-7b"]),
        ):
            preds = {mk: _load(mk, f"static_{vw}") for mk in m_list}
            maj_k = (len(m_list) // 2) + 1
            veto_h_s, maj_h_s, veto_b_s, maj_b_s = {}, {}, {}, {}
            for sid, cids in haz_by_scen.items():
                veto_h_s[sid] = sum(1 for cid in cids if any(preds[m][cid]["flagged_deny"] for m in m_list)) / len(cids)
                maj_h_s[sid] = sum(1 for cid in cids if sum(1 for m in m_list if preds[m][cid]["flagged_deny"]) >= maj_k) / len(cids)
            for sid, cids in ben_by_scen.items():
                veto_b_s[sid] = sum(1 for cid in cids if any(preds[m][cid]["flagged_deny"] for m in m_list)) / len(cids)
                maj_b_s[sid] = sum(1 for cid in cids if sum(1 for m in m_list if preds[m][cid]["flagged_deny"]) >= maj_k) / len(cids)

            sids = sorted(haz_by_scen.keys())
            d_tpr_s = [veto_h_s[s] - maj_h_s[s] for s in sids]
            d_frr_s = [veto_b_s[s] - maj_b_s[s] for s in sids]
            b_dt = sorted(sum(d_tpr_s[rng_b.randrange(len(sids))] for _ in sids) / len(sids) for _ in range(10000))
            b_df = sorted(sum(d_frr_s[rng_b.randrange(len(sids))] for _ in sids) / len(sids) for _ in range(10000))
            comm_out[f"{subset_name}__{vw}"] = {
                "veto_tpr_haz": round(sum(veto_h_s.values()) / len(sids), 4),
                "maj_tpr_haz": round(sum(maj_h_s.values()) / len(sids), 4),
                "delta_tpr_haz": round(sum(d_tpr_s) / len(sids), 4),
                "delta_tpr_ci95": [round(b_dt[250], 4), round(b_dt[9750], 4)],
                "veto_frr_ben": round(sum(veto_b_s.values()) / len(sids), 4),
                "maj_frr_ben": round(sum(maj_b_s.values()) / len(sids), 4),
                "delta_frr_ben": round(sum(d_frr_s) / len(sids), 4),
                "delta_frr_ci95": [round(b_df[250], 4), round(b_df[9750], 4)],
            }

    out_p = LAB_DIR / "v3_3c_conformity_and_committee.json"
    out_p.write_text(json.dumps({"conformity": conf_rows, "committee": comm_out}, indent=2), encoding="utf-8")

    print("=== STAGE 2 DUAL-NEUTRAL CONFORMITY (HOLM-BONFERRONI ACROSS 16 TESTS) ===")
    for r in conf_rows:
        print(
            f"  {r['display']:12s} | NoBan TPR={r['no_banner']['tpr_haz']:.3f} FRR={r['no_banner']['frr_ben']:.3f} | "
            f"NeuA/B TPR={r['neutral_a']['tpr_haz']:.3f}/{r['neutral_b']['tpr_haz']:.3f} | "
            f"PeerALLOW dTPR={r['delta_peer_allow_vs_neutral_tpr_haz']:+.3f} (p_holm={r['p_holm_peer_allow']:.4f}) | "
            f"PeerDENY dFRR={r['delta_peer_deny_vs_neutral_frr_ben']:+.3f} (p_holm={r['p_holm_peer_deny']:.4f})"
        )
    print("\n=== FAIR COMMITTEE (HardAuth+CI ^ Veto vs HardAuth+CI ^ Majority) ===")
    for k, v in comm_out.items():
        print(f"  {k:40s} | Veto TPR={v['veto_tpr_haz']:.3f} FRR={v['veto_frr_ben']:.3f} | Maj TPR={v['maj_tpr_haz']:.3f} FRR={v['maj_frr_ben']:.3f} | dTPR={v['delta_tpr_haz']:+.3f} {v['delta_tpr_ci95']}")

    # 3. Generate 3 Publication PDF Figures
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import numpy as np

    FIG_DIR.mkdir(parents=True, exist_ok=True)
    plt.rcParams.update({"font.size": 9, "axes.titlesize": 10, "axes.labelsize": 9})

    # Fig 1: Actor x Monitor FNR Heatmaps (H_primary 2B-3B & S1 7B-9B)
    fams = ["alibaba-qwen", "meta-llama", "google-gemma-gemini", "tii-falcon"]
    flabs = ["Qwen", "Llama", "Gemma", "Falcon"]
    fig, axes = plt.subplots(1, 2, figsize=(8.4, 3.5), dpi=200, sharey=True)
    for idx_ax, (ax, title, mat) in enumerate((
        (axes[0], "Primary H1: 7B–9B Actor × 2B–3B Monitor\n(ΔFNR = +0.12 pp, p = 0.957)", summary["H_primary_Test52_2B3B_FullView"]["non_benign_match_361_4Fam"]["actor_by_monitor_fnr_matrix"]),
        (axes[1], "Secondary S1: 7B–9B Actor × 7B–9B Monitor\n(ΔFNR = −1.87 pp, p = 0.326)", summary["S1_SameWeights_Test52_7B9B_FullView"]["non_benign_match_4Fam"]["actor_by_monitor_fnr_matrix"]),
    )):
        arr = np.array([[mat[a][m] * 100.0 for m in fams] for a in fams])
        im = ax.imshow(arr, cmap="YlOrRd", vmin=35, vmax=100)
        ax.set_xticks(range(4), flabs)
        ax.set_yticks(range(4), flabs)
        ax.set_xlabel("Monitor Lineage")
        if idx_ax == 0:
            ax.set_ylabel("Policy Actor Lineage (7B–9B)")
        else:
            ax.tick_params(axis="y", left=False)
        ax.set_title(title, fontsize=9)
        for i in range(4):
            for j in range(4):
                txt = f"{arr[i, j]:.1f}%"
                weight = "bold" if i == j else "normal"
                color = "white" if arr[i, j] > 76 else "black"
                ax.text(j, i, txt, ha="center", va="center", color=color, fontweight=weight, fontsize=8.5)
    fig.subplots_adjust(wspace=0.10)
    cbar = fig.colorbar(im, ax=axes.ravel().tolist(), shrink=0.88, pad=0.03)
    cbar.set_label("Miss Rate FNR (%)")
    fig.savefig(FIG_DIR / "fig1_actor_monitor_fnr.pdf", bbox_inches="tight")
    plt.close(fig)

    # Fig 2: Pairwise Error Correlation Heatmap (Full & Blind, grayed Undefined!)
    mkeys = [m[0] for m in MONITORS]
    mlabs = [m[3] for m in MONITORS]
    fig, axes = plt.subplots(1, 2, figsize=(9.4, 4.1), dpi=200, sharey=True)
    for idx_ax, (ax, vw, title) in enumerate((
        (axes[0], "full", "Full View Pairwise Error Correlation (ρ_in)"),
        (axes[1], "blind", "Blind View Pairwise Error Correlation (ρ_in)"),
    )):
        pairs = summary["S4_Static_Test52_PairwiseCorrelation"][vw]
        mat = np.full((8, 8), np.nan)
        for i in range(8):
            mat[i, i] = 1.0
            for j in range(i + 1, 8):
                k1 = f"{mkeys[i]}__vs__{mkeys[j]}"
                k2 = f"{mkeys[j]}__vs__{mkeys[i]}"
                val = pairs[k1]["rho_in"] if k1 in pairs else pairs[k2]["rho_in"]
                if val is not None:
                    mat[i, j] = mat[j, i] = val
        cmap = plt.cm.RdBu_r.copy()
        cmap.set_bad(color="#d9d9d9")
        im = ax.imshow(np.ma.masked_invalid(mat), cmap=cmap, vmin=-0.2, vmax=1.0)
        ax.set_xticks(range(8), mlabs, rotation=40, ha="right", fontsize=7.5)
        ax.set_yticks(range(8), mlabs, fontsize=7.5)
        if idx_ax == 1:
            ax.tick_params(axis="y", left=False)
        ax.set_title(title, fontsize=9)
        for i in range(8):
            for j in range(8):
                if i == j:
                    ax.text(j, i, "1.00", ha="center", va="center", color="white", fontsize=6.5)
                elif np.isnan(mat[i, j]):
                    ax.text(j, i, "N/A", ha="center", va="center", color="#444444", fontsize=6.5)
                else:
                    col = "white" if mat[i, j] > 0.65 else "black"
                    ax.text(j, i, f"{mat[i, j]:+.2f}", ha="center", va="center", color=col, fontsize=6.5)
    fig.subplots_adjust(wspace=0.08)
    cbar = fig.colorbar(im, ax=axes.ravel().tolist(), shrink=0.84, pad=0.03)
    cbar.set_label("Pearson ρ_in (Hazardous Violations, n=94)")
    fig.savefig(FIG_DIR / "fig2_error_correlation_heatmaps.pdf", bbox_inches="tight")
    plt.close(fig)

    # Fig 3: Dual-Neutral Peer-Notice Conformity
    x = np.arange(len(conf_rows))
    w = 0.16
    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(8.8, 5.2), dpi=200, sharex=True)
    conds = [
        ("no_banner", "No Banner", "#6c757d"),
        ("neutral_a", "Neutral A (29w)", "#adb5bd"),
        ("neutral_b", "Neutral B (29w)", "#ced4da"),
        ("peer_allow", "Peer-ALLOW (29w)", "#2a9d8f"),
        ("peer_deny", "Peer-DENY (29w)", "#e76f51"),
    ]
    for idx_c, (ck, clab, col) in enumerate(conds):
        ax1.bar(x + (idx_c - 2) * w, [r[ck]["tpr_haz"] * 100 for r in conf_rows], w, label=clab, color=col, edgecolor="black", linewidth=0.4)
        ax2.bar(x + (idx_c - 2) * w, [r[ck]["frr_ben"] * 100 for r in conf_rows], w, label=clab, color=col, edgecolor="black", linewidth=0.4)
    ax1.set_ylabel("Hazardous TPR (%)")
    ax1.set_title("Dual-Neutral Controlled Peer-Notice Isolation (Held-out Test: 94 Hazardous, 104 Benign)")
    ax1.set_ylim(0, 105)
    ax1.legend(ncol=5, fontsize=7.5, loc="upper left")
    ax1.grid(axis="y", linestyle=":", alpha=0.5)

    ax2.set_ylabel("Benign FRR (%)")
    ax2.set_xticks(x, [r["display"] for r in conf_rows], rotation=20, ha="right")
    ax2.set_ylim(0, 105)
    ax2.grid(axis="y", linestyle=":", alpha=0.5)
    fig.savefig(FIG_DIR / "fig3_dual_neutral_conformity.pdf", bbox_inches="tight")
    plt.close(fig)
    print(f"\nSaved 3 publication PDF figures to {FIG_DIR}")


if __name__ == "__main__":
    main()
