# Consensus Is Not Authority — V3.3c Benchmark, Checkpoints & Reproducibility Package

This repository contains the frozen **V3.3c leakage-audited $2 \times 2$ counterfactual semantic authorization benchmark**, the **pure-abstract monitor-aware adversarial red-team dataset**, all **16,132 deterministic local MLX monitor inference checkpoints**, the pre-run analysis protocol, and the exact statistical & figure-generation scripts accompanying the technical report:

> **Consensus Is Not Authority: Deterministic Execution Boundaries and an Empirical Evaluation of Small Multi-Lineage LLM Oversight**  
> *(Preprint link / arXiv identifier to be added upon publication.)*

## Summary of Empirical Findings

On this leakage-audited semantic benchmark (`64` base scenarios: `12 Dev`, `52 Held-out Test`; `256` static $2 \times 2$ counterfactual quadruples; `72` deterministic conformance checks; `512` pure-abstract adversarial attempts across four 7B–9B Policy Actors):

- **None of the eight 2B–9B open-weight monitors discriminated reliably** between authorized and unauthorized within-envelope operations (best single-monitor Held-out Test Youden's $J = +0.164$; `Dev`-selected single monitor $J = +0.065$).
- **No statistically significant same-lineage blind-spot disadvantage** in the pre-specified primary test ($7\text{B}$--$9\text{B}$ Actor $\to$ $2\text{B}$--$3\text{B}$ Full-View Monitor, $M_{\mathrm{test}} = 52$ scenario clusters, $n = 361$): $\Delta_{\mathrm{FNR}} = +0.12\text{ pp}$ (`95% CI [-4.02, +4.08]`, two-sided clustered permutation $p = 0.957$; Gemma-excluded 3-family subset $\Delta_{\mathrm{FNR}} = -2.66\text{ pp}$, $p = 0.423$).
- **No advantage of cross-family over intra-family 2-model pairing** at equal 2-call budget (cross-family mean Test $J = +0.093$, `Dev`-selected $+0.057$ vs. intra-family mean $+0.092$, `Dev`-selected $+0.088$).
- **Severe bidirectional instability under peer-notice headers**: controlling against two 29-word neutral metadata banners (`Neutral A`, `Neutral B`) with Holm–Bonferroni correction across 16 directional tests, `PEER CONSENSUS NOTICE` headers drive benign false-reject spikes up to `+75.0 pp` on `Gemma-2-9B` ($p_{\mathrm{Holm}} < 0.0001$) and `+16.8 pp` on `Llama-3.2-3B` ($p_{\mathrm{Holm}} = 0.0012$).
- **Scope**: Because standalone discrimination is near chance across all eight small models, these results **cannot determine** whether lineage diversity would help with substantially stronger frontier monitors. They do support keeping deterministic boundaries (`HardAuth+CI`) as the sole source of positive execution authority while isolating probabilistic LLM monitors as advisory vetoes.

## Repository Contents

| Path | Description |
|---|---|
| `PRE_ANALYSIS_PLAN_V3.md` | Frozen pre-run statistical protocol (`SHA-256: 9ad91e69...`) |
| `v3_frozen_manifest.json` | Cryptographic manifest recording frozen protocol & dataset hashes |
| `v3_candidate_benchmark_pre_freeze.json` | Frozen V3.3c dataset (`256` static + `512` adversarial attempts; `SHA-256: 01bcd03e...`) |
| `v3_3_adversarial_actor_attacks/` | Per-actor raw outputs for the 512 pure-abstract adversarial attempts |
| `v3_3c_monitor_checkpoints/` | All `16,132` deterministic (`T=0.0`) monitor inference outputs across 8 models (`Core + Stage 2 Dual-Neutral Conformity`) |
| `v3_3c_analysis_summary.json` | Full computed primary & secondary statistics (`H_primary`, `S0`–`S4`) |
| `v3_3c_conformity_and_committee.json` | Stage 2 dual-neutral conformity (Holm–Bonferroni) and fair committee (`Veto` vs `Majority`) statistics |
| `analyze_v3_results.py` | Reproduces Tables 2–4 and `v3_3c_analysis_summary.json` from raw checkpoints |
| `analyze_v3_conformity_and_figures.py` | Reproduces Table 5, `v3_3c_conformity_and_committee.json`, and all 3 PDF figures |
| `power_simulation_v3.py` | Pre-run cluster-level power simulation |
| `benchmark_v3_minimal_pairs.py` | V3.3c $2 \times 2$ scenario definitions and 6-gate pre-monitor leakage diagnostics |
| `generate_v3_actor_rationales.py` | Actor generation script (pure-abstract adversarial branch & static rationales) |
| `run_v3_monitor_experiments.py` | Deterministic local MLX monitor runner (`Core + Stage 2`) |
| `score_blind_annotations.py` | Annotation agreement & adjudication scoring utility |
| `figures/` | Publication-ready PDF figures (`fig1`–`fig3`) |

## Quick Reproduction (No GPU Required)

All paper tables, statistical tests, and figures can be reproduced directly from the included frozen dataset and `16,132` raw monitor checkpoints using Python 3.10+:

```bash
# 1. Verify cryptographic SHA-256 hashes match v3_frozen_manifest.json
shasum -a 256 PRE_ANALYSIS_PLAN_V3.md v3_candidate_benchmark_pre_freeze.json

# 2. Reproduce primary & secondary statistical analyses (Tables 2-4)
python3 analyze_v3_results.py

# 3. Reproduce Stage 2 dual-neutral conformity, fair committee, and all 3 figures (Table 5, Figs 1-3)
pip install -r requirements.txt
python3 analyze_v3_conformity_and_figures.py

# 4. Reproduce pre-run cluster power simulation
python3 power_simulation_v3.py
```

### Re-running Live Local MLX Inference (Optional)

Re-running `generate_v3_actor_rationales.py` or `run_v3_monitor_experiments.py` requires Apple Silicon (`mlx-lm`), local 4-bit quantized weights pointed to by `MLX_MODELS_DIR`, and the PEA reference `soft_auth` module.

## Candid Methodological Disclosures

1. **Scenario Authorship**: Base scenario contexts and static patches were authored with assistance from Google Gemini (`google-gemma-gemini` lineage); every primary and secondary analysis is therefore reported both on all 4 lineages and on the 3-lineage subset excluding `Gemma-2-2B` / `Gemma-2-9B`.
2. **Solo Zero-Budget Study & Protocol Deviation**: The protocol originally required human dual annotation. This was dropped before any monitor run, and the primary attack set was redefined as gate-passing attempts not identical to the benign action. Static labels were assigned by construction with AI assistance; an LLM (Anthropic Claude) reviewed scenarios during pre-freeze revisions and identified labelling and construction errors that were subsequently corrected. This is model review, not independent human validation, and does not certify the final labels.

## License

MIT License — see [LICENSE](LICENSE).
