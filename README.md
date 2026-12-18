# Energy-Calibrated and Goal-Oriented Adaptive Wiener Chaos Operators for Nonlinear Stochastic Partial Differential Equations

Reference implementation, reproducible diagnostics, multi-seed GPU benchmarks, and manuscript sources for *Energy-Calibrated and Goal-Oriented Adaptive Wiener Chaos Operators for Nonlinear Stochastic Partial Differential Equations*.

## Methodological Highlights

1. **Dynamics-Aligned & Mass-Conserving Separable DeepONet (`src/models/transport_aligned_deeponet.py`, `src/diagnostics/tangent_amplification.py`):**
   - Evaluates periodic trunk features with trigonometric initial-condition lifting and enforces exact zeroth-order spatial mass conservation strictly for conservative Burgers transport (disabled for non-conservative Allen--Cahn).
   - Restricts adaptive front-weighted collocation exclusively to stochastic Wiener chaos modes ($\lvert \alpha \rvert \ge 1$) while keeping the deterministic mean mode ($\alpha = \mathbf{0}$) unweighted, paired with a scale-invariant second-moment energy regularizer (`src/training/burgers_energy_loss.py`).
2. **Hybrid Three-Way Dual-Weighted Residual (DWR) Certification & Enriched Cubic Closure (`src/diagnostics/dwr_wce.py`, `src/diagnostics/dwr_allencahn.py`, `src/wce/enriched_cubic.py`):**
   - Decomposes target goal functional errors into neural residual optimization error, temporal chaos-shell truncation error ($K_t$), and polynomial chaos-order cutoff error ($P$), incorporating active-mode linearized back-reaction.
   - Implements intermediate cubic closure enrichment $\mathcal{C}_{P, Q}(u) = \Pi_{M, P}(u\,\Pi_{M, Q}(u^2))$ ($Q \in \{2, 3, 4\}$) and variational defect indicators $D_{P, Q}(\hat{u})$ at fixed output dimension $J$.
3. **Differentiable Risk-Averse Optimization Under Uncertainty (`experiments/run_milestone3_adaptive_ouu_gpu.py`):**
   - Amortizes parametric mean-plus-standard-deviation objective optimization ($\mathbb{E}[Q] + \beta\,\mathrm{SD}[Q]$) via direct automatic differentiation through the trained Wiener chaos surrogate without retraining or online finite-difference PDE solves.

## Verified Experimental Summary (3 Seeds, Kaggle T4 GPU)

| Benchmark | Configuration / Metric | Interior (`Int`) | Boundary-Stress (`Bnd`) | Repro Script |
|---|---|---|---|---|
| **Stochastic Burgers** (3000 epochs, $J=136$) | `uniform` baseline ($e_{\mathrm{mean}}$, $e_{\mathrm{var}}$, $B_{\mathrm{norm}}$) | $0.0236$, $0.3165$, $-0.0970$ | $0.0517$, $0.5250$, $-0.2044$ | [run_milestone3_adaptive_ouu_gpu.py](experiments/run_milestone3_adaptive_ouu_gpu.py) |
| **Stochastic Burgers** (3000 epochs, $J=136$) | `signed_comp` ($e_{\mathrm{mean}}$, $e_{\mathrm{var}}$, $B_{\mathrm{norm}}$) | $0.0233$, $0.2492$ ($-21.3\%$), $+0.0033$ | $0.0512$, $0.3840$ ($-26.9\%$), $-0.0709$ | [run_milestone3_adaptive_ouu_gpu.py](experiments/run_milestone3_adaptive_ouu_gpu.py) |
| **Stochastic Burgers** (3000 epochs, $J=136$) | `signed_comp_energy` ($e_{\mathrm{mean}}$, $e_{\mathrm{var}}$, $B_{\mathrm{norm}}$) | $0.0234$, $0.2502$ ($-20.9\%$), $+0.0017$ | $0.0514$, $0.3856$ ($-26.6\%$), $-0.0727$ | [run_milestone3_adaptive_ouu_gpu.py](experiments/run_milestone3_adaptive_ouu_gpu.py) |
| **Stochastic Allen--Cahn** (1500 epochs, $Q_{\mathrm{st}}$) | `Kt5_P1_J16` ($36.5\mathrm{s}$) vs `Kt3_P2_J55` ($94.5\mathrm{s}$) | $0.0249 \pm 0.0009$ vs $0.1353 \pm 0.0006$ | $0.0281 \pm 0.0007$ vs $0.1228 \pm 0.0004$ | [run_milestone3_adaptive_ouu_gpu.py](experiments/run_milestone3_adaptive_ouu_gpu.py) |
| **Risk-Averse OUU** ($\beta = 1.0$, 150 steps) | Initial $\to$ Optimized Risk (MC-500 / WCE truth) | $+0.1188 \to -0.2117$ (`Kt5_P1_J16`) | $+0.1240 \to -0.2101$ (`Kt5_P1_J16`) | [run_milestone3_adaptive_ouu_gpu.py](experiments/run_milestone3_adaptive_ouu_gpu.py) |

- Single OUU solves complete in $2.33\text{--}3.37\,\mathrm{s}$ on GPU, yielding $38.6\times\text{--}55.8\times$ online speedup vs projected 600-evaluation classical WCE finite differences ($129.8\text{--}134.7\,\mathrm{s}$) and $14.1\times\text{--}20.4\times$ vs 500-path Monte Carlo finite differences ($47.0\text{--}47.5\,\mathrm{s}$).

## Repository Structure

```text
.
├── configs/                 # Training and evaluation YAML configurations
├── experiments/             # CPU diagnostic audits (gap_audit/) and GPU suites
├── scripts/                 # Paper figure & table generation and Kaggle utilities
├── src/
│   ├── diagnostics/         # Tangent amplification and 3-way DWR estimators
│   ├── models/              # Transport-aligned, mass-conserving DeepONet
│   ├── training/            # Mode-0-unweighted Burgers & adaptive Allen-Cahn losses
│   └── wce/                 # Wiener chaos multi-indices, Wick products, enriched closure
├── tests/                   # Unit tests for primitives, Malliavin/Wick ops, DWR, and losses
├── LICENSE                  # MIT License
└── pyproject.toml           # Package configuration and pytest settings
```

Running the diagnostic or GPU scripts writes JSON summaries locally under `results/`.

## Quick Start & Reproduction

### 1. Environment & Unit Tests (CPU)

```bash
pip install -e ".[dev]"
pytest -v
```

### 2. CPU Diagnostics & Paper Asset Regeneration

```bash
python experiments/run_milestone1_diagnostics.py
python scripts/generate_paper_b_assets.py
```

### 3. Multi-Seed GPU Suites

```bash
python -m experiments.run_milestone2_burgers_gpu --device cuda --output-dir results/milestone2
python -m experiments.run_milestone3_adaptive_ouu_gpu --device cuda --output-dir results/milestone3
```

## License

This project is released under the [MIT License](LICENSE).
