# Energy-Calibrated and Goal-Oriented Adaptive Wiener Chaos Operators for Nonlinear Stochastic Partial Differential Equations

Reference implementation, reproducible diagnostics, multi-seed GPU benchmarks, and manuscript sources for *Energy-Calibrated and Goal-Oriented Adaptive Wiener Chaos Operators for Nonlinear Stochastic Partial Differential Equations*.

## Methodological Highlights

1. **Dynamics-Aligned & Mass-Conserving Separable DeepONet (`src/models/transport_aligned_deeponet.py`, `src/diagnostics/tangent_amplification.py`):**
   - Evaluates periodic trunk features in a smooth deterministic co-moving coordinate $\chi(x, t; a) = x - s(t; a) \pmod L$ and enforces exact zeroth-order spatial mass conservation via periodic mean lifting.
   - Restricts adaptive front-weighted collocation exclusively to stochastic Wiener chaos modes ($\lvert \alpha \rvert \ge 1$) while keeping the deterministic mean mode ($\alpha = \mathbf{0}$) unweighted, paired with a scale-invariant second-moment energy regularizer (`src/training/burgers_energy_loss.py`).
2. **Hybrid Three-Way Dual-Weighted Residual (DWR) Certification & Enriched Cubic Closure (`src/diagnostics/dwr_wce.py`, `src/diagnostics/dwr_allencahn.py`, `src/wce/enriched_cubic.py`):**
   - Decomposes target goal functional errors into neural residual optimization error, temporal chaos-shell truncation error ($K_t$), and polynomial chaos-order cutoff error ($P$), incorporating active-mode linearized back-reaction.
   - Implements intermediate cubic closure enrichment $\mathcal{C}_{P, Q}(u) = \Pi_{M, P}(u\,\Pi_{M, Q}(u^2))$ ($Q \in \{2, 3, 4\}$) and variational defect indicators $D_{P, Q}(\hat{u})$ at fixed output dimension $J$.
3. **Differentiable Risk-Averse Optimization Under Uncertainty (`experiments/run_milestone3_adaptive_ouu_gpu.py`):**
   - Amortizes parametric mean-plus-standard-deviation objective optimization ($\mathbb{E}[Q] + \beta\,\mathrm{SD}[Q]$) via direct automatic differentiation through the trained Wiener chaos surrogate without retraining or online finite-difference PDE solves.

## Verified Experimental Summary (3 Seeds, Kaggle T4 GPU)

| Benchmark | Configuration / Metric | Interior (`Int`) | Boundary-Stress (`Bnd`) | Repro Script |
|---|---|---|---|---|
| **Stochastic Burgers** (3000 epochs, $J=136$) | `uniform` baseline ($e_{\mathrm{mean}}$, $e_{\mathrm{var}}$, $B_{\mathrm{norm}}$) | $0.0235$, $0.3170$, $-0.0976$ | $0.0518$, $0.5251$, $-0.2045$ | [run_milestone3_adaptive_ouu_gpu.py](experiments/run_milestone3_adaptive_ouu_gpu.py) |
| **Stochastic Burgers** (3000 epochs, $J=136$) | `signed_comp_energy` ($e_{\mathrm{mean}}$, $e_{\mathrm{var}}$, $B_{\mathrm{norm}}$) | $0.0235$, $0.2475$ ($-21.9\%$), $+0.0022$ | $0.0516$, $0.3849$ ($-26.7\%$), $-0.0733$ | [run_milestone3_adaptive_ouu_gpu.py](experiments/run_milestone3_adaptive_ouu_gpu.py) |
| **Stochastic Allen--Cahn** (1500 epochs, $Q_{\mathrm{st}}$) | `Kt5_P1_J16` ($34.56\mathrm{s}$) vs `Kt3_P2_J55` ($92.06\mathrm{s}$) | $0.0806 \pm 0.0013$ vs $0.2078 \pm 0.0010$ | $0.0667 \pm 0.0021$ vs $0.1961 \pm 0.0013$ | [run_milestone3_adaptive_ouu_gpu.py](experiments/run_milestone3_adaptive_ouu_gpu.py) |
| **Risk-Averse OUU** ($\beta = 1.0$, 150 steps) | Initial $\to$ Optimized Risk (MC-500 / WCE truth) | $+0.1188 \to -0.1992$ (`Kt5_P1_J16`) | $+0.1240 \to -0.1972$ (`Kt5_P1_J16`) | [run_milestone3_adaptive_ouu_gpu.py](experiments/run_milestone3_adaptive_ouu_gpu.py) |

- Single OUU solves complete in $2.36\text{--}3.32\,\mathrm{s}$ on GPU, yielding $41.2\times\text{--}56.1\times$ wall-clock speedup vs projected 600-evaluation classical WCE finite differences ($132.6\text{--}139.1\,\mathrm{s}$) and $14.5\times\text{--}20.9\times$ vs 500-path Monte Carlo finite differences ($48.1\text{--}49.4\,\mathrm{s}$).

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
python experiments/run_milestone2_burgers_gpu.py --config configs/burgers_adaptive.yaml
python experiments/run_milestone3_adaptive_ouu_gpu.py --config configs/allencahn_enriched.yaml
```

## License

This project is released under the [MIT License](LICENSE).
