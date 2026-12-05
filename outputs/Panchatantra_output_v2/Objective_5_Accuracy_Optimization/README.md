# Objective 5: Advanced Model-Specific Data Balancing and Accuracy Optimization

**Directory:** `outputs/Panchatantra_output_v2/Objective_5_Accuracy_Optimization/`  
**Total Tracked Runs:** `160` (`5` smoke + `75` Stage 2 pilot + `20` Stage 3 optimized baseline + `30` Stage 3 hyperparameter tuning + `30` Stage 5/6 final 3-seed evaluations; `0` failed runs)  
**Validation Criterion:** `Balanced Val Acc >= Optimized Baseline Val Acc` AND `Balanced Val Acc >= Original Baseline Val Acc` (strictly on `news_validation`; `news_test_locked` used only in Stage 6).

---

## 1. Mathematical Formulations of the Four New Techniques

1. **Capped Class Weighting (`capped_cw`, caps `1.5, 2.0, 3.0, 4.0`):**
   $w_c^{\text{raw}} = \min\!\left(\frac{N}{|C_{\text{act}}|\cdot n_c},\, \text{cap}\right)$, normalized over active classes to mean $1.0$ and strictly capped at $\text{cap}$.
2. **Effective-Number Class Weighting (`effective_num`, $\beta \in \{0.90, 0.99, 0.999\}$):**
   $E_{n_c} = \frac{1 - \beta^{n_c}}{1 - \beta}$, $w_c \propto \frac{1 - \beta}{1 - \beta^{n_c}}$, normalized to mean $1.0$ over active classes.
3. **Partial Sentence-Level Oversampling (`partial_oversample`, factors `1.10x, 1.25x, 1.50x, 2.00x`):**
   Adds $\text{round}((f - 1) \cdot |\mathcal{S}_{\text{rare}}|)$ sampled rare-tag sentences to `panchatantra_train`, preserving full sentence structure and token-label alignment.
4. **Class-Balanced Focal Loss (`cb_focal`, $\beta = 0.99$, $\gamma \in \{0.5, 1.0, 1.5, 2.0\}$):**
   - **M2–M5 (Transformers):** $\mathcal{L}_{\text{CB-Focal}} = -\alpha_t (1 - p_t)^\gamma \log(p_t)$ with effective-number $\alpha_t$ and `-100` subword masking.
   - **M1 (BiLSTM-CRF):** Preserves exact CRF partition function via sequence-level formulation $\mathcal{L}_{\text{CB-Focal-CRF}} = w_{\text{seq}} (1 - p_{\text{seq}})^\gamma \cdot \frac{\text{NLL}_{\text{CRF}}}{L}$, where $p_{\text{seq}} = \exp(-\text{NLL}_{\text{CRF}} / L)$.

---

## 2. Final Comparison Table (Validation & Locked News Test, Seed = 42 & 3-Seed Mean ± Std)

| Model | Orig Val Acc | OptBase Val Acc (s42) | Best Technique & Config | Bal Val Acc (s42) | Val Δ vs OptBase | Orig Test Acc | Bal Test Acc (s42) | Bal Test Mean ± Std | Test Δ vs Orig | Test Δ vs OptBase (s42) |
|---|---:|---:|---|---:|---:|---:|---:|---:|---:|---:|
| M1: BiLSTM-CRF | 0.4999 | 0.5307 | `partial_os_1.10` (fallback; **FAIL**) | 0.5287 | -0.20 pp | 0.5239 | 0.5601 | 0.5333 ± 0.0493 | +3.62 pp | +0.11 pp |
| M2: XLM-RoBERTa | 0.6001 | 0.6660 | `partial_os_1.50` + `tr_lr1e5_cos_wd0.01` | **0.6727** | **+0.67 pp** | 0.6230 | **0.6913** | 0.6891 ± 0.0021 | +6.83 pp | +0.38 pp |
| M3: IndicBERT v2 | 0.5990 | 0.6281 | `partial_os_1.10` + `tr_lr1e5_cos_wd0.01` | **0.6549** | **+2.68 pp** | 0.6278 | **0.6684** | 0.6607 ± 0.0067 | +4.06 pp | +1.98 pp |
| M4: MuRIL | 0.6030 | 0.6861 | `partial_os_1.50` + `tr_lr3e5_cos_wd0.05` | **0.6881** | **+0.20 pp** | 0.6241 | **0.7010** | 0.6956 ± 0.0049 | +7.69 pp | -0.10 pp |
| M5: Sanskrit-BERT | 0.5838 | 0.6229 | `partial_os_2.00` + `default` | **0.6281** | **+0.52 pp** | 0.5931 | **0.6475** | 0.6303 ± 0.0323 | +5.43 pp | -0.11 pp |

- **Models Passing Dual Validation Constraint:** `4 / 5` (`M2, M3, M4, M5`).
- **Models Improving Locked Test Accuracy vs Original Baseline:** `5 / 5` (`+3.62` to `+7.69 pp`).
- **Models Improving Locked Test Accuracy vs Optimized Baseline (`seed=42`):** `3 / 5` (`M1, M2, M3`).
- **Limitation:** Nine target News tags have zero training support in `panchatantra_train` and cannot be recovered by source-side weighting or oversampling alone.
