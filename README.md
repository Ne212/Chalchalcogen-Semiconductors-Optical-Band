# Chalcogenide Semiconductors — Optical Band Gap Prediction

Machine learning pipeline for predicting the optical band gap of chalcogenide semiconductors (S, Se, Te-based compounds) using composition-based features, classical ML models, Optuna hyperparameter optimization, and GNN-tabular hybrid architectures.

---

## Dataset

| Property | Value |
|---|---|
| Source | `matbench_expt_gap` (Zhuo et al., 2018) — CC BY 4.0 |
| Total samples | 1422 |
| Train | 929 |
| Validation | 233 |
| Test | 260 |
| Missing / invalid CIFs | 866 |
| Band gap range | 0.02 – 5.51 eV |
| Mean band gap | 1.774 eV |
| Standard deviation | 1.045 eV |

**Family distribution:** Quaternary (699) · Ternary (579) · Binary (108) · TMD (36)  
**Chalcogen distribution:** Se (583) · S (518) · Te (321)

> Citation: Zhuo, Y. et al. *Predicting the Band Gaps of Inorganic Solids by Machine Learning.* J. Phys. Chem. Lett. 2018, 9, 1668–1673. https://doi.org/10.1021/acs.jpclett.8b00124

---

## Pipeline

```
filter_chalcogenide_bandgap.py   ← 1. Filter chalcogenides from matbench_expt_gap
1_matminer_pymatgen.py           ← 2. Extract 132 Magpie composition features
2_xgboost.py                     ← 3. XGBoost baseline + feature importance
3_train_multiple_models.py       ← 4. Train 10 sklearn models, save .joblib
4_optuna_champs.py               ← 5. Optuna hyperparameter search (100 trials each)
5_cifs.py                        ← 6. Download CIF files from COD database
6_kusurlu_cif.py                 ← 7. Download stable structures from Materials Project
7_nihai_cif.py                   ← 8. Final CIF retrieval (no stability filter, lowest energy)
8_ortak_cif.py                   ← 9. Merge CIF folders into Master_CIF_Library/
8_Füzyon.py                      ← 10. Tabular-only deep fusion network (PyTorch)
9_megnet_hybrid.py               ← 11. GCN + tabular hybrid (MEGNet-style)
10_asymmetric_hybrid_final.py    ← 12. Asymmetric hybrid: real graph where CIF exists, ghost graph otherwise
11_visualize.py                  ← 13. Publication-quality figures (600 dpi TIFF)
```

---

## Models

| Model | Type |
|---|---|
| XGBoost | Gradient boosted trees |
| Random Forest | Ensemble |
| Extra Trees | Ensemble |
| Gradient Boosting | Ensemble |
| SVR (RBF) | Kernel method |
| KNN | Instance-based |
| Ridge / Lasso / ElasticNet | Linear |
| Decision Tree | Tree |
| MLP | Neural network |
| Kalkojen Fusion Net | Tabular deep net (PyTorch) |
| MEGNet Hybrid | GCN + tabular (PyTorch Geometric) |
| Asymmetric Hybrid | GCN + tabular, CIF-optional (PyTorch Geometric) |

XGBoost, SVR, Random Forest, Extra Trees, and MLP are tuned with **Optuna TPE sampler** (100 trials, 5-fold CV).

---

## Features

132 composition-based **Magpie** descriptors extracted via `matminer`:

- Statistical moments (mean, std, min, max, range) of atomic number, electronegativity, atomic radius, melting point, etc.
- Computed with `ElementProperty.from_preset("magpie")`

---

## Crystal Structure Data

CIF files were retrieved from two sources in priority order:

1. **Materials Project** (`mp-api`) — thermodynamically most stable structure per formula
2. **Crystallography Open Database (COD)** — experimental structures as fallback

556 of 1422 compounds have a matched CIF. The `master_cif_mapping.csv` file records the source and filename for each matched structure. Models that use GNN branches handle missing CIFs with a zero-graph placeholder (asymmetric design).

---

## Output Files

```
matbench_features_matminer.csv       ← 1422 × 134 feature matrix (formula + target + 132 Magpie)
chalcogenide_optical_bandgap_matbench.csv  ← Filtered dataset with family/chalcogen metadata
master_cif_mapping.csv               ← CIF source map (556 matched structures)
chalcogenide_optical_bandgap.csv     ← Curated 165-compound reference set with measurement metadata
```

Trained models are saved as `.joblib` files under `Kaydedilmiş Modeller/` and `Kaydedilmiş Modeller/Optuna_Tuned/`. PyTorch model weights are saved as `.pth` files.

---

## Installation

```bash
pip install matminer pymatgen xgboost scikit-learn optuna torch torch-geometric mp-api tqdm
```

For Materials Project CIF download, replace the `API_KEY` in `6_kusurlu_cif.py` and `7_nihai_cif.py` with your own key from https://next-gen.materialsproject.org/api

---

## Usage

Run the scripts in numbered order from the project root:

```bash
python filter_chalcogenide_bandgap.py
python 1_matminer_pymatgen.py
python 2_xgboost.py
python 3_train_multiple_models.py
python 4_optuna_champs.py
python 5_cifs.py          # COD download (optional)
python 6_kusurlu_cif.py   # MP stable structures
python 7_nihai_cif.py     # MP final pass
python 8_ortak_cif.py     # Merge into Master_CIF_Library/
python 8_Füzyon.py
python 9_megnet_hybrid.py
python 10_asymmetric_hybrid_final.py
python 11_visualize.py    # Generates TIFF figures in Modellerin Grafikleri/
```

---

## License

MIT — see `LICENSE`

> Dataset source: Zhuo et al. (2018), distributed under CC BY 4.0 via the Materials Project / matminer benchmark suite.
