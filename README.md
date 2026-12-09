
# C-GA Mineral Inversion, Porosity, and TOC Evaluation Workflow

This repository provides the reproducible Python implementation, frozen reference-well parameter files, validation scripts, and benchmark configurations accompanying our manuscript on integrated well-log evaluation in heterogeneous lacustrine shale reservoirs.

**Repository Maintenance and Future Updates**

This repository is an ongoing research resource rather than a finalized, one-time code release. Following publication of the associated manuscript, we will continue organizing and making additional supporting data, parameter files, and reproducibility materials available where permitted by data confidentiality requirements. The repository will also be progressively maintained and updated as part of our future research, with additional modules, benchmark datasets, and documentation added as they become available.

## 1. Current Repository Contents (v1.0.0)

The current release primarily provides the profile-level Constrained Genetic Algorithm (C-GA) for multimineral composition inversion, calibrated on the benchmark reference interval (Well A, Interval I), together with selected porosity and TOC validation scripts and mineral-inversion benchmark implementations.

### 1.1 Core C-GA Mineral Inversion

The main implementation includes:

* `main.py`: Main execution script for the C-GA mineral inversion workflow.
* `SA_Eq1.py`: Simulated annealing (SA) calibration module for the gamma-ray (GR) affine scaling parameters (S_GR, C_GR).
* `local_transition.py`: Depth-interval transition and cosine-gated calcareous-clay boundary refinement module.
* `weak_subspace.py`: Singular value decomposition (SVD)-based weak-subspace regularization and prior-guided projection safeguards (Π_C).
* `requirements.txt`: Python package dependencies required to run the code.

### 1.2 Reference-Well Data and Configuration

The `data/` directory contains benchmark input logs and frozen reference-well configuration files for Well A, Interval I:

* `logs.csv`: Preprocessed conventional well-log curves (GR, AC, DEN, and CNL).
* `log_transform.json`: Frozen GR affine transformation parameters calibrated on the reference interval.
* `prior`: Reference-well log-conditioned mineral prior profile (b'(z)) used for post-search weak-subspace refinement.

### 1.3 TOC and Porosity Validation Scripts

The `validation/` directory provides scripts for evaluating TOC and porosity prediction methods and comparing their performance against benchmark approaches.

| Script | Models and methods |
|---|---|
| `validation/toc_cv.py` | Fixed-maturity and depth-dependent-maturity Res_ΔlogR models, shared-parameter and refitted uncorrected controls, and conventional ΔlogR |
| `validation/toc_cnn_cv.py` | TOC convolutional neural network (CNN) benchmark using three random seeds (1729, 2718, and 3141) |
| `validation/por_cv.py` | Shared-gain (α), mineral-specific-gain, unit-gain, multiple linear regression, and offset-corrected density-neutron benchmarks |
| `validation/por_cnn_cv.m` | Porosity CNN benchmark using three random seeds (1729, 2718, and 31415) |

**Input data format**

Each validation input CSV file should contain a header row and one row per matched core depth.

The required columns for each script are as follows:

| Script | Required input columns |
|---|---|
| `toc_cv.py` | `depth_m, AC, RT, felsic_pct, calcareous_pct, clay_pct, other_pct, porosity_pct, core_toc_wt_pct` |
| `toc_cnn_cv.py` | `depth_m, GR, AC, CNL, DEN, RT, core_toc_wt_pct` |
| `por_cv.py` | `depth_m, GR, AC, CNL, DEN, fluid_density_g_cm3, felsic_fraction, calcareous_fraction, clay_fraction, other_fraction, core_porosity_pct` |
| `por_cnn_cv.m` | Matched depth, GR, AC, CNL, DEN, and core porosity, in that order |

**Input units and conventions**

* Porosity and CNL: percentage (%).
* Density: g/cm³.
* RT: Ω·m.
* TOC: weight percentage (wt%).
* POR mineral inputs: fractions normalized on the inorganic solid-volume basis.
* AC in the TOC scripts: the same units as the archived TOC input curves.

**Cross-validation settings**

The Python validation scripts accept input and output paths at runtime and support four-fold or five-fold depth-ordered cross-validation:

```bash
python script.py INPUT OUTPUT --folds 4
```

or

```bash
python script.py INPUT OUTPUT --folds 5
```

In MATLAB, the porosity CNN validation can be called using:

```matlab
por_cnn_cv(inputPath, outputPath, foldCount)
```

The original evaluation setting uses four contiguous depth blocks. The five-fold option applies the same depth-ordered splitting principle using five blocks.

Each output records the held-out prediction and the corresponding fold assignment for every input row.

### 1.4 Frozen Endmember Matrices

The `endmembers/` directory contains six JSON files corresponding to the endmember configurations G0, G1, G2, G3, G4a, and G4b reported in Supplementary Table S1.

Each file contains the archived seed-1729 model configurations for:

* `all`: Full Well A Interval I calibration.
* `fold1`-`fold4`: Four separate training subsets, with each fold identifying the corresponding excluded depth block.

The channel order and component order are recorded in each JSON file.

### 1.5 Mineral-Inversion Baselines

The `baselines/` directory contains the following benchmark implementations:

| File | Method and description |
|---|---|
| `baselines/uga_bounded.py` | G0-matched U-GA used in the revised Table 5, with six-component physical bounds and exact volume closure |
| `baselines/uga_closure_only.py` | Closure-only U-GA used for the Well B ablation in Table 6 |
| `baselines/c_rcls.py` | Log-only constrained regularized least-squares (C-RCLS) with matching physical bounds and edge-weighted depth regularization; also includes an unregularized CLS control |

To run the mineral-inversion baselines:

```bash
python baselines/run.py METHOD INPUT OUTPUT --model endmembers/G0.json
```

Available methods:

* `uga-bounded`
* `uga-closure`
* `c-rcls`
* `cls`

The input CSV should contain the following columns:

```text
depth_m,GR,AC,DEN,CNL
```

C-RCLS requires ascending, unique depth values.

The output includes:

* Bulk mineral and component volume fractions.
* Inorganic solid-normalized mineral percentages.
* Reconstructed well-log responses.

The current U-GA and C-RCLS implementations use the frozen G0 response matrix and conventional well logs during inversion.

## 2. Quick Start

### 2.1 Installation

Clone or download this repository and install the required Python packages:

```bash
pip install -r requirements.txt
```

### 2.2 Run the C-GA Mineral Inversion

Ensure that the `data/` directory is located in the same directory as `main.py`.

Run:

```bash
python main.py
```

The script executes the C-GA mineral inversion workflow using the supplied benchmark reference-well configuration.

### 2.3 Run Validation and Baseline Scripts

For TOC and porosity validation, provide the corresponding matched-core input CSV and output path to the relevant validation script.

For mineral-inversion baseline comparisons, use the commands described in Section 1.5.

## 3. Ongoing Development and Planned Additions

The current release focuses primarily on the C-GA mineral inversion implementation and provides selected validation and benchmark scripts. Additional materials will be progressively organized and released to support broader reproducibility of the complete three-stage evaluation workflow.

Planned additions include:

**1. Integrated Porosity and TOC Evaluation Modules**

Dedicated Python implementations of the C-GA-coupled variable-matrix density-neutron porosity formulation and the mineral-constrained Res_ΔlogR TOC evaluation workflow.

**2. Complete Frozen Parameter Configurations (.json)**

Additional frozen parameter files covering:

* Full endmember response matrices (A).
* Variable-matrix porosity parameters (α, a_N, and b_N).
* Reference-maturity TOC calibration parameters.

These configurations will be consistent with the reference-well calibration settings reported in the manuscript.

**3. Additional Synthetic and Cross-Well Test Datasets**

Additional synthetic test profiles and anonymized interval benchmarks will be organized and released, where permitted, to facilitate independent testing and cross-well transfer evaluation.

**4. Documentation and Reproducibility Improvements**

Further documentation, parameter descriptions, example inputs, and execution instructions will be added progressively to improve accessibility and reproducibility.

## 4. Data Confidentiality and Availability

Raw well-log and core datasets from Wells A-E are proprietary to the operating oilfield and cannot be publicly released due to confidentiality restrictions.

The repository therefore provides only the benchmark inputs, frozen configurations, and supporting materials that can be shared under the applicable data-access restrictions.

Anonymized validation summary tables may be obtained from the corresponding author upon reasonable academic request.

Additional supporting datasets and reproducibility materials will be considered for release following publication, subject to data confidentiality and authorization requirements.

## 5. Citation

If you use the code, benchmark implementations, or parameter configurations provided in this repository in your research, please cite the associated manuscript and the archived Zenodo release using the permanent DOI listed in the manuscript's Data and Code Availability section.

We appreciate your interest in this work. Contributions, reproducibility checks, and academic feedback are welcome.

---

**Version:** v1.0.0

**Status:** Ongoing development and maintenance.

