# C-GA Mineral Inversion, Porosity, and TOC Evaluation Workflow

This repository provides the reproducible Python implementation, frozen reference-well parameter files, and benchmark/synthetic test datasets accompanying our manuscript on integrated well-log evaluation in heterogeneous lacustrine shale reservoirs.

## 1. Current Repository Contents (`v1.0.0`)

The current release demonstrates the profile-level constrained genetic algorithm (**C-GA**) for multimineral composition inversion on the benchmark reference interval (**Well A, Interval I**):

* `main.py`: Main execution script for running the C-GA mineral inversion workflow.
* `SA_Eq1.py`: Simulated annealing (SA) calibration module for the gamma-ray (GR) affine scaling parameters (S_GR, C_GR).
* `local_transition.py`: Depth-interval transition and cosine-gated calcareous–clay boundary refinement module.
* `weak_subspace.py`: Singular-value-decomposition (SVD) weak-subspace regularization and prior-guided projection safeguards (Π_C).
* `requirements.txt`: Python package dependencies required to run the code.
* `data/`: Benchmark input logs and frozen reference-well configuration files for Well A, Interval I:
  * `logs.csv`: Preprocessed conventional well-log curves (`GR`, `AC`, `DEN`, `CNL`).
  * `log_transform.json`: Frozen GR affine transformation parameters calibrated on the reference interval.
  * `prior`: Reference-well log-conditioned mineral prior profile (b') used for post-search weak-subspace refinement.

## 2. Quick Start

1. Clone or download this repository and install the required Python packages:

       pip install -r requirements.txt

2. Make sure the `data/` folder is placed in the same directory as `main.py`, then run:

       python main.py

## 3. Ongoing Updates & Upcoming Additions

This repository is actively maintained. Additional modules, frozen parameter files, and test datasets will be uploaded progressively to cover the complete three-stage workflow:

* **Porosity & TOC Evaluation Scripts:** Python implementations for the C-GA-coupled variable-matrix porosity formulation and the mineral-constrained Res_ΔlogR TOC workflow.
* **Complete Frozen Parameter Configurations (`.json`):** Full frozen endmember response matrices ($\mathbf{A}$), variable-matrix porosity parameters (α, a_N, b_N), and reference-maturity TOC calibration parameters consistent with the reference-well calibrations reported in the manuscript.
* **Synthetic & Cross-Well Test Datasets:** Additional synthetic test profiles and anonymized interval benchmarks for cross-well transfer verification.

## 4. Data Confidentiality & Citation

Raw well-log and core datasets from Wells A–E are proprietary to the operating oilfield and cannot be publicly released due to confidentiality restrictions. Anonymized validation summary tables are available from the corresponding author upon reasonable academic request.

If you use this code or parameter configuration in your research, please cite our manuscript and the archived Zenodo release DOI listed in the *Data and Code Availability* section.
