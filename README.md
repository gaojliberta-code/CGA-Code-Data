# C-GA mineral inversion for Well A, Interval I

This package illustrates the profile-level constrained genetic algorithm (C-GA) in Section 3.1 and Fig. 3. The supplied example uses the midpoints of the endmember ranges for the five non-fluid components and uses the supplied mineral prior b′ for post-search refinement.

| File | Manuscript reference | Role |
|---|---|---|
| `main.py` | Sections 3.1.3–3.1.4, Fig. 3a–e | Runs the forward model and the two-objective genetic search, including depth-block crossover, guided mutation, and local linear programming. |
| `weak_subspace.py` | Section 3.1.5, Eqs. (18)–(19), Fig. 3f | Refines low-frequency mineral variations along weakly identifiable directions while preserving volume closure and bounds. |
| `local_transition.py` | Section 3.1.5, Eq. (20), Fig. 3f | Exchanges calcareous and clay fractions locally where measured log gradients support the adjustment. |
| `SA_Eq1.py` | Section 3.1.2, Eq. (1) | Independently fits the felsic and calcareous prior coefficients using five simulated-annealing seeds and 102 depth-matched XRD samples from Well A. It requires a separate calibration workbook. |
| `data/` | Section 3.1.1, log inputs | Contains the GR, AC, DEN, and CNL curves and the transform parameters used to evaluate log misfit. |

The binary NumPy archive `data/prior` stores the depth grid (`depth_m`) and b′ (`b_prime_pct`, columns ordered felsic, calcareous, clay, in percent). The logs and prior cover 4150.0–4448.5 m at 0.125 m spacing.

## Run the example

```bash
python -m pip install -r requirements.txt
python main.py
```

The default run writes the mineral-volume profiles and reconstructed logs to `results/profile.csv`.