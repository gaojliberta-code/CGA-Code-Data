import argparse
import csv
import sys
from pathlib import Path

import numpy as np
from openpyxl import load_workbook


SEEDS = (1729, 2718, 31415, 57721, 86753)
T_START, T_STOP = 1e-2, 1e-8
PROPOSALS = 64
LOGS = ("GR", "AC", "CNL", "DEN")
MINERALS = ("Felsic", "Calcareous")


def read_table(path, start, end):
    book = load_workbook(path, read_only=True, data_only=True)
    try:
        rows = book.worksheets[0].iter_rows(min_col=start, max_col=end, values_only=True)
        headers = next(rows)
        data = []
        for number, row in enumerate(rows, start=2):
            if all(x is None for x in row):
                continue
            if any(x is None for x in row):
                raise ValueError(f"Incomplete record at {path.name}, row {number}, columns {start}-{end}")
            data.append(row)
        data = np.asarray(data, dtype=float)
        if not np.isfinite(data).all() or len(np.unique(data[:, 0])) != len(data):
            raise ValueError(f"Invalid data or duplicate depth in {path.name}")
        return headers, data
    finally:
        book.close()


def read_logs(path):
    headers, rows = read_table(path, 1, 5)
    if tuple(str(c).strip().upper() for c in headers[1:]) != ("GR", "AC", "DEN", "CNL"):
        raise ValueError("Expected GR, AC, DEN, CNL in columns B–E")
    if not (np.diff(rows[:, 0]) > 0).all():
        raise ValueError("Log depths must increase")
    return rows[:, 0], rows[:, [1, 2, 4, 3]]


def cores(path, depth, expected):
    headers, obs = read_table(path, 12, 14)
    if "长英" not in str(headers[1]) or "灰" not in str(headers[2]):
        raise ValueError("Expected core depth, felsic and calcareous percentages in L–N")
    index = np.searchsorted(depth, obs[:, 0])
    if len(obs) != expected or np.any(index == len(depth)) or not np.array_equal(depth[index], obs[:, 0]):
        raise ValueError("Exact core matching or expected sample count failed")
    y = obs[:, 1:] / 100
    if not admissible(y):
        raise ValueError("Invalid observed mineral percentages")
    return index, y


def design(logs, lo, hi):
    if np.any(hi <= lo):
        raise ValueError("Constant calibration channel")
    return np.column_stack(((logs - lo) / (hi - lo), np.ones(len(logs))))


def admissible(pred):
    return np.min(pred) >= 0 and np.max(pred.sum(axis=1)) <= 1


def cooling_factor(acceptance):
    # Triangular low / medium / high acceptance memberships centred at 0, 0.5, 1.
    # Singleton consequents. Fast cooling when uphill moves are easily accepted.
    return float(np.interp(acceptance, (0, 0.5, 1), (0.99, 0.97, 0.95)))


def anneal(x, y, seed):
    rng = np.random.default_rng(seed)
    # QR uses logs alone. In the working coordinates all proposal directions
    # change predicted fractions by the same RMS for a step of a given length.
    if np.linalg.matrix_rank(x) != x.shape[1]:
        raise ValueError("Cannot estimate all five coefficients on this interval")
    q, r = np.linalg.qr(x, mode="reduced")
    basis = q * np.sqrt(len(x))
    transform = r / np.sqrt(len(x))
    beta = np.zeros((5, 2))
    beta[-1] = rng.uniform(0.2, 0.45, size=2)
    state = transform @ beta
    pred = basis @ state
    score = float(np.mean((pred - y) ** 2))
    best, best_score = state.copy(), score
    temperature = T_START
    while temperature > T_STOP:
        success = 0
        for _ in range(PROPOSALS):
            axis = rng.integers(5)
            mineral = rng.integers(2)
            step = rng.normal(0, 2 * np.sqrt(temperature))
            candidate = state.copy()
            candidate[axis, mineral] += step
            new_pred = basis @ candidate
            if not admissible(new_pred):
                continue
            new_score = float(np.mean((new_pred - y) ** 2))
            delta = new_score - score
            if delta <= 0 or rng.random() < np.exp(-delta / temperature):
                state, score = candidate, new_score
                success += 1
                if score < best_score:
                    best, best_score = state.copy(), score
        temperature *= cooling_factor(success / PROPOSALS)
    coefficients = np.linalg.solve(transform, best)
    np.testing.assert_allclose(np.mean((x @ coefficients - y)**2), best_score, atol=1e-14, rtol=0)
    return coefficients


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("workbook", type=Path, help="Well A Interval I input workbook")
    args = parser.parse_args()
    depth, logs = read_logs(args.workbook)
    index, observed = cores(args.workbook, depth, 102)
    matched = logs[index]
    x = design(matched, matched.min(axis=0), matched.max(axis=0))
    writer = csv.writer(sys.stdout, lineterminator="\n")
    writer.writerow(("seed", "mineral", *LOGS, "intercept"))
    for seed in SEEDS:
        coefficients = anneal(x, observed, seed)
        for mineral, row in zip(MINERALS, coefficients.T):
            writer.writerow((seed, mineral, *row))


if __name__ == "__main__":
    main()
