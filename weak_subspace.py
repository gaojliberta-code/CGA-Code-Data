import time

import numpy as np

from scipy.ndimage import gaussian_filter1d

from scipy.optimize import linprog

from scipy.sparse import coo_matrix

LOG_SCALES = np.array([15.0, 20.0, 0.03, 4.0], dtype=float)

LOWER_ABS = np.array([0.10, 0.10, 0.10, 0.003], dtype=float)

UPPER_ABS = np.array([0.60, 0.80, 0.40, 0.12], dtype=float)

def project_box_simplex_rows(x, lower, upper, total=100.0, iterations=100):
    x = np.asarray(x, float)
    lower = np.broadcast_to(np.asarray(lower, float), x.shape)
    upper = np.broadcast_to(np.asarray(upper, float), x.shape)
    lo = np.min(x - upper, axis=1) - 1.0
    hi = np.max(x - lower, axis=1) + 1.0
    for _ in range(iterations):
        mid = 0.5 * (lo + hi)
        projected = np.clip(x - mid[:, None], lower, upper)
        too_large = projected.sum(axis=1) > total
        lo = np.where(too_large, mid, lo)
        hi = np.where(too_large, hi, mid)
    return np.clip(x - (0.5 * (lo + hi))[:, None], lower, upper)

def correct(depth, logs, bprime, qpure, v0, a, cal, repair=False):
    n=len(depth)
    dz=float(np.median(np.diff(depth)))
    sigma=max(1.0,4.0/dz)
    q_seed=qpure.copy()
    if repair:
        solids=v0[:,:4].sum(axis=1)[:,None]
        q_seed=project_box_simplex_rows(np.column_stack([q_seed,100-q_seed.sum(1)]),100*LOWER_ABS/solids,100*UPPER_ABS/solids)[:,:3]
    qseed_low = gaussian_filter1d(q_seed, sigma=sigma, axis=0, mode="nearest")

    b_low=gaussian_filter1d(bprime,sigma=sigma,axis=0,mode="nearest")
    # Identifiability analysis in the volume-closure subspace (V4 compensates V1–V3).
    bmat = a[:, :3] - a[:, [3]]
    bmat[0, :] *= cal[0]
    _, singular, vh = np.linalg.svd(bmat / LOG_SCALES[:, None], full_matrices=False)
    weak_ids = np.where(singular / singular[0] < 0.05)[0]
    weak = vh[weak_ids, :]
    strong = vh[np.setdiff1d(np.arange(3), weak_ids), :]
    if weak.shape[0] == 0:
        raise RuntimeError("No weakly identifiable direction was detected; inspect Frozen_A and scaling.")

    # Eq. (19): project the low-frequency prior discrepancy onto the weak modes.
    db = (b_low - qseed_low) @ weak.T

    step_n = max(1, int(round(4.0 / dz)))
    knot_idx = np.unique(np.r_[np.arange(0, n, step_n), n - 1])
    zk = depth[knot_idx]
    k_count = len(zk)
    weak_n = weak.shape[0]
    strong_n = strong.shape[0]

    def interp_map(z):
        r = np.searchsorted(zk, z, side="right")
        r = np.clip(r, 1, k_count - 1)
        l = r - 1
        w = (z - zk[l]) / (zk[r] - zk[l])
        first = z <= zk[0]
        l[first], r[first], w[first] = 0, 1, 0.0
        last = z >= zk[-1]
        l[last], r[last], w[last] = k_count - 2, k_count - 1, 1.0
        return l.astype(int), r.astype(int), w.astype(float)

    l_all, r_all, w_all = interp_map(depth)
    q_seed4 = 100.0 - q_seed.sum(axis=1)
    solid_total = v0[:, :4].sum(axis=1)
    v_seed = v0.copy()
    v_seed[:, :3] = q_seed / 100.0 * solid_total[:, None]
    v_seed[:, 3] = q_seed4 / 100.0 * solid_total
    pred_seed = v_seed @ a.T
    pred_seed[:, 0] = cal[0] * pred_seed[:, 0] + cal[1]

    logs_k = np.column_stack([np.interp(zk, depth, logs[:, j]) for j in range(4)])
    pred_seed_k = np.column_stack([np.interp(zk, depth, pred_seed[:, j]) for j in range(4)])
    solid_k = np.interp(zk, depth, solid_total)
    db_k = np.column_stack([np.interp(zk, depth, db[:, j]) for j in range(weak_n)])
    trend_damp = 0.050
    target_abs = trend_damp * db_k
    target_slope = trend_damp * np.diff(db_k, axis=0)

    # Sparse LP variable layout.
    n_x = k_count * 3
    n_log = k_count * 4
    n_abs = k_count * weak_n
    n_slope = (k_count - 1) * weak_n
    n_curv = max(k_count - 2, 0) * 3
    n_delta = k_count * 3
    n_strong = k_count * strong_n
    off_x = 0
    off_log = off_x + n_x
    off_abs = off_log + n_log
    off_slope = off_abs + n_abs
    off_curv = off_slope + n_slope
    off_delta = off_curv + n_curv
    off_strong = off_delta + n_delta
    nvar = off_strong + n_strong

    objective = np.zeros(nvar, dtype=float)
    objective[off_log:off_abs] = 0.45
    objective[off_abs:off_slope] = 0.34
    objective[off_slope:off_curv] = 0.10

    grad = np.linalg.norm(np.diff(logs_k, axis=0) / LOG_SCALES[None, :], axis=1)
    medg = max(float(np.median(grad)), 1e-8)
    gradk = np.r_[grad[0], 0.5 * (grad[:-1] + grad[1:]), grad[-1]]
    win = max(1, int(round(8.0 / 2.0)))
    local_grad = np.convolve(gradk, np.ones(win) / win, mode="same")
    curv_adapt = np.clip(1.0 / (1.0 + 0.8 * local_grad / max(float(np.median(local_grad)), 1e-8)), 0.55, 1.0)
    if n_curv:
        objective[off_curv:off_delta] = 0.70 * np.repeat(curv_adapt[1:-1], 3)
    objective[off_delta:off_strong] = 0.06
    if n_strong:
        objective[off_strong:] = 0.20

    rows, cols, vals, rhs = [], [], [], []
    row_count = 0

    def add(entries, bound):
        nonlocal row_count
        merged = {}
        for col, value in entries:
            merged[col] = merged.get(col, 0.0) + value
        for col, value in merged.items():
            if abs(value) > 1e-14:
                rows.append(row_count)
                cols.append(col)
                vals.append(value)
        rhs.append(float(bound))
        row_count += 1

    def ix(k, j): return off_x + k * 3 + j
    def il(k, ch): return off_log + k * 4 + ch
    def ia(k, w): return off_abs + k * weak_n + w
    def isl(k, w): return off_slope + k * weak_n + w
    def ic(k, j): return off_curv + (k - 1) * 3 + j
    def idel(k, j): return off_delta + k * 3 + j
    def istr(k, w): return off_strong + k * strong_n + w

    # Four measured log responses constrain corrections at every 4-m knot.
    for kk in range(k_count):
        for ch in range(4):
            scale = 1.0 / LOG_SCALES[ch]
            entries = [(ix(kk, j), solid_k[kk] / 100.0 * bmat[ch, j] * scale) for j in range(3)]
            entries.append((il(kk, ch), -1.0))
            residual = (logs_k[kk, ch] - pred_seed_k[kk, ch]) / LOG_SCALES[ch]
            add(entries, residual)
            add([(col, -value) for col, value in entries[:-1]] + [(il(kk, ch), -1.0)], -residual)

    # Low-frequency prior level discrepancy in weak directions.
    for kk in range(k_count):
        for wv, vec in enumerate(weak):
            scale = 1.0 / 5.0
            target = target_abs[kk, wv] / 5.0
            u = ia(kk, wv)
            entries = [(ix(kk, j), vec[j] * scale) for j in range(3)] + [(u, -1.0)]
            add(entries, target)
            add([(col, -value) for col, value in entries[:-1]] + [(u, -1.0)], -target)

    # Low-frequency trend-derivative arbitration in weak directions.
    for kk in range(k_count - 1):
        for wv, vec in enumerate(weak):
            scale = 1.0 / 3.0
            target = target_slope[kk, wv] / 3.0
            u = isl(kk, wv)
            entries = [(ix(kk + 1, j), vec[j] * scale) for j in range(3)]
            entries += [(ix(kk, j), -vec[j] * scale) for j in range(3)]
            entries.append((u, -1.0))
            add(entries, target)
            add([(col, -value) for col, value in entries[:-1]] + [(u, -1.0)], -target)

    # Curvature penalty applies to the correction field, not to the whole mineral profile.
    for kk in range(1, k_count - 1):
        h1 = float(zk[kk] - zk[kk - 1])
        h2 = float(zk[kk + 1] - zk[kk])
        fac = 2.0 / (h1 + h2)
        cl, cm, cr = fac / h1, -fac * (1.0 / h1 + 1.0 / h2), fac / h2
        for j in range(3):
            u = ic(kk, j)
            entries = [(ix(kk - 1, j), cl), (ix(kk, j), cm), (ix(kk + 1, j), cr), (u, -1.0)]
            add(entries, 0.0)
            add([(col, -value) for col, value in entries[:-1]] + [(u, -1.0)], 0.0)

    # L1 trust penalty on correction magnitude.
    for kk in range(k_count):
        for j in range(3):
            u = idel(kk, j)
            add([(ix(kk, j), 1.0 / 4.0), (u, -1.0)], 0.0)
            add([(ix(kk, j), -1.0 / 4.0), (u, -1.0)], 0.0)

    # Shrink observable-direction changes; the prior correction remains weak-mode led.
    for kk in range(k_count):
        for wv, vec in enumerate(strong):
            u = istr(kk, wv)
            add([(ix(kk, j), vec[j] / 4.0) for j in range(3)] + [(u, -1.0)], 0.0)
            add([(ix(kk, j), -vec[j] / 4.0) for j in range(3)] + [(u, -1.0)], 0.0)

    # Physical bounds at every original depth sample.
    lower = LOWER_ABS[None, :] / solid_total[:, None] * 100.0
    upper = UPPER_ABS[None, :] / solid_total[:, None] * 100.0
    qseed4 = 100.0 - q_seed.sum(axis=1)
    for ii in range(n):
        left, right, weight = l_all[ii], r_all[ii], w_all[ii]
        for j in range(3):
            add([(ix(left, j), 1.0 - weight), (ix(right, j), weight)], upper[ii, j] - q_seed[ii, j])
            add([(ix(left, j), -(1.0 - weight)), (ix(right, j), -weight)], q_seed[ii, j] - lower[ii, j])
        add([(ix(left, j), -(1.0 - weight)) for j in range(3)] +
            [(ix(right, j), -weight) for j in range(3)], qseed4[ii] - lower[ii, 3])
        add([(ix(left, j), 1.0 - weight) for j in range(3)] +
            [(ix(right, j), weight) for j in range(3)], upper[ii, 3] - qseed4[ii])

    matrix = coo_matrix((vals, (rows, cols)), shape=(row_count, nvar)).tocsr()
    bounds = [(-3.5, 3.5)] * n_x + [(0.0, None)] * (nvar - n_x)
    t_lp = time.time()
    lp = linprog(
        objective, A_ub=matrix, b_ub=np.asarray(rhs), bounds=bounds,
        method="highs", options={"presolve": True, "time_limit": 60}
    )
    lp_seconds = time.time() - t_lp
    if not lp.success:
        raise RuntimeError(f"Well A Interval I LP failed: {lp.message}")

    knot_correction = lp.x[:n_x].reshape(k_count, 3)
    full_correction = np.column_stack([
        np.interp(depth, zk, knot_correction[:, j]) for j in range(3)
    ])

    # Damped application with a forward-log safeguard. The maximum applied fraction
    # is 0.18; reduce it further if any log-channel RMSE rises by more than 1%.
    def make_profile(fraction):
        q = q_seed + fraction * full_correction
        q4 = 100.0 - q.sum(axis=1)
        q4all = np.column_stack([q, q4])
        q4all = project_box_simplex_rows(q4all, lower, upper, total=100.0)
        q = q4all[:, :3]
        q4 = q4all[:, 3]
        v = v0.copy()
        v[:, :3] = q / 100.0 * solid_total[:, None]
        v[:, 3] = q4 / 100.0 * solid_total
        pred = v @ a.T
        pred[:, 0] = cal[0] * pred[:, 0] + cal[1]
        log_rmse = np.sqrt(np.mean((pred - logs) ** 2, axis=0))
        return q, q4, v, pred, log_rmse, q4all

    seed_rmse = np.sqrt(np.mean((pred_seed - logs) ** 2, axis=0))
    fraction = 0.18
    q_final, q4_final, v_final, pred_final, log_final, q4all = make_profile(fraction)
    if np.any(log_final > seed_rmse * 1.01 + 1e-10):
        lo, hi = 0.0, fraction
        for _ in range(25):
            mid = 0.5 * (lo + hi)
            _, _, _, _, test_rmse, _ = make_profile(mid)
            if np.all(test_rmse <= seed_rmse * 1.01 + 1e-10):
                lo = mid
            else:
                hi = mid
        fraction = lo
        q_final, q4_final, v_final, pred_final, log_final, q4all = make_profile(fraction)

    closure = np.max(np.abs(q4all.sum(axis=1) - 100.0))
    bound_violation = max(
        float(np.maximum(lower - q4all, 0.0).max()),
        float(np.maximum(q4all - upper, 0.0).max())
    )
    if closure > 1e-7 or bound_violation > 1e-7:
        raise RuntimeError(f"Physical check failed: closure={closure}, bounds={bound_violation}")

    return q_final,v_final
