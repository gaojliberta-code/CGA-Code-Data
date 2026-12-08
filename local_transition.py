import numpy as np

from scipy.ndimage import gaussian_filter1d

LOG_SCALES = np.array([15.0, 20.0, 0.03, 4.0], dtype=float)

LOWER_ABS = np.array([0.10, 0.10, 0.10, 0.003], dtype=float)

UPPER_ABS = np.array([0.60, 0.80, 0.40, 0.12], dtype=float)

def forward_logs(q3, q4, v0, solid, a, cal):
    q4all = np.column_stack([q3, q4])
    v = np.zeros_like(v0)
    v[:, :4] = q4all / 100.0 * solid[:, None]
    v[:, 4:] = v0[:, 4:]
    pred = v @ a.T
    pred[:, 0] = cal[0] * pred[:, 0] + cal[1]
    return pred, v, q4all

def rmse_by_channel(pred, observed):
    return np.sqrt(np.mean((pred - observed) ** 2, axis=0))

def local_transition_correction(depth, logs, bprime, qbase, q4base, v0, solid, a, cal):
    dz = float(np.median(np.diff(depth)))
    sig4 = max(1.0, 4.0 / dz)
    sig5 = max(1.0, 5.0 / dz)
    b_low = gaussian_filter1d(bprime, sigma=sig4, axis=0, mode="nearest")
    q_low = gaussian_filter1d(qbase, sigma=sig4, axis=0, mode="nearest")
    logs_low = gaussian_filter1d(logs, sigma=sig5, axis=0, mode="nearest")

    # Exchange coordinate e = V3 - V2. Positive change means calcareous decreases
    # while clay increases, with V1 and V4 unchanged and solid closure preserved.
    e_b = b_low[:, 2] - b_low[:, 1]
    e_q = q_low[:, 2] - q_low[:, 1]
    d_e_b = np.gradient(e_b, depth)
    d_logs = np.gradient(logs_low, depth, axis=0)

    # Forward-response direction for one unit of V2 -> V3 exchange.
    response = (a[:, 2] - a[:, 1]).copy()
    response[0] *= cal[0]
    response_scaled = response / LOG_SCALES
    observed_scaled = d_logs / LOG_SCALES[None, :]
    sign = np.sign(d_e_b)
    expected = sign[:, None] * response_scaled[None, :]
    denom = np.linalg.norm(observed_scaled, axis=1) * np.linalg.norm(response_scaled)
    cosine = np.divide(np.sum(observed_scaled * expected, axis=1), denom,
                       out=np.zeros(len(depth), dtype=float), where=denom > 1e-12)
    cosine_smooth = gaussian_filter1d(cosine, sigma=max(1.0, 1.0 / dz), mode="nearest")
    log_gate = np.clip((cosine_smooth - 0.25) / (0.65 - 0.25), 0.0, 1.0)

    event = np.clip(np.abs(d_e_b) / 0.45, 0.0, 1.0)
    event = gaussian_filter1d(event, sigma=max(1.0, 1.5 / dz), mode="nearest")
    discrepancy = e_b - e_q
    # Require the b′–baseline difference to lie in the same direction as the
    # locally observed b′ transition; otherwise no local correction is made.
    same_direction = np.clip(np.sign(d_e_b) * discrepancy / 1.5, 0.0, 1.0)

    no_core_gate=np.ones(len(depth))
    # The correction is a bounded fraction of the low-frequency exchange mismatch.
    correction = 0.35 * discrepancy * event * log_gate * same_direction * no_core_gate
    correction = np.clip(correction, -3.5, 3.5)

    # Physical bounds in solid-relative percentage coordinates.
    lower = LOWER_ABS[None, :] / solid[:, None] * 100.0
    upper = UPPER_ABS[None, :] / solid[:, None] * 100.0
    max_positive = 2.0 * np.minimum(qbase[:, 1] - lower[:, 1], upper[:, 2] - qbase[:, 2])
    max_negative = 2.0 * np.minimum(upper[:, 1] - qbase[:, 1], qbase[:, 2] - lower[:, 2])
    correction = np.maximum(-max_negative, np.minimum(max_positive, correction))
    if float(np.max(np.abs(correction))) < 0.15:
        correction[:] = 0.0

    # Baseline forward response and local support mask for the log safeguard.
    pred_base = v0 @ a.T
    pred_base[:, 0] = cal[0] * pred_base[:, 0] + cal[1]
    rmse_base = rmse_by_channel(pred_base, logs)
    local_mask = np.abs(correction) >= 0.05
    local_rmse_base = (rmse_by_channel(pred_base[local_mask], logs[local_mask])
                       if local_mask.any() else None)

    def make_profile(fraction):
        q_new = qbase.copy()
        q_new[:, 1] -= 0.5 * fraction * correction
        q_new[:, 2] += 0.5 * fraction * correction
        q4_new = 100.0 - q_new.sum(axis=1)
        pred, v_new, q_all = forward_logs(q_new, q4_new, v0, solid, a, cal)
        rmse = rmse_by_channel(pred, logs)
        local_rmse = (rmse_by_channel(pred[local_mask], logs[local_mask])
                      if local_mask.any() else np.zeros(4))
        return q_new, q4_new, pred, v_new, q_all, rmse, local_rmse

    if not local_mask.any():
        fraction = 0.0
        result = make_profile(fraction)
        local_rmse_new = None
    else:
        fraction = 1.0
        result = make_profile(fraction)
        violates_global = np.any(result[5] > rmse_base * 1.01 + 1e-10)
        violates_local = np.any(result[6] > local_rmse_base * 1.02 + 1e-10)
        if violates_global or violates_local:
            lo, hi = 0.0, 1.0
            for _ in range(32):
                mid = 0.5 * (lo + hi)
                test = make_profile(mid)
                ok_global = np.all(test[5] <= rmse_base * 1.01 + 1e-10)
                ok_local = np.all(test[6] <= local_rmse_base * 1.02 + 1e-10)
                if ok_global and ok_local:
                    lo = mid
                else:
                    hi = mid
            fraction = lo
            result = make_profile(fraction)
        local_rmse_new = result[6]

    q_new, q4_new, pred_new, v_new, q_all, rmse_new, _local_rmse_result = result
    correction_applied = fraction * correction

    closure = float(np.max(np.abs(v_new.sum(axis=1) - 1.0)))
    bound_violation = max(
        float(np.maximum(LOWER_ABS[None, :] - v_new[:, :4], 0.0).max()),
        float(np.maximum(v_new[:, :4] - UPPER_ABS[None, :], 0.0).max()),
    )
    if closure > 1e-7 or bound_violation > 1e-7:
        raise AssertionError(f"Physical check failed: closure={closure}, bounds={bound_violation}")

    return dict(
        q_new=q_new, q4_new=q4_new, v_new=v_new, pred_new=pred_new,
        correction=correction_applied, raw_correction=correction,
        log_gate=log_gate, cosine=cosine_smooth, no_core_gate=no_core_gate,
        bprime_exchange_slope=d_e_b, event_gate=event,
        rmse_base=rmse_base, rmse_new=rmse_new,
        local_rmse_base=(None if local_rmse_base is None else local_rmse_base),
        local_rmse_new=(None if local_rmse_new is None else local_rmse_new),
        local_mask=local_mask, fraction=float(fraction), closure=closure,
        bound_violation=bound_violation,

    )
