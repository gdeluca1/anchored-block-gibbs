import numpy as np

def compute_ess_ratio(samples, observables):
    """Mean Effective Sample Size ratio (N_eff / S) across spin-product observables."""
    if not observables:
        return 1.0
    n_s = len(samples)
    # Ensure that max lag is always at least 1.
    if n_s < 4:
        return 1.0
    # Want to cap how far back in chain length to look, and cap at 25% to avoid
    # noisy tail lags dominating.
    max_lag = min(100, n_s // 4)
    ratios = []

    for obs in observables:
        cols = list(obs)
        # Computes the spin product of the relevant qubits for every sample.
        series = np.prod(samples[:, cols], axis=1).astype(float)
        # Center series around 0.
        series -= np.mean(series)
        # If variance is near 0, autocorrelaion isn't well-defined, so record 1.0.
        var = np.var(series)
        if var < 1e-12:
            ratios.append(1.0)
            continue

        # tau is integrated autocorrelation time, starting at 1.0.
        tau = 1.0
        # For each step, measure how strongly the previous and next values correlate 
        for lag in range(1, max_lag):
            ac = np.mean(series[:-lag] * series[lag:]) / var
            # Standard cutoff to avoid noisy negative tails.
            if ac <= 0.0:
                break
            tau += 2.0 * ac
        ratios.append(1.0 / tau)

    return float(np.mean(ratios))

def empirical_mmd2_by_scale(X, Y, sigmas):
    """Unbiased multi-scale RBF MMD^2 between sample sets X and Y."""
    X_f = np.asarray(X, dtype=np.float32)
    Y_f = np.asarray(Y, dtype=np.float32)
    d_xx = np.sum((X_f[:, None, :] - X_f[None, :, :]) ** 2, axis=-1)
    d_yy = np.sum((Y_f[:, None, :] - Y_f[None, :, :]) ** 2, axis=-1)
    d_xy = np.sum((X_f[:, None, :] - Y_f[None, :, :]) ** 2, axis=-1)

    m, n = len(X_f), len(Y_f)
    per_scale = []
    for s in sigmas:
        gamma = 1.0 / (2.0 * (float(s) ** 2))
        k_xx = (np.sum(np.exp(-gamma * d_xx)) - m) / (m * (m - 1))
        k_yy = (np.sum(np.exp(-gamma * d_yy)) - n) / (n * (n - 1))
        k_xy = np.mean(np.exp(-gamma * d_xy))
        per_scale.append(float(k_xx + k_yy - 2.0 * k_xy))
    return float(np.mean(per_scale)), per_scale