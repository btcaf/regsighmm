import numpy as np
from numba import njit

NEG_INF = -np.inf


@njit(cache=True)
def e_step(observations, region_transitions, start_prob, region_to_mutation_emissions,
           gamma, trans_counts, start_counts):
    """
    Parameters
    ----------
    observations : int64[n]
        Observed mutation-type indices ``x_0, ..., x_{n-1}``.
    region_transitions : float64[R, R]
        Linear-space transition matrix ``T = (t_{kl})``.
    start_prob : float64[R]
        Linear-space initial region distribution ``pi = (pi_k)``.
    region_to_mutation_emissions : float64[R, A]
        Linear-space marginalized emission matrix ``hat_E = E P = (hat_e_{ka})``.
    gamma : float64[R, A]
        Accumulated in place (``+=``) with ``Gamma_{ka} = sum_t gamma_t(k) 1{x_t = a}``.
    trans_counts : float64[R, R]
        Accumulated in place (``+=``) with ``bar{C}_{kl} = sum_t xi_t(k, l)``.
    start_counts : float64[R]
        Accumulated in place (``+=``) with ``bar{C}_k^{start} = gamma_0(k)``.

    Returns
    -------
    log_prob : float
        Sequence log-likelihood ``log P(X | theta) = sum_t log c_t`` (if ``-inf``, then
        ``gamma``, ``trans_counts``, and ``start_counts`` are left untouched).
    """
    n = observations.shape[0]
    R = region_transitions.shape[0]

    f = np.empty((n, R))  # scaled forward probabilities hat_f_{t, k}
    c = np.empty(n)       # forward normalization constants c_t

    log_prob = 0.0

    # Forward pass
    x0 = observations[0]
    c0 = 0.0
    for k in range(R):
        v = start_prob[k] * region_to_mutation_emissions[k, x0]
        f[0, k] = v
        c0 += v
    if c0 <= 0.0:
        return NEG_INF
    c[0] = c0
    inv_c0 = 1.0 / c0
    log_prob += np.log(c0)
    for k in range(R):
        f[0, k] *= inv_c0

    for t in range(1, n):
        xt = observations[t]
        ct = 0.0
        for k in range(R):
            acc = 0.0
            for l in range(R):
                acc += f[t - 1, l] * region_transitions[l, k]
            v = acc * region_to_mutation_emissions[k, xt]
            f[t, k] = v
            ct += v
        if ct <= 0.0:
            return NEG_INF
        c[t] = ct
        inv_ct = 1.0 / ct
        log_prob += np.log(ct)
        for k in range(R):
            f[t, k] *= inv_ct

    # Fused backward pass + accumulation of bar{C}_{kl} and Gamma_{ka}.
    b_cur = np.ones(R)
    b_prev = np.empty(R)
    eb = np.empty(R)

    x_last = observations[n - 1]
    for k in range(R):
        gamma[k, x_last] += f[n - 1, k]

    for t in range(n - 2, -1, -1):
        x_next = observations[t + 1]
        inv_c_next = 1.0 / c[t + 1]
        for l in range(R):
            eb[l] = (region_to_mutation_emissions[l, x_next] * inv_c_next) * b_cur[l]
        for k in range(R):
            acc = 0.0
            f_tk = f[t, k]
            for l in range(R):
                w = region_transitions[k, l] * eb[l]
                acc += w
                trans_counts[k, l] += f_tk * w
            b_prev[k] = acc
        b_cur, b_prev = b_prev, b_cur
        xt = observations[t]
        for k in range(R):
            gamma[k, xt] += f[t, k] * b_cur[k]

    for k in range(R):
        start_counts[k] += f[0, k] * b_cur[k]

    return log_prob


@njit(cache=True)
def _counts_from_gamma(gamma, log_hat_e, log_signature_emissions, log_signatures,
                       emission_counts, signature_counts):
    """
    Parameters
    ----------
    gamma : float64[R, A]
        Aggregated state posteriors ``Gamma_{ka}`` accumulated by ``e_step``.
    log_hat_e : float64[R, A]
        Log marginalized emissions ``log hat_e_{ka}``.
    log_signature_emissions : float64[R, Z]
        Log region-to-signature emission matrix ``log e_{kz}``.
    log_signatures : float64[Z, A]
        Log signature matrix ``log p_{za}``.
    emission_counts : float64[R, Z]
        Accumulated in place (``+=``) with ``bar{C}_{kz}``; caller must zero before use.
    signature_counts : float64[Z, A]
        Accumulated in place (``+=``) with ``bar{C}_{za}``; caller must zero before use.
    """
    R, A = gamma.shape
    Z = log_signatures.shape[0]
    for k in range(R):
        for a in range(A):
            g = gamma[k, a]
            if g == 0.0:
                continue
            common = np.log(g) - log_hat_e[k, a]
            for z in range(Z):
                val = np.exp(common + log_signature_emissions[k, z]
                             + log_signatures[z, a])
                emission_counts[k, z] += val
                signature_counts[z, a] += val


@njit(cache=True)
def viterbi(observations, log_trans, log_emit, log_start):
    """
    Parameters
    ----------
    observations : int64[n]
        Observed emission indices ``x_0, ..., x_{n-1}``.
    log_trans : float64[Q, Q]
        Log transition matrix ``log t_{lk} = log P(S_{t+1} = k | S_t = l)``.
    log_emit : float64[Q, A]
        Log emission matrix ``log e_{ka} = log P(X_t = A_a | S_t = k)``
        (for RegSigHMM region decoding, ``log hat_E``).
    log_start : float64[Q]
        Log initial state distribution ``log pi_k = log P(S_0 = k)``.

    Returns
    -------
    path : int64[n]
        Most likely state sequence ``(s_0, ..., s_{n-1})``.
    """
    n = observations.shape[0]
    Q = log_trans.shape[0]

    v = np.full((n, Q), NEG_INF)
    bt = np.zeros((n, Q), dtype=np.int64)

    x0 = observations[0]
    for k in range(Q):
        v[0, k] = log_start[k] + log_emit[k, x0]

    for t in range(1, n):
        xt = observations[t]
        for k in range(Q):
            best_val = NEG_INF
            best_l = 0
            for l in range(Q):
                val = v[t - 1, l] + log_trans[l, k]
                if val > best_val:
                    best_val = val
                    best_l = l
            v[t, k] = best_val + log_emit[k, xt]
            bt[t, k] = best_l

    path = np.zeros(n, dtype=np.int64)
    best_val = NEG_INF
    best_k = 0
    for k in range(Q):
        if v[n - 1, k] > best_val:
            best_val = v[n - 1, k]
            best_k = k
    path[n - 1] = best_k
    for t in range(n - 2, -1, -1):
        path[t] = bt[t + 1, path[t + 1]]

    return path


@njit(cache=True)
def joint_viterbi(observations, log_trans, log_emis, log_sigs, log_start):
    """
    Parameters
    ----------
    observations : int64[n]
        Observed mutation-type indices ``x_0, ..., x_{n-1}``.
    log_trans : float64[R, R]
        Log region transition matrix ``log t_{lk}``.
    log_emis : float64[R, Z]
        Log region-to-signature emission matrix ``log e_{kz}``.
    log_sigs : float64[Z, A]
        Log signature matrix ``log p_{za} = log p_z(A_a)``.
    log_start : float64[R]
        Log initial region distribution ``log pi_k``.

    Returns
    -------
    regions : int64[n]
        Most likely joint region sequence ``(s_0, ..., s_{n-1})``.
    signatures : int64[n]
        Most likely joint signature sequence ``(z_0, ..., z_{n-1})``.
    """
    n = observations.shape[0]
    R, Z = log_emis.shape

    prev = np.empty((R, Z))
    cur = np.empty((R, Z))
    mu = np.empty(R)
    bt_w = np.zeros((n, R), dtype=np.int64)
    bt_l = np.zeros((n, R), dtype=np.int64)

    x0 = observations[0]
    for k in range(R):
        for z in range(Z):
            prev[k, z] = log_start[k] + log_emis[k, z] + log_sigs[z, x0]

    for t in range(1, n):
        xt = observations[t]
        for l in range(R):
            best_val = NEG_INF
            best_w = 0
            for w in range(Z):
                if prev[l, w] > best_val:
                    best_val = prev[l, w]
                    best_w = w
            mu[l] = best_val
            bt_w[t, l] = best_w
        for k in range(R):
            best_val = NEG_INF
            best_l = 0
            for l in range(R):
                val = mu[l] + log_trans[l, k]
                if val > best_val:
                    best_val = val
                    best_l = l
            bt_l[t, k] = best_l
            for z in range(Z):
                cur[k, z] = best_val + log_emis[k, z] + log_sigs[z, xt]
        prev, cur = cur, prev

    regions = np.zeros(n, dtype=np.int64)
    signatures = np.zeros(n, dtype=np.int64)
    best_val = NEG_INF
    for k in range(R):
        for z in range(Z):
            if prev[k, z] > best_val:
                best_val = prev[k, z]
                regions[n - 1] = k
                signatures[n - 1] = z
    for t in range(n - 1, 0, -1):
        l = bt_l[t, regions[t]]
        regions[t - 1] = l
        signatures[t - 1] = bt_w[t, l]

    return regions, signatures
