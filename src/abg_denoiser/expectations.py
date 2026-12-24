import numpy as np
import itertools

def exact_iqp_expectation(observable, gates, layer_thetas, phase_scale=2.0):
    """
    Exact Z-observable expectation for IQPopt generator-group gates:
      gates: list of generator groups, e.g. [[[0]], [[0, 1]], [[0, 1, 2]]]
      layer_thetas: list of 1D arrays/lists (one per layer), each matching len(gates)
    """
    obs_set = set(observable)

    # Collect (gate_qubits_tuple, total_theta_for_that_term) across all layers
    term_thetas = {}
    for params in layer_thetas:
        for gen_list, th in zip(gates, params, strict=True):
            if np.ndim(th) == 0:
                # Original convention: one scalar angle shared by all gates in gen_list
                for gq in gen_list:
                    key = tuple(sorted(int(q) for q in gq))
                    term_thetas[key] = term_thetas.get(key, 0.0) + float(th)
            else:
                # Per-gate angles: one angle per gate inside gen_list
                for gq, g_th in zip(gen_list, th, strict=True):
                    key = tuple(sorted(int(q) for q in gq))
                    term_thetas[key] = term_thetas.get(key, 0.0) + float(g_th)

    active_terms = [
        (gq, th) for gq, th in term_thetas.items() if len(obs_set.intersection(gq)) % 2 == 1
    ]
    if not active_terms:
        return 1.0

    v_eff = sorted({q for gq, _ in active_terms for q in gq})
    q_to_pos = {q: idx for idx, q in enumerate(v_eff)}
    m = len(v_eff)
    bits = (np.arange(1 << m, dtype=np.int32)[:, None] >> np.arange(m, dtype=np.int32)) & 1
    spins = 1 - 2 * bits

    phase = np.zeros(1 << m, dtype=float)
    for gq, th in active_terms:
        cols = [q_to_pos[q] for q in gq]
        phase += phase_scale * th * np.prod(spins[:, cols], axis=1)

    return float(np.mean(np.cos(phase)))

# Compute means of single and multi-qubit correlators across the input samples.
def get_sample_expectations(samples, coupling_keys):
    single = samples.mean(axis=0)
    corr = {k: np.prod(samples[:, list(k)], axis=1).mean() for k in coupling_keys}
    return single, corr

def exact_block_marginal(b_qubits, gates, layer_thetas):
    r"""
    Compute the exact expected marginal from the theoretical circuit.
    $$P(s_0, s_1, \dots, s_{k-1}) = \frac{1}{2^k} \sum_{\text{subset } S \subseteq \{0,\dots,k-1\}} 
    \langle Z_S \rangle \left(\prod_{i \in S} s_i\right)$$
    """
    # k is the number of qubits per block
    k = len(b_qubits)
    # Generate all possible spin configurations of that block. Shape (2**k, k)
    grid = np.array(list(itertools.product([-1, 1], repeat=k)))
    # Build full probability array (1 << k == 2**k)
    probs = np.zeros(1 << k, dtype=float)
    # r_size is the number of qubits per subset (0 through k for k qubits)
    for r_size in range(k + 1):
        # Look at all subsets of size r
        for local_idx in itertools.combinations(range(k), r_size):
            if r_size == 0:
                probs += 1.0
            else:
                # Want to look at the observables targeting the block indices of interest
                obs = tuple(b_qubits[i] for i in local_idx)
                # The second term is the product of the relevant spins. Can check latex formula in function comment.
                probs += exact_iqp_expectation(obs, gates, layer_thetas) * np.prod(grid[:, list(local_idx)], axis=1)
    probs = np.maximum(probs / (1 << k), 0.0)
    return probs / probs.sum()


def empirical_block_marginal(samples, b_qubits):
    """
    Calculate the number of samples for each spin configuration.
    Returns an array of length block size (len(b_qubits)) with each
    entry being the fraction of samples in that configuration, going from (-1, -1) to (+1, +1).
    """
    k = len(b_qubits)
    is_plus = (samples[:, list(b_qubits)] == 1).astype(int)
    # Creates the list [2**(k-1), ..., 2, 1]
    powers = 1 << np.arange(k - 1, -1, -1)
    return np.bincount(is_plus @ powers, minlength=1 << k) / len(samples)