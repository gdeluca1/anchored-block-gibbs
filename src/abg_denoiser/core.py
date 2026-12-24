from dataclasses import dataclass
import itertools
import numpy as np
from .expectations import exact_iqp_expectation, get_sample_expectations
from .partitions import generate_block_partition

def build_blocks(qpu_spins, blocks_spec=None, multi_keys=(), alpha_val=0.0, eps=1e-6):
    """
    Build precomputed block descriptors for block-Gibbs sampling and moment matching.

    Parameters
    ----------
    qpu_spins : array-like of shape (n_samples, n_spins)
        Spin array with entries in {-1, +1}.
    blocks_spec : sequence of qubit sequences or None
        User-defined blocks, e.g. [(0, 1), (2, 3, 4)]. If None, defaults to
        single-spin blocks [(0,), (1,), ..., (n_spins - 1,)].
    multi_keys : iterable of qubit tuples
        Multi-qubit coupling keys (length >= 2) to classify as internal or boundary.
    alpha_val : float
        Weight for the empirical QPU log-anchor bias (0.0 disables anchoring).
    eps : float
        Small floor inside log to avoid log(0).
    """
    spins_arr = np.asarray(qpu_spins, dtype=np.int8)
    if spins_arr.ndim != 2:
        raise ValueError(f"qpu_spins must be 2D (n_samples, n_spins), got shape {spins_arr.shape}")

    n_samples, n_spins = spins_arr.shape
    if n_samples == 0:
        raise ValueError("qpu_spins must have at least 1 sample")

    # Normalizes multi_keys into tuples to support either list or tuples as inputs.
    multi_keys = [tuple(sorted(int(q) for q in c)) for c in multi_keys]

    # If no block spec specified, use single-spin blocks
    if blocks_spec is None:
        block_tuples = [(q,) for q in range(n_spins)]
    else:
        block_tuples = []
        seen_qubits = set()
        for raw_block in blocks_spec:
            # Convert indices to ints
            b_tuple = tuple(int(q) for q in raw_block)
            # Verify non-empty
            if len(b_tuple) == 0:
                raise ValueError("Blocks cannot be empty")
            # Verify no duplicate spin indices
            if len(set(b_tuple)) != len(b_tuple):
                raise ValueError(f"Duplicate qubit inside block {b_tuple}")
            for q in b_tuple:
                # Verify non-negative and in-range
                if q < 0 or q >= n_spins:
                    raise ValueError(f"Qubit index {q} out of range for {n_spins} spins")
                # Gibbs sampling requires disjoint blocks
                if q in seen_qubits:
                    raise ValueError(f"Qubit {q} appears in more than one block")
                seen_qubits.add(q)
            block_tuples.append(b_tuple)

    powers_cache = {}
    blocks = []

    for b_qubits in block_tuples:
        k = len(b_qubits)
        b_set = set(b_qubits)
        # Used to translate from qubit column index to state column index
        q_to_local = {q: idx for idx, q in enumerate(b_qubits)}
        # All possible 2^k spin configurations for this block
        states = np.array(list(itertools.product([-1, 1], repeat=k)), dtype=np.int8)

        # Used to cache the lists [2**(k-1), ..., 2, 1]
        if k not in powers_cache:
            powers_cache[k] = 1 << np.arange(k - 1, -1, -1)
        # These lines convert the empirical frequency of each block spin configuration
        # into a log-anchor bias vector, weighted by the hardware anchor alpha_val.
        is_plus = (spins_arr[:, list(b_qubits)] == 1).astype(np.int32)
        counts = np.bincount(is_plus @ powers_cache[k], minlength=1 << k)
        log_anchor = float(alpha_val) * np.log(counts / n_samples + eps)

        # Couplings wholly inside the block set
        internal_couplings = [c for c in multi_keys if set(c).issubset(b_set)]
        # Couplings which are partially inside and partially outside the block set
        boundary_couplings = []
        for c in multi_keys:
            inter = [q for q in c if q in b_set]
            ext = tuple(q for q in c if q not in b_set)
            if inter and ext:
                local_cols = [q_to_local[q] for q in inter]
                local_parity = np.prod(states[:, local_cols], axis=1).astype(float)
                boundary_couplings.append((c, local_parity, ext))

        # Construct phi, the feature matrix for this block.
        # One row per spin configuration, one column per spin + internal couplings
        feature_cols = [states[:, pos].astype(float) for pos in range(k)]
        for c in internal_couplings:
            local_cols = [q_to_local[q] for q in c]
            feature_cols.append(np.prod(states[:, local_cols], axis=1).astype(float))

        phi = np.column_stack(feature_cols) if feature_cols else np.zeros((1 << k, 0), dtype=float)

        blocks.append({
            "qubits": b_qubits,
            "qubits_arr": np.array(b_qubits, dtype=int),
            "k": k,
            "states_grid": states,
            "log_anchor": log_anchor,
            "internal_couplings": internal_couplings,
            "boundary_couplings": boundary_couplings,
            "phi": phi,
        })

    return blocks

def block_gibbs_sample(h, couplings, blocks, n_spins, n_samples=4000, burn_in=40, use_anchor=True, seed=27):
    """
    Runs Markov chain sweeps across the blocks. Computes the log-weight (logit) of all candidate spin states
    for that block, given the current state of the rest of the spins. Draws a new block state from the resulting
    conditional distribution.
    h (array-like or dict): single-qubit bias weights keyed by qubit index q
    couplings (dict): multi-qubit interaction weights keyed by coupling tuple c
    blocks (list of dicts): precomputed block descriptions returned by build_blocks
    n_spins (int): total number of qubits/spins in the full state vector x
    n_samples (int): number of post-burn-in spin configurations to collect and return in chain
    burn_in (int): number of initial warm-up sweeps discarded before recording samples - reduced to 1 if no boundary couplings
    use_anchor (bool): Whether to add each block's precomputed hardware log_anchor bias to the state logits during sampling
    seed (int): seed for rng initialization
    """
    rng = np.random.default_rng(seed)
    # Current spin configuration of all n_spins qubits
    x = rng.choice([-1, 1], size=n_spins).astype(np.int8)
    # Will store kept samples after burn-in
    chain = np.empty((n_samples, n_spins), dtype=np.int8) 
    # For each block, build a 1D weight vector matching the columns of phi 
    # (first single-qubit biases then internal couplings).
    block_thetas = [
        np.array([h[q] for q in blk["qubits"]] + [couplings[c] for c in blk["internal_couplings"]], dtype=float)
        for blk in blocks
    ]
    # For each block's boundary couplings, look up the coupling weight once in advance
    block_bnd = [
        [(couplings[c], local_parity, ext_qs) for c, local_parity, ext_qs in blk["boundary_couplings"]]
        for blk in blocks
    ]
    # Burn-in can shorten to 1 if there are no boundary couplings
    # (i.e., blocks don't depend on each other's current state during a sweep)
    eff_burn_in = burn_in if any(block_bnd) else 1
    total_sweeps = n_samples + eff_burn_in
    # Pre-draws all uniform random numbers in [0,1)
    # One draw per block update per sweep
    u_rand = rng.random((total_sweeps, len(blocks)))

    for sweep in range(total_sweeps):
        u_row = u_rand[sweep]
        for b_idx, (blk, theta_b, bnd_list) in enumerate(zip(blocks, block_thetas, block_bnd)):
            # Build a length 2^k initial local log-weight vector for each candidate spin configuration
            logits = blk["phi"] @ theta_b
            if use_anchor:
                # Adds the empirical QPU log-anchor bias
                logits = logits + blk["log_anchor"]
            # Handle boundary couplings
            for j_c, local_parity, ext_qs in bnd_list:
                # Multiply the current spins x on the qubits outside the block
                ext_prod = x[ext_qs[0]] if len(ext_qs) == 1 else int(np.prod(x[list(ext_qs)]))
                # Add the coupling's contribution to each candidate state's log-weight
                logits = logits + (j_c * ext_prod) * local_parity

            # Shifts all logits to have max value 0.0. 
            # All probs are proportional to e^logit, so a constant subtraction leaves the
            # probabilities unchanged, while preventing overflow to infinity
            logits -= np.max(logits)
            # Compute unnormalized cumulative weights across the 2^k states
            cdf = np.cumsum(np.exp(logits))
            # Pick a random index 0..2**k -1, proportional to exp(logits)
            # using the uniform draw u_row[b_idx].
            # cdf[-1] is the total unnormalized partition weight Z_b
            choice_idx = int(np.searchsorted(cdf, u_row[b_idx] * cdf[-1]))
            # Write the chosen k-spin configuration back into x so later blocks in the
            # same sweep can see the updated spins.
            x[blk["qubits_arr"]] = blk["states_grid"][choice_idx]

        # Only store in chain after burn-in finishes.
        if sweep >= eff_burn_in:
            chain[sweep - eff_burn_in] = x
    return chain

def learn_block_gibbs(single_target, corr_target, blocks, n_spins, lr=0.25, epochs=50, train_samples=700, use_anchor=True, seed=27):
    """
    Find the single-qubit biases (h_guess) and multi-qubit coupling weights (couplings_guess)
    so that the Gibbs sampler's expectation values match the target expectations 
    (single_target and corr_target) from the noiseless IQP circuit.
    The core update rule is moment matching (i.e., gradient ascent on log-likelihood)
    weight <- weight + lr * (target expectation - model expectation)
    single_target (array like of shape (n_spins,)): target single-spin expectations
    corr_target (dict): maps coupling tuples to target expectation values
    blocks (list of dicts): precomputed block descriptions returned by build_blocks
    n_spins (int): total number of qubits/spins in the full state vector
    lr (float): learning rate
    epochs (int): number of epochs for Gibbs sampling
    train_samples (int): number of samples for empirical estimation of h and couplings guesses
    use_anchor (bool): Whether to add each block's precomputed hardware log_anchor bias to the state logits during sampling
    seed (int): seed for rng initialization
    
    """
    h_guess = np.zeros(n_spins, dtype=float)
    # Ensure it is a float NumPy array
    single_target = np.asarray(single_target, dtype=float)
    couplings_guess = {c: 0.0 for c in corr_target}
    has_boundary = any(blk["boundary_couplings"] for blk in blocks)

    # Decoupled blocks - exact expectations
    if not has_boundary:
        for _ in range(epochs):
            for blk in blocks:
                theta_b = np.array(
                    [h_guess[q] for q in blk["qubits"]] +
                    [couplings_guess[c] for c in blk["internal_couplings"]], dtype=float
                )
                logits = blk["phi"] @ theta_b + (blk["log_anchor"] if use_anchor else 0.0)
                logits -= np.max(logits)
                # Exact probability distribution over all 2^k states of blk
                probs = np.exp(logits)
                probs /= np.sum(probs)
                # exact expectation of every column in phi
                exp_vec = probs @ blk["phi"]
                k = blk["k"]
                # Nudge each weight by lr * (target - model expectation)
                for pos, q in enumerate(blk["qubits"]):
                    h_guess[q] += lr * (single_target[q] - exp_vec[pos])
                for c_idx, c in enumerate(blk["internal_couplings"]):
                    couplings_guess[c] += lr * (corr_target[c] - exp_vec[k + c_idx])
    # Coupled blocks - Monte Carlo expectations
    else:
        all_keys = list(couplings_guess.keys())
        for ep in range(epochs):
            # Decay lr slightly in each epoch to smooth out sampling noise as weights settle
            step_lr = lr * (0.985 ** ep)
            # Draw train_samples spins using the current h_guess and couplings_guess
            samples = block_gibbs_sample(
                h_guess, couplings_guess, blocks, n_spins, n_samples=train_samples, burn_in=15, use_anchor=use_anchor, 
                seed=(seed + ep) if seed is not None else None
            )
            # Measure empirical single- and multi-spin expectations from those samples
            single_est, corr_est = get_sample_expectations(samples, all_keys)
            # Update guesses using those estimates
            h_guess += step_lr * (single_target - single_est)
            for c in couplings_guess:
                couplings_guess[c] += step_lr * (corr_target[c] - corr_est[c])

    return h_guess, couplings_guess

@dataclass
class DenoiseResult:
    spins: np.ndarray
    bitstrings: np.ndarray
    alpha: float
    h: np.ndarray
    couplings: dict


class AnchoredBlockGibbsDenoiser:
    """High-level interface for denoising IQP circuit samples with an Anchored Block Gibbs model."""

    def __init__(self, block_mode="triplets", alpha=None, lr=0.25, epochs=50, train_samples=700, burn_in=40, seed=27):
        """
        block_mode (string): target block structure from none, pairs, triplets, sixplets
        alpha (float): optional anchor (if not set, computed using least squares)
        lr (float): learning rate
        epochs (int): number of epochs to run the Gibbs sampling
        train_samples (int): number of samples for empirical estimation of h and couplings guesses
        burn_in (int): number of iterations to burn_in the Gibbs sampling
        seed (int): seed for random number generator
        """
        self.block_mode = block_mode
        self.alpha = alpha
        self.lr = lr
        self.epochs = epochs
        self.train_samples = train_samples
        self.burn_in = burn_in
        self.seed = seed

    def denoise(self, qpu_samples, gates, layer_thetas, n_output_samples=None, input_format="bits") -> DenoiseResult:
        """
        Denoises the input QPU samples using an adaptive least squares anchor and returns new output samples
        qpu_samples (ndarray): either bits or spins array of shape (n_samples, n_spins)
        gates: a list of index lists (i.e., generator groups) representing the RZ, ZZ, and ZZZ gates
        layer_thetas: a list of lists. One outer list per layer, one theta per inner list value.
        n_output_samples (int): the number of output samples; defaults to number of input samples
        """
        arr = np.asarray(qpu_samples, dtype=np.int8)
        if input_format == "bits":
            spins = (1 - 2 * arr).astype(np.int8)
        elif input_format == "spins":
            spins = arr
        else:
            raise ValueError("input_format must be 'spins' or 'bits'")

        n_samples, n_qubits = spins.shape
        n_out = n_output_samples or n_samples

        multi_keys = sorted({
            tuple(sorted(int(q) for q in gq))
            for gen_group in gates
            for gq in gen_group
            if len(gq) > 1
        })

        # Target expectations from noiseless IQP circuit
        single_target = np.array(
            [exact_iqp_expectation((i,), gates, layer_thetas) for i in range(n_qubits)],
            dtype=float,
        )
        corr_target = {
            k: exact_iqp_expectation(k, gates, layer_thetas) for k in multi_keys
        }

        # If alpha is not passed in, compute it using least squares
        if self.alpha is None:
            _, corr_qpu = get_sample_expectations(spins, multi_keys)
            num = sum(corr_target[k] * corr_qpu[k] for k in multi_keys)
            den = sum(corr_target[k] ** 2 for k in multi_keys)
            alpha_val = float(np.clip(num / den, 0.0, 1.0)) if den > 1e-12 else 0.0
        else:
            alpha_val = float(self.alpha)

        # Generate the block spec according to the input mode.
        blocks_spec = (
            generate_block_partition(n_qubits, self.block_mode)
            if isinstance(self.block_mode, str)
            else self.block_mode
        )

        use_anchor = alpha_val > 0.0
        blocks = build_blocks(spins, blocks_spec=blocks_spec, multi_keys=multi_keys, alpha_val=alpha_val)
        # Learn the target single-qubit biases and multi-qubit weights for Gibbs sampling
        h_est, c_est = learn_block_gibbs(
            single_target, corr_target, blocks, n_qubits,
            lr=self.lr, epochs=self.epochs, train_samples=self.train_samples,
            use_anchor=use_anchor, seed=self.seed
        )
        # Perform the ABG denoising
        denoised_spins = block_gibbs_sample(
            h_est, c_est, blocks, n_qubits,
            n_samples=n_out, burn_in=self.burn_in,
            use_anchor=use_anchor, seed=self.seed
        )

        return DenoiseResult(
            spins=denoised_spins,
            bitstrings=((1 - denoised_spins) // 2).astype(np.int8),
            alpha=alpha_val,
            h=h_est,
            couplings=c_est,
        )