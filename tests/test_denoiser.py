import numpy as np
from abg_denoiser import (
    AnchoredBlockGibbsDenoiser,
    exact_block_marginal,
    empirical_block_marginal,
    compute_ess_ratio,
)

def _sample_exact_iqp(gates, layer_thetas, n_qubits, n_samples, seed=0):
    """Draw exact noiseless bitstrings for a small IQP circuit via exact marginals."""
    rng = np.random.default_rng(seed)
    all_qubits = tuple(range(n_qubits))
    probs = exact_block_marginal(all_qubits, gates, layer_thetas)
    states_idx = rng.choice(1 << n_qubits, size=n_samples, p=probs)
    bits = ((states_idx[:, None] >> np.arange(n_qubits - 1, -1, -1)) & 1).astype(np.int8)
    return bits

def test_end_to_end_denoising():
    n_qubits = 4
    gates = [
        [[0], [1], [2], [3]],
        [[0, 1], [1, 2], [2, 3]],
        [[0, 1, 2]],
    ]
    layer_thetas = [[0.2, -0.15, 0.3, -0.1, 0.25, -0.2, 0.18, 0.12]]

    # 1. Generate noiseless reference samples & add 30% depolarizing noise
    clean_bits = _sample_exact_iqp(gates, layer_thetas, n_qubits, n_samples=4000, seed=10)
    rng = np.random.default_rng(99)
    noise_mask = rng.random(clean_bits.shape) < 0.15
    noisy_bits = np.bitwise_xor(clean_bits, noise_mask.astype(np.int8))

    # 2. Run AnchoredBlockGibbsDenoiser
    denoiser = AnchoredBlockGibbsDenoiser(block_mode="pairs", epochs=40, seed=27)
    result = denoiser.denoise(noisy_bits, gates=gates, layer_thetas=layer_thetas, input_format="bits")

    assert result.bitstrings.shape == noisy_bits.shape
    assert 0.0 < result.alpha < 1.0

    # 3. Verify denoised distribution is closer to exact marginal than noisy input
    exact_p = exact_block_marginal((0, 1, 2, 3), gates, layer_thetas)
    noisy_p = empirical_block_marginal(1 - 2 * noisy_bits, (0, 1, 2, 3))
    denoised_p = empirical_block_marginal(result.spins, (0, 1, 2, 3))

    tvd_noisy = 0.5 * np.sum(np.abs(exact_p - noisy_p))
    tvd_denoised = 0.5 * np.sum(np.abs(exact_p - denoised_p))
    assert tvd_denoised < tvd_noisy, f"Expected TVD improvement, got {tvd_denoised:.4f} vs {tvd_noisy:.4f}"

    # 4. Verify ESS ratio runs cleanly
    ess = compute_ess_ratio(result.spins, [(0,), (0, 1), (0, 1, 2)])
    assert 0.0 < ess <= 1.0

if __name__ == "__main__":
    test_end_to_end_denoising()
    print("All tests passed!")