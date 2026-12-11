# Anchored Block Gibbs (ABG) Denoising for IQP Circuits

Classical post-processing error mitigation for Instantaneous Quantum Polynomial (IQP) circuits and IQP Quantum Circuit Born Machines (QCBMs) using **Anchored Block Gibbs (ABG) denoising** with moment matching.

Given noisy hardware samples and the circuit's gate/parameter specification, this package fits a classical Boltzmann distribution over disjoint qubit blocks (single spins, pairs, triplets, sixplets, or custom partitions), adaptively anchored to the empirical QPU distribution, and generates denoised spin/bitstring samples.

---

## Installation

Clone the repository and install the package locally:

```bash
git clone [https://github.com/gdeluca1/anchored-block-gibbs.git](https://github.com/gdeluca1/anchored-block-gibbs.git)
cd anchored-block-gibbs
pip install -e .