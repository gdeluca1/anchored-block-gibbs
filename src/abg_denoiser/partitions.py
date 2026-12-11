def generate_block_partition(n_qubits, mode):
    """
    Generate the target blocks for the given mode. A custom block list can instead be defined.
    n_qubits (int): number of qubits
    mode (string): block mode from none, pairs, triplets, sixplets
    """
    if mode is None or mode == "none":
        return None
    if mode == "pairs":
        blocks = [(i, i + 1) for i in range(0, n_qubits - 1, 2)]
        if n_qubits % 2 == 1:
            blocks.append((n_qubits - 1,))
        return blocks
    if mode == "triplets":
        return [tuple(range(start, min(start + 3, n_qubits))) for start in range(0, n_qubits, 3)]
    if mode == "sixplets":
        return [tuple(range(start, min(start + 6, n_qubits))) for start in range(0, n_qubits, 6)]
    raise ValueError(f"Unknown block mode: {mode}")