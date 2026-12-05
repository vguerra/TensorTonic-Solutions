def plan_checkpoints(n_layers: int, layer_bytes: int, boundary_bytes: int, budget_bytes: int) -> dict:
    """
    Returns the best segment length, the stored inputs, the peak bytes, and whether it fits.
    """
    import math

    best_k = 0
    best_peak = n_layers * layer_bytes
    for k in range(1, n_layers + 1):
        pk = math.ceil(n_layers / k) * boundary_bytes + k * layer_bytes
        if pk < best_peak:
            best_k = k
            best_peak = pk
    stored_inputs = list(range(0, n_layers, best_k)) if best_k > 0 else []
    fits = best_peak <= budget_bytes
            
    return {
        "segment_length": best_k,
        "stored_inputs": stored_inputs,
        "peak_bytes": best_peak,
        "fits": fits
    }
