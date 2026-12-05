def activation_memory(seq_len: int, batch: int, hidden: int, heads: int, layers: int, recompute: str) -> dict:
    """
    Returns the activation bytes kept for backward per layer and in total.
    """
    per_layer_bytes = 0
    match recompute:
        case "none":
            per_layer_bytes = 34 * seq_len * batch * hidden + 5 * heads * (seq_len ** 2) * batch
        case "selective":
            per_layer_bytes = 34 * seq_len * batch * hidden
        case "full":
            per_layer_bytes = 2 * seq_len * batch * hidden
    return {
        "per_layer_bytes": per_layer_bytes,
        "total_bytes": per_layer_bytes * layers
    }
            
