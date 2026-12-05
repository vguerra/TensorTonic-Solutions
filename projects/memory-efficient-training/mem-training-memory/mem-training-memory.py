def training_memory(num_params: int, setup: str) -> dict:
    """
    Returns the bytes of weights, gradients, optimizer state, and their total.
    """
    match setup:
        case "fp32_sgd":
            w, g, o = 4, 4, 0
        case "fp32_momentum":
            w, g, o = 4, 4, 4
        case "fp32_adam":
            w, g, o = 4, 4, 8
        case "mixed_adam":
            w, g, o = 2, 2, 12
        case "frozen_bf16":
            w, g, o = 2, 0, 0

    return {
        "weights": num_params * w,
        "gradients": num_params * g,
        "optimizer": num_params * o,
        "total": num_params * (w + g + o)
    }
            
            
            
            
