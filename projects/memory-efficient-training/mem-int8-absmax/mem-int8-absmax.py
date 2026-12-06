import torch


def quantize_int8(weight: torch.Tensor, granularity: str, block_size: int) -> dict:
    """
    Returns the int8 values, the scales, and the dequantized weight.
    """
    rows, cols = weight.size(0), weight.size(1)
    match granularity:
        case "tensor":
            groups, values = 1, cols * rows
            scale_shape = (1,)
        case "row":
            groups, values = rows, cols
            scale_shape = (rows,)
        case "block":
            groups, values = rows * cols // block_size , block_size
            scale_shape = (rows, cols // block_size)

    r_weight = weight.reshape((groups, values))
    scale = r_weight.abs().amax(dim=1, keepdim=True) / 127
    scale = torch.where(scale == 0., 1.0, scale)
    q =  torch.clamp(torch.round(r_weight / scale), -127, 127).to(torch.int8)
    dequantized = q * scale
    
    return {
        "q": q.reshape(rows, cols),
        "scales": scale.reshape(scale_shape),
        "dequantized": dequantized.reshape(rows, cols)
    }
