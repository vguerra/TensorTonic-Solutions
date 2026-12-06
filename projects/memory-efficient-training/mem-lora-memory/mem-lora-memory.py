def lora_memory(base_params: int, adapted_shapes: list[list[int]], rank: int, base_bytes_per_param: float) -> dict:
    """
    Returns the trainable parameter count, its fraction, and the memory of full and LoRA fine-tuning.
    """
    p_parameters = rank * sum([out_features + in_features for (out_features, in_features) in adapted_shapes])

    full_finetune_bytes = 16 * base_params
    lora_bytes_counts = int(base_params * base_bytes_per_param) + p_parameters * 16
    
    return {
        "trainable_params": p_parameters,
        "trainable_fraction": p_parameters /base_params,
        "full_finetune_bytes": full_finetune_bytes,
        "lora_bytes": lora_bytes_counts
    }
