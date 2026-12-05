## Why activations are kept

The gradient of a linear layer's weight needs that layer's input, and the gradient through GELU needs GELU's input. So the forward pass leaves these tensors behind until the backward pass uses them.

## Recomputation

If you throw a tensor away, you can rebuild it later by running that part of the forward pass again. Selective recomputation rebuilds only the attention scores, which are large but cheap to compute. Full recomputation rebuilds everything inside a layer.