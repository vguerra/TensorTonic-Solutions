## Model states

Every trainable parameter needs its value, its gradient, and the optimizer's memory of it. Adam remembers two numbers per parameter, which is why the optimizer is often the largest of the three.

## Why mixed precision is still 16 bytes

Mixed precision speeds up the math by using 16-bit weights and gradients, but small updates would be lost if the weights were only stored in 16 bits. So a 32-bit master copy is kept for the update, alongside Adam's two 32-bit averages.