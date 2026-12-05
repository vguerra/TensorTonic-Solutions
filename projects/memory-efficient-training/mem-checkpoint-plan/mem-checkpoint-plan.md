## Trading compute for memory

A checkpointed network runs the forward pass about twice, once normally and once more, piece by piece, during the backward pass. In return it keeps only a few tensors alive at a time.

## The square-root rule

If every stored input costs as much as a layer, storing n / k inputs and rebuilding k layers costs n / k + k layers, which is smallest when k is the square root of n. A 100-layer network then needs about 20 layers of memory instead of 100.