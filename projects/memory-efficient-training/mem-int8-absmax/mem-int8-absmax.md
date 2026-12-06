## Why quantize

Inference and LoRA fine-tuning keep the base weights frozen, so they only need to be read, not updated. Storing them in 8 bits instead of 32 cuts their memory by 4, at the cost of a small rounding error.

## Why outliers hurt

The scale is set by the largest value in the group. One value 20 times larger than the rest makes the scale 20 times coarser, and most small weights round to just a handful of codes or to zero. LLM.int8() found such large values appear in big transformers; giving each row or each block its own scale contains the damage.