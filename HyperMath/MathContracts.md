# HyperMath contracts (current)

## Loss / gradient contract
- `ComputeLoss(pred, target, fromLogits=true)` and `ComputeGradient(pred, target, fromLogits=true)` must use the **same `fromLogits` mode**.
- `fromLogits=true`: `pred` is logits.
  - `BinaryCrossEntropyLoss`: applies sigmoid internally; gradient is dL/dz for logits.
  - `CrossEntropyLoss` / `CategoricalCrossEntropyLoss`: apply softmax internally; gradient is `(softmax(logits)-y)/N` (mean over batch).
- `fromLogits=false`: `pred` is probabilities (already in [0,1], rows sum to 1 for CE/CCE as applicable); gradient is dL/dp.
- `BinaryCrossEntropyLoss` normalizes by **total elements** (standard mean). Class weights apply per element (`posWeight`/`negWeight`).

## Activations
- `Forward(input)` returns activation output.
- `Backward(input, gradOutput)` returns gradient w.r.t. input (uses cached forward output where needed).
- Use logits + CE/CCE losses for classification; avoid applying Softmax then CE-from-logits.

## Initializers
- `NormalInitializer()` => standard normal (`mean=0, stddev=1`).
- `NormalInitializer(mean, stddev)` => explicit values (`stddev=0` is allowed for constant fill).
- `XavierInitializer` => Glorot/Xavier uniform (`limit = sqrt(6/(fanIn+fanOut))`).
- `HeInitializer` => He normal/uniform behavior as implemented.

## Tensor view/stride notes
- Tensors may be views (offset/strides). Contiguous row-major fast paths are used when possible; non-contiguous paths are supported for audited ops.
- When adding new tensor ops, handle `offset` and non-contiguous strides (or materialize explicitly).
