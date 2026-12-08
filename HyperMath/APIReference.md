# HyperMath quick reference

## Tensors
- Create: `new Tensor<float>(new float[]{...}, new int[]{rows, cols})`
- Zeros/ones: `Tensor<float>.Zeros(new int[]{...})`, `Tensor<float>.Ones(new int[]{...})`
- Shape/size: `tensor.Shape`, `tensor.TotalSize`
- Indexing: `tensor[row, col]` (get/set)
- Views: `Slice(...)`, `Transpose(...)` may return views (offset/strides preserved by audited ops).

## Ops (common)
- Elementwise: `Add/Subtract/Multiply/Divide` (and `+ - * /`)
- Scalar: `AddScalar/SubtractScalar/MultiplyScalar/DivideScalar`
- In-place: `AddInPlace/SubtractInPlace/MultiplyInPlace/DivideInPlace`, `AddScaledInPlace/SubtractScaledInPlace`
- Reductions: `Sum() / Mean() / Max() / Min()`, axis variants where implemented
- MatMul: `a.MatMul(b)` (2D/1D cases supported; contiguous fast paths used when possible)

## Losses
```csharp
var lossFn = new CategoricalCrossEntropyLoss<float>(axis: -1); // logits by default
float loss = lossFn.ComputeLoss(predLogits, oneHotTarget, fromLogits: true);
Tensor<float> grad = lossFn.ComputeGradient(predLogits, oneHotTarget, fromLogits: true);
```
- Use same `fromLogits` for loss and gradient.
- BCE: `new BinaryCrossEntropyLoss<float>()` (mean over total elements).

## Activations
```csharp
var act = new ReLUActivation<float>();
var y = act.Forward(x);
var dx = act.Backward(x, gradY);
```

## Initializers
```csharp
new NormalInitializer<float>()            // mean=0, stddev=1
new NormalInitializer<float>(0f, 0.02f)  // explicit
new XavierInitializer<float>()           // Glorot uniform
new HeInitializer<float>()               // He init
```

## Notes
- For classification, prefer logits + CE/CCE (`fromLogits:true`).
- View/stride-aware ops are tested for common cases, but avoid assuming every op is fully optimized for all strided layouts.
