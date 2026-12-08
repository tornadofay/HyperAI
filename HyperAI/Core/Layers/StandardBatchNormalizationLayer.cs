using HyperAI.Core.Data.Layers;
using HyperMath.src.Core.Optimizers;
using HyperMath.src.Core.Tensor;
using Microsoft.Extensions.Logging;
using Microsoft.Extensions.Logging.Abstractions;
using System.Numerics;
using System.Runtime.CompilerServices;
using System.Text;

namespace HyperAI.Core.Layers
{
    public class BatchNormalizationLayerParameters<T> : LayerParameters<T>
        where T : unmanaged, INumber<T>, IExponentialFunctions<T>, ITrigonometricFunctions<T>, ILogarithmicFunctions<T>, IFloatingPointIeee754<T>, IRootFunctions<T>
    {
        public int Features { get; set; }
        public T Momentum { get; set; } = T.CreateChecked(0.9);
        public T Epsilon { get; set; } = T.CreateChecked(1e-5);
        public bool Affine { get; set; } = true;

        public BatchNormalizationLayerParameters() : base(LayerType.BatchNormalization) { }
    }

    public class BatchNormalizationLayerData<T> : LayerData<T>
        where T : unmanaged, INumber<T>, IExponentialFunctions<T>, ITrigonometricFunctions<T>,
                   ILogarithmicFunctions<T>, IFloatingPointIeee754<T>, IRootFunctions<T>
    {
        public int Features { get; set; }
        public T Momentum { get; set; }
        public T Epsilon { get; set; }
        public bool Affine { get; set; }
        public T[] Gamma { get; set; }
        public T[] Beta { get; set; }
        public T[] RunningMean { get; set; }
        public T[] RunningVariance { get; set; }
    }

    public class StandardBatchNormalizationLayer<T> : ILayer<T>, IDisposable
        where T : unmanaged, INumber<T>, IExponentialFunctions<T>, ITrigonometricFunctions<T>, ILogarithmicFunctions<T>, IFloatingPointIeee754<T>, IRootFunctions<T>
    {
        // Parameters
        private readonly int _features;
        private T _momentum;
        private T _epsilon;
        private readonly bool _affine;

        // Learnable parameters
        private Tensor<T>? _gamma; // Scale
        private Tensor<T>? _beta;  // Shift

        // Running estimates
        private Tensor<T>? _runningMean;
        private Tensor<T>? _runningVariance;

        // Gradients
        private Tensor<T>? _gammaGrad;
        private Tensor<T>? _betaGrad;

        // Cache for backward pass
        private Tensor<T>? _normalizedInput;
        private Tensor<T>? _variance;

        // Logger and synchronization
        private readonly ILogger _logger;
        private readonly object _lock = new();
        private TensorArena<T> _parameterArena = new();
        private bool _disposed;

        // Parallelization
        private readonly int _parallelizationThreshold;

        public string Name { get; private set; }
        public LayerType Type => LayerType.BatchNormalization;
        public string ActivationFunctionName => "None";
        public int TotalParameters => _affine ? 2 * _features : 0;

        public StandardBatchNormalizationLayer(
            int features,
            T momentum = default,
            T epsilon = default,
            bool affine = true,
            string? name = null,
            ILogger<StandardBatchNormalizationLayer<T>>? logger = null)
        {
            if (features <= 0)
                throw new ArgumentOutOfRangeException(nameof(features), "Number of features must be positive.");

            _features = features;
            _momentum = momentum == default ? T.CreateChecked(0.9) : momentum;
            _epsilon = epsilon == default ? T.CreateChecked(1e-5) : epsilon;
            _affine = affine;

            Name = name ?? $"BatchNormLayer_{Guid.NewGuid():N}";
            _logger = logger ?? NullLogger<StandardBatchNormalizationLayer<T>>.Instance;
            _parallelizationThreshold = Tensor<T>.ParallelizationThreshold;

            InitializeTensors();
        }

        private void InitializeTensors()
        {
            using (_parameterArena.BeginScope())
            {
                if (_affine)
                {
                    _gamma = new Tensor<T>(new int[] { 1, _features });
                    _beta = new Tensor<T>(new int[] { 1, _features });
                    _gammaGrad = new Tensor<T>(new int[] { 1, _features });
                    _betaGrad = new Tensor<T>(new int[] { 1, _features });

                    // Initialize gamma to ones and beta to zeros
                    _gamma.Fill(T.One);
                    _beta.Fill(T.Zero);
                }

                // Initialize running mean and variance
                _runningMean = new Tensor<T>(new int[] { 1, _features });
                _runningVariance = new Tensor<T>(new int[] { 1, _features });
                _runningMean.Fill(T.Zero);
                _runningVariance.Fill(T.One);

                // Placeholders for cached tensors
                _normalizedInput = new Tensor<T>(new int[] { 1, _features }); // Placeholder
                _variance = new Tensor<T>(new int[] { 1, _features }); // Placeholder
            }
        }

        public void Initialize()
        {
            ThrowIfDisposed();
            // Typically, batch norm parameters are initialized in the constructor.
            _logger.LogDebug("Initialized BatchNormalizationLayer '{Name}' with {Features} features.", Name, _features);
        }

        private bool _isTraining = true;

        public bool IsTraining
        {
            get => _isTraining;
            set => _isTraining = value;
        }

        //public Tensor<T> Forward(Tensor<T> input)
        //{
        //    ThrowIfDisposed();
        //    if (input.Shape.Length != 2 || input.Shape[1] != _features)
        //        throw new ArgumentException($"Input tensor must have shape [batch_size, {_features}].", nameof(input));

        //    lock (_lock)
        //    {
        //        try
        //        {
        //            // Reuse input tensor through view
        //            _input?.Dispose();
        //            _input = input.CreateView(input.Data, input.Shape, input.Strides, input.TotalSize, 0);

        //            // Use running statistics during inference
        //            if (!_isTraining)
        //            {
        //                return NormalizeInference(input);
        //            }

        //            int batchSize = input.Shape[0];
        //            bool useParallel = batchSize * _features >= _parallelizationThreshold;

        //            // Calculate mean and variance across the batch
        //            var batchMean = input.Mean(axis: 0);

        //            // Optimize variance calculation for numerical stability
        //            var squaredDiff = input.Subtract(batchMean.ExpandDims(0));
        //            squaredDiff.MultiplyInPlace(squaredDiff);  // Square in-place
        //            var batchVariance = squaredDiff.Mean(axis: 0);

        //            // Update running estimates with numerical stability checks
        //            T momentumComplement = T.One - _momentum;
        //            if (_runningMean != null && _runningVariance != null)
        //            {
        //                var scaledDiff = batchMean.Subtract(_runningMean);
        //                _runningMean.AddInPlace(scaledDiff.MultiplyScalar(momentumComplement));

        //                var scaledVarDiff = batchVariance.Subtract(_runningVariance);
        //                _runningVariance.AddInPlace(scaledVarDiff.MultiplyScalar(momentumComplement));
        //            }

        //            // Store variance for backward pass with epsilon for numerical stability
        //            _variance?.Dispose();
        //            _variance = batchVariance.AddScalar(T.Max(_epsilon, Tensor<T>.Epsilon));

        //            // Normalize with stable sqrt operation
        //            _normalizedInput?.Dispose();
        //            var centered = input.Subtract(batchMean.ExpandDims(0));
        //            var stdDev = _variance.Sqrt();
        //            stdDev.ClipInPlace(Tensor<T>.Epsilon, Tensor<T>.MaxValue); // Ensure numerical stability
        //            _normalizedInput = centered.Divide(stdDev);

        //            Tensor<T> output;
        //            if (_affine && _gamma != null && _beta != null)
        //            {
        //                output = ApplyAffineTransform(_normalizedInput);
        //            }
        //            else
        //            {
        //                output = _normalizedInput.CreateView(_normalizedInput.Data, _normalizedInput.Shape,
        //                    _normalizedInput.Strides, _normalizedInput.TotalSize, 0);
        //            }

        //            _logger.LogDebug("Forward pass completed for BatchNormalizationLayer '{Name}'.", Name);
        //            return output;
        //        }
        //        catch (Exception ex)
        //        {
        //            _logger.LogError(ex, "Forward pass failed for BatchNormalizationLayer '{Name}'.", Name);
        //            throw;
        //        }
        //    }
        //}

        public Tensor<T> Forward(Tensor<T> input)
        {
            ThrowIfDisposed();
            if (input.Shape.Length != 2 || input.Shape[1] != _features)
                throw new ArgumentException($"Input tensor must have shape [batch_size, {_features}].", nameof(input));

            lock (_lock)
            {
                try
                {


                    // Use running statistics during inference
                    if (!_isTraining)
                    {
                        return NormalizeInference(input);
                    }

                    int batchSize = input.Shape[0];
                    bool useParallel = batchSize * _features >= _parallelizationThreshold;

                    // Calculate batch statistics (keep [1,F] shape for broadcasting/running stats)
                    var batchMean = input.Mean(axis: 0).ExpandDims(0);

                    // Var(X) = E[(X - E[X])^2]
                    var centered = input.Subtract(batchMean);
                    var batchVariance = centered.Square().Mean(axis: 0).ExpandDims(0);

                    // Update running statistics
                    if (_runningMean != null && _runningVariance != null)
                    {
                        T momentumComplement = T.One - _momentum;
                        _runningMean.AddInPlace(batchMean.Subtract(_runningMean).MultiplyScalar(momentumComplement));
                        _runningVariance.AddInPlace(batchVariance.Subtract(_runningVariance).MultiplyScalar(momentumComplement));
                    }

                    // Store variance for backward pass (with epsilon for numerical stability)
                    _variance = batchVariance.AddScalar(T.CreateChecked(_epsilon));

                    // Compute normalized input: xhat = (x - mu)/sqrt(var + eps)
                    var stdDev = _variance.Sqrt();
                    stdDev.ClipInPlace(Tensor<T>.Epsilon, Tensor<T>.MaxValue);
                    _normalizedInput = centered.Divide(stdDev);

                    // Apply affine transformation if needed: y = γx̂ + β
                    Tensor<T> output;
                    if (_affine && _gamma != null && _beta != null)
                    {
                        output = _normalizedInput.Multiply(_gamma).Add(_beta);
                    }
                    else
                    {
                        output = _normalizedInput.CloneAsTensor();
                    }

                    _logger.LogDebug("Forward pass completed for BatchNormalizationLayer '{Name}'.", Name);
                    return output;
                }
                catch (Exception ex)
                {
                    _logger.LogError(ex, "Forward pass failed for BatchNormalizationLayer '{Name}'.", Name);
                    throw;
                }
            }
        }

        private Tensor<T> NormalizeInference(Tensor<T> input)
        {
            if (_runningMean == null || _runningVariance == null)
                throw new InvalidOperationException("Running statistics not available for inference.");

            // Normalize using running statistics: x̂ = (x - running_mean)/√(running_var + ε)
            var centered = input.Subtract(_runningMean);
            var stdDev = _runningVariance.AddScalar(T.CreateChecked(_epsilon)).Sqrt();
            stdDev.ClipInPlace(Tensor<T>.Epsilon, Tensor<T>.MaxValue);

            var normalized = centered.Divide(stdDev);

            // Apply affine transformation if needed
            if (_affine && _gamma != null && _beta != null)
            {
                return normalized.Multiply(_gamma).Add(_beta);
            }

            return normalized;
        }

        public Tensor<T> Backward(Tensor<T> outputGradient)
        {
            ThrowIfDisposed();
            if (!_isTraining)
                throw new InvalidOperationException("Backward pass called while in inference mode");
            if (outputGradient.Shape.Length != 2 || outputGradient.Shape[1] != _features)
                throw new ArgumentException($"Output gradient tensor must have shape [batch_size, {_features}].", nameof(outputGradient));

            lock (_lock)
            {
                try
                {
                    int batchSize = outputGradient.Shape[0];
                    bool useParallel = batchSize * _features >= _parallelizationThreshold;
                    T batchSizeT = T.CreateChecked(batchSize);

                    // Compute gradients w.r.t gamma and beta (if using affine transformation)
                    if (_affine && _gamma != null && _gammaGrad != null && _betaGrad != null)
                    {
                        // dL/dγ = Σ(dL/dy * x̂)
                        var dL_dgamma = outputGradient.Multiply(_normalizedInput!)
                            .Sum(axis: 0);
                        _gammaGrad.AddInPlace(dL_dgamma);

                        // dL/dβ = Σ(dL/dy)
                        var dL_dbeta = outputGradient.Sum(axis: 0);
                        _betaGrad.AddInPlace(dL_dbeta);
                    }

                    // Compute dL/dx̂
                    var dL_dxhat = _affine && _gamma != null
                        ? outputGradient.Multiply(_gamma)
                        : outputGradient.CloneAsTensor();

                    // Compute intermediate terms for numerical stability
                    var stdDev = _variance!.Sqrt();
                    stdDev.ClipInPlace(Tensor<T>.Epsilon, Tensor<T>.MaxValue);
                    var stdDevInv = stdDev.Pow(T.CreateChecked(-1));
                    var xMinusMean = _normalizedInput!.Multiply(stdDev);

                    // Main gradient computation
                    // term1 = dL/dx̂ * (1/σ)
                    var term1 = dL_dxhat.Multiply(stdDevInv);

                    // Σ(dL/dx̂)
                    var sumDy = dL_dxhat.Sum(axis: 0);

                    // Σ(dL/dx̂ * x̂)
                    var sumDyXmu = dL_dxhat.Multiply(xMinusMean)
                        .Sum(axis: 0);

                                        // Compute final gradient components
                    var varianceStabilizer = _variance.ClampMin(Tensor<T>.Epsilon);

                    // term2 = xCentered * sum(dL/dxhat * xCentered) / (m * (var + eps))
                    var term2 = xMinusMean
                        .Multiply(sumDyXmu.ExpandDims(0))
                        .Divide(varianceStabilizer.Multiply(stdDev))
                        .DivideScalar(batchSizeT);

                    // Final gradient (standard BN): dL/dx = term1 - mean(term1) - term2
                    return term1
                        .Subtract(term1.Sum(axis: 0)
                            .DivideScalar(batchSizeT)
                            .ExpandDims(0))
                        .Subtract(term2);
                }
                catch (Exception ex)
                {
                    _logger.LogError(ex, "Backward pass failed for BatchNormalizationLayer '{Name}'.", Name);
                    throw;
                }
            }
        }

        //public Tensor<T> Backward(Tensor<T> outputGradient)
        //{
        //    ThrowIfDisposed();
        //    if (!_isTraining)
        //        throw new InvalidOperationException("Backward pass called while in inference mode");

        //    if (outputGradient.Shape.Length != 2 || outputGradient.Shape[1] != _features)
        //        throw new ArgumentException($"Output gradient tensor must have shape [batch_size, {_features}].", nameof(outputGradient));

        //    lock (_lock)
        //    {
        //        try
        //        {
        //            int batchSize = outputGradient.Shape[0];
        //            bool useParallel = batchSize * _features >= _parallelizationThreshold;
        //            T batchSizeT = T.CreateChecked(batchSize);

        //            // Compute gradients w.r.t gamma and beta efficiently
        //            if (_affine && _gamma != null && _gammaGrad != null && _betaGrad != null)
        //            {
        //                var dL_dgamma = outputGradient.Multiply(_normalizedInput!)
        //                    .Sum(axis: 0);
        //                _gammaGrad.AddInPlace(dL_dgamma);

        //                var dL_dbeta = outputGradient.Sum(axis: 0);
        //                _betaGrad.AddInPlace(dL_dbeta);
        //            }

        //            // Compute dL/dxhat efficiently with CreateView when possible
        //            var dL_dxhat = _affine && _gamma != null
        //                ? outputGradient.Multiply(_gamma)
        //                : outputGradient.CreateView(outputGradient.Data, outputGradient.Shape,
        //                    outputGradient.Strides, outputGradient.TotalSize, 0);

        //            // Compute intermediate terms efficiently
        //            var stdDev = _variance!.Sqrt();
        //            stdDev.ClipInPlace(Tensor<T>.Epsilon, Tensor<T>.MaxValue);
        //            var stdDevInv = stdDev.Pow(T.CreateChecked(-1));

        //            var xMinusMean = _input!.Subtract(_input.Mean(axis: 0).ExpandDims(0));

        //            // Main gradient computation with numerical stability
        //            var term1 = dL_dxhat.Multiply(stdDevInv);
        //            var sumDy = dL_dxhat.Sum(axis: 0);
        //            var sumDyXmu = dL_dxhat.Multiply(xMinusMean)
        //                .Sum(axis: 0);

        //            // Compute final gradient with optimal memory usage
        //            var varianceStabilizer = _variance.ClampMin(Tensor<T>.Epsilon);
        //            var term2 = xMinusMean.Multiply(sumDyXmu.ExpandDims(0))
        //                .MultiplyScalar(T.CreateChecked(-0.5))
        //                .Divide(varianceStabilizer.MultiplyScalar(T.CreateChecked(batchSize)));

        //            return term1
        //                .Subtract(term1.Sum(axis: 0)
        //                    .DivideScalar(batchSizeT).ExpandDims(0))
        //                .Subtract(term2);
        //        }
        //        catch (Exception ex)
        //        {
        //            _logger.LogError(ex, "Backward pass failed for BatchNormalizationLayer '{Name}'.", Name);
        //            throw;
        //        }
        //    }
        //}

        //private Tensor<T> NormalizeInference(Tensor<T> input)
        //{
        //    // Add epsilon to variance for numerical stability
        //    var variance = _runningVariance!.AddScalar(T.Max(_epsilon, Tensor<T>.Epsilon));
        //    var stdDev = variance.Sqrt();
        //    stdDev.ClipInPlace(Tensor<T>.Epsilon, Tensor<T>.MaxValue);

        //    var centered = input.Subtract(_runningMean!.ExpandDims(0));
        //    var normalized = centered.Divide(stdDev);

        //    return _affine && _gamma != null && _beta != null
        //        ? ApplyAffineTransform(normalized)
        //        : normalized.CreateView(normalized.Data, normalized.Shape,
        //            normalized.Strides, normalized.TotalSize, 0);
        //}

        private Tensor<T> ApplyAffineTransform(Tensor<T> normalized)
        {
            // bool useParallel = normalized.Shape[0] * _features >= _parallelizationThreshold;
            var scaled = normalized.Multiply(_gamma!);
            return scaled.Add(_beta!);
        }

        //public Tensor<T> Forward(Tensor<T> input)
        //{
        //    ThrowIfDisposed();
        //    if (input.Shape.Length != 2 || input.Shape[1] != _features)
        //        throw new ArgumentException($"Input tensor must have shape [batch_size, {_features}].", nameof(input));

        //    lock (_lock)
        //    {
        //        try
        //        {
        //            _input?.Dispose();
        //            _input = input.CloneAsTensor();

        //            // Use running statistics during inference
        //            if (!_isTraining)
        //            {
        //                return NormalizeInference(input);
        //            }

        //            // Calculate mean and variance across the batch
        //            var batchMean = input.Mean(axis: 0);
        //            var batchVariance = input.Variance(axis: 0, mean: batchMean);

        //            //if (_runningMean is null) _runningMean = T.Zero;
        //            // Update running estimates using exponential moving average
        //            var scaledDiff = batchMean.Subtract(_runningMean);
        //            _runningMean.AddInPlace(scaledDiff.MultiplyScalar(T.One - _momentum));

        //            var scaledVarDiff = batchVariance.Subtract(_runningVariance);
        //            _runningVariance.AddInPlace(scaledVarDiff.MultiplyScalar(T.One - _momentum));

        //            // Store variance for backward pass
        //            _variance?.Dispose();
        //            _variance = batchVariance.AddScalar(_epsilon);

        //            // Normalize
        //            _normalizedInput?.Dispose();
        //            var centered = input.Subtract(batchMean.ExpandDims(0));
        //            _normalizedInput = centered.Divide(_variance.Sqrt());

        //            Tensor<T> output;
        //            if (_affine && _gamma != null && _beta != null)
        //            {
        //                output = ApplyAffineTransform(_normalizedInput);
        //            }
        //            else
        //            {
        //                output = _normalizedInput.CloneAsTensor();
        //            }

        //            _logger.LogDebug("Forward pass completed for BatchNormalizationLayer '{Name}'.", Name);
        //            return output;
        //        }
        //        catch (Exception ex)
        //        {
        //            _logger.LogError(ex, "Forward pass failed for BatchNormalizationLayer '{Name}'.", Name);
        //            throw;
        //        }
        //    }
        //}

        //private Tensor<T> NormalizeInference(Tensor<T> input)
        //{
        //    var centered = input.Subtract(_runningMean.ExpandDims(0));
        //    var variance = _runningVariance.AddScalar(_epsilon);
        //    var normalized = centered.Divide(variance.Sqrt());

        //    return _affine && _gamma != null && _beta != null
        //        ? ApplyAffineTransform(normalized)
        //        : normalized.CloneAsTensor();
        //}

        //private Tensor<T> ApplyAffineTransform(Tensor<T> normalized)
        //{
        //    var scaled = normalized.Multiply(_gamma!);
        //    return scaled.Add(_beta!);
        //}

        //public Tensor<T> Backward(Tensor<T> outputGradient)
        //{
        //    ThrowIfDisposed();
        //    if (!_isTraining)
        //        throw new InvalidOperationException("Backward pass called while in inference mode");

        //    if (outputGradient.Shape.Length != 2 || outputGradient.Shape[1] != _features)
        //        throw new ArgumentException($"Output gradient tensor must have shape [batch_size, {_features}].", nameof(outputGradient));

        //    lock (_lock)
        //    {
        //        try
        //        {
        //            int batchSize = outputGradient.Shape[0];

        //            // Compute gradients w.r.t gamma and beta
        //            if (_affine && _gamma != null && _gammaGrad != null && _betaGrad != null)
        //            {
        //                // dL/dgamma = sum(dL/dy * x_hat) over the batch
        //                var dL_dgamma = outputGradient.Multiply(_normalizedInput).Sum(axis: 0);
        //                _gammaGrad.AddInPlace(dL_dgamma);

        //                // dL/dbeta = sum(dL/dy) over the batch
        //                var dL_dbeta = outputGradient.Sum(axis: 0);
        //                _betaGrad.AddInPlace(dL_dbeta);

        //                dL_dgamma.Dispose();
        //                dL_dbeta.Dispose();
        //            }

        //            // dL/dxhat = dL/dy * gamma
        //            Tensor<T> dL_dxhat = (_affine && _gamma != null)
        //                ? outputGradient.Multiply(_gamma)
        //                : outputGradient.CloneAsTensor();

        //            // dL/dvariance = sum(dL/dxhat * (x - mean) * -0.5 * (variance + epsilon)^(-3/2)) over the batch
        //            Tensor<T> x_minus_mean = _input!.Subtract(_input.Mean(axis: 0).ExpandDims(0));
        //            Tensor<T> term1 = dL_dxhat.Multiply(x_minus_mean);
        //            Tensor<T> varianceInv = _variance!.Pow(T.CreateChecked(-1.5));
        //            Tensor<T> dL_dvariance = term1.MultiplyScalar(T.CreateChecked(-0.5)).Multiply(varianceInv).Sum(axis: 0);

        //            // dL/dmean = sum(dL/dxhat * (-1 / sqrt(variance + epsilon))) + dL/dvariance * sum(-2 * (x - mean)) / batch_size
        //            Tensor<T> term2 = dL_dxhat.Divide(_variance.Sqrt()).MultiplyScalar(T.CreateChecked(-1.0)).Sum(axis: 0);
        //            Tensor<T> term3 = x_minus_mean.Sum(axis: 0).Multiply(dL_dvariance).MultiplyScalar(T.CreateChecked(-2.0 / batchSize));
        //            Tensor<T> dL_dmean = term2.Add(term3);

        //            // dL/dx = dL/dxhat / sqrt(var + eps) + (2 * (x - mean) * dL/dvariance) / batch_size + dL/dmean / batch_size
        //            Tensor<T> term4 = dL_dxhat.Divide(_variance.Sqrt());
        //            Tensor<T> term5 = x_minus_mean.MultiplyScalar(T.CreateChecked(2.0 / batchSize)).Multiply(dL_dvariance.ExpandDims(0));
        //            Tensor<T> term6 = dL_dmean.DivideScalar(T.CreateChecked(batchSize));


        //            // All terms are now of shape [batch_size, features] or [1, features], broadcasting will be handled

        //            Tensor<T> dL_dx = term4.Add(term5).Add(term6);

        //            // Dispose intermediate tensors
        //            dL_dxhat.Dispose();
        //            x_minus_mean.Dispose();
        //            term1.Dispose();
        //            varianceInv.Dispose();
        //            term2.Dispose();
        //            term3.Dispose();
        //            term4.Dispose();
        //            term5.Dispose();
        //            term6.Dispose();

        //            _logger.LogDebug("Backward pass completed for BatchNormalizationLayer '{Name}'.", Name);
        //            return dL_dx;
        //        }
        //        catch (Exception ex)
        //        {
        //            _logger.LogError(ex, "Backward pass failed for BatchNormalizationLayer '{Name}'.", Name);
        //            throw;
        //        }
        //    }
        //}

        //public Tensor<T> Backward(Tensor<T> outputGradient)
        //{
        //    ThrowIfDisposed();
        //    if (!_isTraining)
        //        throw new InvalidOperationException("Backward pass called while in inference mode");

        //    if (outputGradient.Shape.Length != 2 || outputGradient.Shape[1] != _features)
        //        throw new ArgumentException($"Output gradient tensor must have shape [batch_size, {_features}].", nameof(outputGradient));

        //    lock (_lock)
        //    {
        //        try
        //        {
        //            int batchSize = outputGradient.Shape[0];
        //            T batchSizeT = T.CreateChecked(batchSize);

        //            // Handle affine parameters gradients first
        //            if (_affine && _gamma != null && _gammaGrad != null && _betaGrad != null)
        //            {
        //                var dL_dgamma = outputGradient.Multiply(_normalizedInput!).Sum(axis: 0);
        //                _gammaGrad.AddInPlace(dL_dgamma);

        //                var dL_dbeta = outputGradient.Sum(axis: 0);
        //                _betaGrad.AddInPlace(dL_dbeta);

        //                dL_dgamma.Dispose();
        //                dL_dbeta.Dispose();
        //            }

        //            // Compute gradient with respect to normalized input
        //            var dL_dxhat = _affine && _gamma != null
        //                ? outputGradient.Multiply(_gamma)
        //                : outputGradient.CloneAsTensor();

        //            // Compute gradient with respect to input
        //            var standardDevInv = _variance!.Sqrt().Pow(T.CreateChecked(-1));
        //            var xMinusMean = _input!.Subtract(_input.Mean(axis: 0).ExpandDims(0));

        //            // Main gradient computation
        //            var term1 = dL_dxhat.Multiply(standardDevInv);
        //            var sumDy = dL_dxhat.Sum(axis: 0);
        //            var sumDyXmu = dL_dxhat.Multiply(xMinusMean).Sum(axis: 0);
        //            var term2 = xMinusMean.Multiply(sumDyXmu).MultiplyScalar(T.CreateChecked(-0.5)).Multiply(_variance.Pow(T.CreateChecked(-1.5)));

        //            return term1.Subtract(term1.Sum(axis: 0).DivideScalar(batchSizeT).ExpandDims(0))
        //                       .Subtract(term2.DivideScalar(batchSizeT).ExpandDims(0));
        //        }
        //        catch (Exception ex)
        //        {
        //            _logger.LogError(ex, "Backward pass failed for BatchNormalizationLayer '{Name}'.", Name);
        //            throw;
        //        }
        //    }
        //}

        public void UpdateWeights(IOptimizer<T> optimizer)
        {
            ThrowIfDisposed();
            if (!_affine || _gamma == null || _beta == null || _gammaGrad == null || _betaGrad == null)
                return;

            ArgumentNullException.ThrowIfNull(optimizer);

            lock (_lock)
            {
                try
                {
                    optimizer.Update(_gamma, _gammaGrad);
                    optimizer.Update(_beta, _betaGrad);

                    _gammaGrad.Fill(T.Zero);
                    _betaGrad.Fill(T.Zero);

                    _logger.LogDebug("Weights updated for BatchNormalizationLayer '{Name}'.", Name);
                }
                catch (Exception ex)
                {
                    _logger.LogError(ex, "Failed to update weights for BatchNormalizationLayer '{Name}'.", Name);
                    throw;
                }
            }
        }

        public void ClearGradients()
        {
            ThrowIfDisposed();
            if (!_affine || _gammaGrad == null || _betaGrad == null)
                return;

            lock (_lock)
            {
                _gammaGrad.Fill(T.Zero);
                _betaGrad.Fill(T.Zero);
                _logger.LogDebug("Gradients cleared for BatchNormalizationLayer '{Name}'.", Name);
            }
        }

        public void Visualize()
        {
            _logger.LogInformation("Visualizing BatchNormalizationLayer '{Name}' with {Features} features.", Name, _features);
            // Implement visualization logic as needed
        }

        public IEnumerable<Tensor<T>> GetParameters()
        {
            if (_affine && _gamma != null && _beta != null)
            {
                yield return _gamma;
                yield return _beta;
            }
        }

        public IEnumerable<Tensor<T>> GetGradients()
        {
            if (_affine && _gammaGrad != null && _betaGrad != null)
            {
                yield return _gammaGrad;
                yield return _betaGrad;
            }
        }

        public string GetSummary()
        {
            var sb = new StringBuilder();
            sb.AppendLine($"\tName: {Name}");
            sb.AppendLine($"\tType: BatchNormalization Layer");
            sb.AppendLine($"\tFeatures: {_features}");
            sb.AppendLine($"\tMomentum: {_momentum}");
            sb.AppendLine($"\tEpsilon: {_epsilon}");
            sb.AppendLine($"\tAffine: {_affine}");
            sb.AppendLine($"\tParameters: {TotalParameters}");
            return sb.ToString();
        }

        public LayerData<T> GetLayerData()
        {
            var data = new BatchNormalizationLayerData<T>
            {
                LayerKind = "BatchNormalization",
                Type = GetType().AssemblyQualifiedName,
                Name = Name,
                Features = _features,
                Momentum = _momentum,
                Epsilon = _epsilon,
                Affine = _affine,
                RunningMean = _runningMean.ToArray(),
                RunningVariance = _runningVariance.ToArray()
            };

            if (_affine && _gamma != null && _beta != null)
            {
                data.Gamma = _gamma.ToArray();
                data.Beta = _beta.ToArray();
            }

            return data;
        }

        public void LoadLayerData(LayerData<T> layerData)
        {
            if (layerData is not BatchNormalizationLayerData<T> bnData)
                throw new InvalidOperationException($"Invalid layer data provided for BatchNormalizationLayer '{Name}'.");

            if (bnData.Features != _features)
                throw new InvalidOperationException($"Layer data features ({bnData.Features}) do not match layer's features ({_features}).");

            lock (_lock)
            {
                _momentum = bnData.Momentum;
                _epsilon = bnData.Epsilon;
                // Note: Typically, Affine should not change dynamically. Handle accordingly.
                // If Affine changes, additional adjustments are required.
                // For simplicity, we assume Affine remains consistent.

                var newArena = new TensorArena<T>();
                Tensor<T> runningMean;
                Tensor<T> runningVariance;
                Tensor<T>? gamma = null;
                Tensor<T>? beta = null;
                Tensor<T>? gammaGrad = null;
                Tensor<T>? betaGrad = null;

                using (newArena.BeginScope())
                {
                    runningMean = new Tensor<T>(true, bnData.RunningMean, new int[] { 1, _features });
                    runningVariance = new Tensor<T>(true, bnData.RunningVariance, new int[] { 1, _features });

                    if (_affine)
                    {
                        gamma = new Tensor<T>(true, bnData.Gamma, new int[] { 1, _features });
                        beta = new Tensor<T>(true, bnData.Beta, new int[] { 1, _features });
                        gammaGrad = new Tensor<T>(new int[] { 1, _features });
                        betaGrad = new Tensor<T>(new int[] { 1, _features });
                    }
                }

                _parameterArena.Dispose();
                _parameterArena = newArena;

                _runningMean = runningMean;
                _runningVariance = runningVariance;
                _gamma = gamma;
                _beta = beta;
                _gammaGrad = gammaGrad;
                _betaGrad = betaGrad;

                _logger.LogInformation("BatchNormalizationLayer '{Name}' loaded successfully.", Name);
            }
        }

        protected virtual void Dispose(bool disposing)
        {
            if (!_disposed)
            {
                if (disposing)
                {
                    lock (_lock)
                    {
                        _parameterArena.Dispose();
                        _normalizedInput = null;
                        _variance = null;
                    }
                }

                _disposed = true;
            }
        }

        public void Dispose()
        {
            Dispose(disposing: true);
            GC.SuppressFinalize(this);
        }

        ~StandardBatchNormalizationLayer()
        {
            Dispose(disposing: false);
        }

        [MethodImpl(MethodImplOptions.AggressiveInlining)]
        private void ThrowIfDisposed()
        {
            if (_disposed)
                throw new ObjectDisposedException(Name);
        }
    }
}


