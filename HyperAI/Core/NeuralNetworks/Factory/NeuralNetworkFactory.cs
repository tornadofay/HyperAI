using HyperAI.Core.Layers;
using HyperAI.Core.Layers.Factory;
using HyperAI.Loggings;
using HyperAI.Visualizations;
using HyperMath.src.Core.ActivationFunctions;
using HyperMath.src.Core.Initializers;
using HyperMath.src.Core.Initializers.Factory;
using Microsoft.Extensions.Logging;
using System.Numerics;

namespace HyperAI.Core.NeuralNetworks.Factory
{
    public class NeuralNetworkFactory<T>
        where T : unmanaged, INumber<T>, IExponentialFunctions<T>, ITrigonometricFunctions<T>, ILogarithmicFunctions<T>, IFloatingPointIeee754<T>, IRootFunctions<T>
    {
        private readonly List<LayerParameters<T>> layerParametersList = new();
        private readonly ILoggerFactory? loggerFactory;
        private readonly IVisualizer<T> visualizer;

        public NeuralNetworkFactory(IVisualizer<T> visualizer, ILoggerFactory? loggerFactory = null)
        {
            this.loggerFactory = loggerFactory;
            this.visualizer = visualizer ?? throw new ArgumentNullException(nameof(visualizer));
        }

        public NeuralNetworkFactory<T> AddDenseLayer(
            int inputSize,
            int outputSize,
            ActivationFunctionType activationFunction,
            T activationAlpha = default,
            InitializerType weightInitializer = InitializerType.Xavier,
            T weightInitializerMin = default,
            T weightInitializerMax = default,
            InitializerType biasInitializer = InitializerType.Zero,
            T biasInitializerMin = default,
            T biasInitializerMax = default,
            string? name = null)
        {
            var parameters = new DenseLayerParameters<T>
            {
                InputSize = inputSize,
                OutputSize = outputSize,
                ActivationFunction = activationFunction,
                ActivationAlpha = activationAlpha,
                WeightInitializer = weightInitializer,
                WeightInitializerMin = weightInitializerMin,
                WeightInitializerMax = weightInitializerMax,
                BiasInitializer = biasInitializer,
                BiasInitializerMin = biasInitializerMin,
                BiasInitializerMax = biasInitializerMax,
                Name = name ?? $"DenseLayer_{Guid.NewGuid()}"
            };
            layerParametersList.Add(parameters);
            return this;
        }

        /// <summary>
        /// Adds a dropout layer to the neural network configuration.
        /// </summary>
        /// <param name="dropoutRate">
        /// The dropout rate represents the probability of dropping a unit.
        /// Must be between 0.0 (no dropout) and 1.0 (drop all units).
        /// </param>
        /// <param name="name">Optional name for the dropout layer.</param>
        /// <returns>The current instance of <see cref="NeuralNetworkFactory{T}"/>.</returns>
        /// <exception cref="ArgumentOutOfRangeException">
        /// Thrown when the dropout rate is not within the valid range [0.0, 1.0).
        /// </exception>
        public NeuralNetworkFactory<T> AddDropoutLayer(
            double dropoutRate,
            string? name = null)
        {
            if (dropoutRate < 0.0 || dropoutRate >= 1.0)
                throw new ArgumentOutOfRangeException(nameof(dropoutRate), "Dropout rate must be in the range [0.0, 1.0).");

            var parameters = new DropoutLayerParameters<T>
            {
                DropoutRate = dropoutRate,
                Name = name ?? $"DropoutLayer_{Guid.NewGuid()}"
            };
            layerParametersList.Add(parameters);
            return this;
        }

        /// <summary>
        /// Adds a batch normalization layer to the neural network configuration.
        /// </summary>
        /// <param name="features">The number of feature channels.</param>
        /// <param name="momentum">The momentum for running mean and variance estimates.</param>
        /// <param name="epsilon">A small constant for numerical stability.</param>
        /// <param name="affine">Whether the layer has learnable affine parameters gamma and beta.</param>
        /// <param name="name">Optional name for the batch normalization layer.</param>
        /// <returns>The current instance of <see cref="NeuralNetworkFactory{T}"/>.</returns>
        /// <exception cref="ArgumentOutOfRangeException">
        /// Thrown when features are not positive or when epsilon is not positive.
        /// </exception>
        public NeuralNetworkFactory<T> AddBatchNormalizationLayer(int features, T momentum = default, T epsilon = default, bool affine = true, string? name = null)
        {
            if (features <= 0)
                throw new ArgumentOutOfRangeException(nameof(features), "Number of features must be positive.");
            if (epsilon == default || epsilon <= T.Zero)
                throw new ArgumentOutOfRangeException(nameof(epsilon), "Epsilon must be positive.");

            var parameters = new BatchNormalizationLayerParameters<T>
            {
                Features = features,
                Momentum = momentum == default ? T.CreateChecked(0.9) : momentum,
                Epsilon = epsilon == default ? T.CreateChecked(1e-5) : epsilon,
                Affine = affine,
                Name = name ?? $"BatchNormLayer_{Guid.NewGuid()}"
            };
            layerParametersList.Add(parameters);
            return this;
        }

        // Add methods to add other layer types as needed

        public NeuralNetworkFactory<T> AddConv2DLayer(int inChannels, int outChannels, int kernelH, int kernelW, int stride = 1, int padding = 0,
            HyperMath.src.Core.ActivationFunctions.ActivationFunctionType activationFunction = HyperMath.src.Core.ActivationFunctions.ActivationFunctionType.Identity,
            HyperMath.src.Core.Initializers.InitializerType weightInitializer = HyperMath.src.Core.Initializers.InitializerType.He,
            HyperMath.src.Core.Initializers.InitializerType biasInitializer = HyperMath.src.Core.Initializers.InitializerType.Zero,
            string? name = null)
        {
            var p = new Conv2DLayerParameters<T>
            {
                InChannels = inChannels, OutChannels = outChannels, KernelHeight = kernelH, KernelWidth = kernelW,
                Stride = stride, Padding = padding, ActivationFunction = activationFunction,
                WeightInitializer = weightInitializer, BiasInitializer = biasInitializer, Name = name ?? $"Conv2D_{Guid.NewGuid()}"
            };
            layerParametersList.Add(p);
            return this;
        }

        public NeuralNetworkFactory<T> AddFlattenLayer(string? name = null)
        {
            layerParametersList.Add(new FlattenLayerParameters<T> { Name = name ?? $"Flatten_{Guid.NewGuid()}" });
            return this;
        }
        public NeuralNetwork<T> Build()
        {
            var l = loggerFactory?.CreateLogger<NeuralNetwork<T>>();
            var neuralNetwork = new NeuralNetwork<T>(visualizer, l);

            for (int i = 0; i < layerParametersList.Count; i++)
            {
                var layerParams = layerParametersList[i];
                try
                {
                    var layer = LayerFactory<T>.CreateLayer(layerParams, loggerFactory);
                    neuralNetwork.AddLayer(layer);
                }
                catch (Exception ex)
                {
                    var desc = layerParams switch
                    {
                        DenseLayerParameters<T> d => $"Dense(in={d.InputSize},out={d.OutputSize},act={d.ActivationFunction},init={d.WeightInitializer})",
                        Conv2DLayerParameters<T> c => $"Conv2D(inC={c.InChannels},outC={c.OutChannels},k={c.KernelHeight}x{c.KernelWidth},s={c.Stride},p={c.Padding})",
                        FlattenLayerParameters<T> => "Flatten",
                        BatchNormalizationLayerParameters<T> b => $"BatchNorm(features={b.Features})",
                        DropoutLayerParameters<T> dr => $"Dropout(rate={dr.DropoutRate})",
                        _ => layerParams.LayerType.ToString()
                    };
                    throw new InvalidOperationException($"Factory failed creating layer #{i + 1}/{layerParametersList.Count}: {desc}", ex);
                }
            }

            return neuralNetwork;
        }
    }
}


