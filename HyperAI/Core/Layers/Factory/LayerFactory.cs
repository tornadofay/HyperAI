using HyperAI.Core.Data.Layers;
using HyperMath.src.Core.ActivationFunctions.Factory;
using HyperMath.src.Core.Initializers;
using HyperMath.src.Core.Initializers.Factory;
using Microsoft.Extensions.Logging;
using System.Numerics;

namespace HyperAI.Core.Layers
{
    public enum LayerType
    {
        Dense,
        Convolutional,
        Dropout,
        BatchNormalization,
        Conv2D,
        Flatten,
        // Add other layer types as needed
    }
}

namespace HyperAI.Core.Layers.Factory
{
    public static class LayerFactory<T>
        where T : unmanaged, INumber<T>, IExponentialFunctions<T>, ITrigonometricFunctions<T>, ILogarithmicFunctions<T>, IFloatingPointIeee754<T>, IRootFunctions<T>
    {
        public static ILayer<T> CreateLayer(LayerParameters<T> parameters, ILoggerFactory? loggerFactory = null)
        {
            return parameters.LayerType switch
            {
                LayerType.Dense => CreateDenseLayer(parameters as DenseLayerParameters<T>, loggerFactory),
                LayerType.Dropout => CreateDropoutLayer(parameters as DropoutLayerParameters<T>, loggerFactory),
                LayerType.BatchNormalization => CreateBatchNormalizationLayer(parameters as BatchNormalizationLayerParameters<T>, loggerFactory),
                LayerType.Conv2D => CreateConv2DLayer(parameters as Conv2DLayerParameters<T>, loggerFactory),
                LayerType.Flatten => CreateFlattenLayer(parameters as FlattenLayerParameters<T>, loggerFactory),
                _ => throw new NotSupportedException($"Layer type {parameters.LayerType} is not supported.")
            };
        }

        private static ILayer<T> CreateBatchNormalizationLayer(BatchNormalizationLayerParameters<T>? parameters, ILoggerFactory? loggerFactory = null)
        {
            if (parameters == null)
                throw new ArgumentNullException(nameof(parameters));

            return new StandardBatchNormalizationLayer<T>(
                features: parameters.Features,
                momentum: parameters.Momentum,
                epsilon: parameters.Epsilon,
                affine: parameters.Affine,
                name: parameters.Name,
                logger: loggerFactory?.CreateLogger<StandardBatchNormalizationLayer<T>>()
            );
        }

        private static ILayer<T> CreateDenseLayer(DenseLayerParameters<T> parameters, ILoggerFactory? loggerFactory = null)
        {
            if (parameters == null)
                throw new ArgumentNullException(nameof(parameters));

            var activationFunction = ActivationFunctionFactory<T>.Create(
                parameters.ActivationFunction,
                null,
                parameters.ActivationAlpha);

            var weightInitializer = InitializerFactory<T>.Create(
                parameters.WeightInitializer,
                parameters.WeightInitializerMin,
                parameters.WeightInitializerMax);

            var biasInitializer = InitializerFactory<T>.Create(
                parameters.BiasInitializer,
                parameters.BiasInitializerMin,
                parameters.BiasInitializerMax);

            return new DenseLayer<T>(
                inputSize: parameters.InputSize,
                outputSize: parameters.OutputSize,
                activation: activationFunction,
                weightInitializer: weightInitializer,
                biasInitializer: biasInitializer,
                name: parameters.Name,
                logger: loggerFactory?.CreateLogger<DenseLayer<T>>()
            );
        }

        private static ILayer<T> CreateDropoutLayer(DropoutLayerParameters<T> parameters, ILoggerFactory? loggerFactory = null)
        {
            if (parameters == null)
                throw new ArgumentNullException(nameof(parameters));

            return new DropoutLayer<T>(
                dropoutRate: parameters.DropoutRate,
                name: parameters.Name,
                logger: loggerFactory?.CreateLogger<DropoutLayer<T>>()
            );
        }

        private static ILayer<T> CreateConv2DLayer(Conv2DLayerParameters<T>? parameters, ILoggerFactory? loggerFactory = null)
        {
            if (parameters == null) throw new ArgumentNullException(nameof(parameters));
            var activationFunction = ActivationFunctionFactory<T>.Create(parameters.ActivationFunction, null, parameters.ActivationAlpha) ?? new HyperMath.src.Core.ActivationFunctions.IdentityActivation<T>();
            var weightInitializer = InitializerFactory<T>.Create(parameters.WeightInitializer, parameters.WeightInitializerMin, parameters.WeightInitializerMax);
            var biasInitializer = InitializerFactory<T>.Create(parameters.BiasInitializer, parameters.BiasInitializerMin, parameters.BiasInitializerMax);
            return new Conv2DLayer<T>(
                parameters.InChannels, parameters.OutChannels, parameters.KernelHeight, parameters.KernelWidth,
                parameters.Stride, parameters.Padding, activationFunction, weightInitializer, biasInitializer,
                parameters.Name, loggerFactory?.CreateLogger<Conv2DLayer<T>>());
        }

        private static ILayer<T> CreateFlattenLayer(FlattenLayerParameters<T>? parameters, ILoggerFactory? loggerFactory = null)
        {
            if (parameters == null) throw new ArgumentNullException(nameof(parameters));
            return new FlattenLayer<T>(parameters.Name, loggerFactory?.CreateLogger<FlattenLayer<T>>());
        }

        public static ILayer<T> CreateLayerFromData(LayerData<T> layerData, ILoggerFactory? loggerFactory = null)
        {
            return layerData switch
            {
                DenseLayerData<T> denseData => CreateDenseLayerFromData(denseData, loggerFactory),
                DropoutLayerData<T> dropoutData => CreateDropoutLayerFromData(dropoutData, loggerFactory),
                BatchNormalizationLayerData<T> bnData => CreateBatchNormalizationLayerFromData(bnData, loggerFactory),
                Conv2DLayerData<T> convData => CreateConv2DLayerFromData(convData, loggerFactory),
                FlattenLayerData<T> flattenData => CreateFlattenLayerFromData(flattenData, loggerFactory),
                _ => throw new NotSupportedException($"Layer data of type {layerData.GetType()} is not supported.")
            };
        }

        private static ILayer<T> CreateBatchNormalizationLayerFromData(BatchNormalizationLayerData<T>? bnData, ILoggerFactory? loggerFactory)
        {
            if (bnData == null)
                throw new ArgumentNullException(nameof(bnData));

            var layer = new StandardBatchNormalizationLayer<T>(
                features: bnData.Features,
                momentum: bnData.Momentum,
                epsilon: bnData.Epsilon,
                affine: bnData.Affine,
                name: bnData.Name,
                logger: loggerFactory?.CreateLogger<StandardBatchNormalizationLayer<T>>()
            );

            layer.LoadLayerData(bnData);
            return layer;
        }

        private static ILayer<T> CreateDenseLayerFromData(DenseLayerData<T> denseData, ILoggerFactory? loggerFactory)
        {
            if (denseData == null)
                throw new ArgumentNullException(nameof(denseData));

            var activationFunction = ActivationFunctionFactory<T>.Create(
                denseData.ActivationFunctionType,
                null,
                denseData.ActivationAlpha);

            var layer = new DenseLayer<T>(
                inputSize: denseData.NumInputs,
                outputSize: denseData.NumOutputs,
                activation: activationFunction,
                weightInitializer: new ZeroInitializer<T>(),
                biasInitializer: new ZeroInitializer<T>(),
                name: denseData.Name,
                logger: loggerFactory?.CreateLogger<DenseLayer<T>>()
            );

            layer.LoadLayerData(denseData);
            return layer;
        }

        private static ILayer<T> CreateDropoutLayerFromData(DropoutLayerData<T> dropoutData, ILoggerFactory? loggerFactory)
        {
            if (dropoutData == null)
                throw new ArgumentNullException(nameof(dropoutData));

            var layer = new DropoutLayer<T>(
                dropoutRate: dropoutData.DropoutRate,
                name: dropoutData.Name,
                logger: loggerFactory?.CreateLogger<DropoutLayer<T>>()
            );

            return layer;
        }

        private static ILayer<T> CreateConv2DLayerFromData(Conv2DLayerData<T>? data, ILoggerFactory? loggerFactory)
        {
            if (data == null) throw new ArgumentNullException(nameof(data));
            var layer = new Conv2DLayer<T>(data.InChannels, data.OutChannels, data.KernelHeight, data.KernelWidth, data.Stride, data.Padding,
                new HyperMath.src.Core.ActivationFunctions.IdentityActivation<T>(), new ZeroInitializer<T>(), new ZeroInitializer<T>(), data.Name, loggerFactory?.CreateLogger<Conv2DLayer<T>>());
            layer.LoadLayerData(data);
            return layer;
        }

        private static ILayer<T> CreateFlattenLayerFromData(FlattenLayerData<T>? data, ILoggerFactory? loggerFactory)
        {
            if (data == null) throw new ArgumentNullException(nameof(data));
            var layer = new FlattenLayer<T>(data.Name, loggerFactory?.CreateLogger<FlattenLayer<T>>());
            layer.LoadLayerData(data);
            return layer;
        }
    }
}
