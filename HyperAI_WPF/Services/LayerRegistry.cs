using HyperAI.Core.NeuralNetworks.Factory;
using HyperAI_WPF.Models;
using HyperMath.src.Core.ActivationFunctions;
using HyperMath.src.Core.Initializers;

namespace HyperAI_WPF.Services;

public sealed class LayerSchema
{
    public bool ShowInput { get; init; }
    public bool ShowOutput { get; init; }
    public bool ShowActivation { get; init; }
    public bool ShowInitializer { get; init; }
    public bool ShowDropoutRate { get; init; }
    public bool ShowBatchNormParams { get; init; }
    public bool ShowParam1 { get; init; }
    public bool ShowParam2 { get; init; }
    public string OutputLabel { get; init; } = "Output size";
    public string Param1Label { get; init; } = "Param 1";
    public string Param2Label { get; init; } = "Param 2";
    public string Description { get; init; } = "";
}

public interface ILayerDefinition
{
    string Name { get; }
    LayerSchema Schema { get; }
    LayerRow CreateDefault(int inputSize, int outputSize);
    void Build(NeuralNetworkFactory<float> factory, LayerRow layer);
}

internal sealed class DenseLayerDefinition : ILayerDefinition
{
    public string Name => "Dense";
    public LayerSchema Schema { get; } = new() { ShowInput = true, ShowOutput = true, ShowActivation = true, ShowInitializer = true, OutputLabel = "Output size", Description = "Fully connected layer (input x output)." };
    public LayerRow CreateDefault(int inputSize, int outputSize) => new("Dense", inputSize, outputSize, "Relu", "He");
    public void Build(NeuralNetworkFactory<float> factory, LayerRow layer)
    {
        Enum.TryParse<ActivationFunctionType>(layer.Activation, true, out var act);
        Enum.TryParse<InitializerType>(layer.Initializer, true, out var init);
        factory.AddDenseLayer(layer.InputSize, layer.OutputSize, activationFunction: act, weightInitializer: init, biasInitializer: InitializerType.Zero, name: $"Dense_{layer.InputSize}_{layer.OutputSize}");
    }
}

internal sealed class BatchNormLayerDefinition : ILayerDefinition
{
    public string Name => "BatchNorm";
    public LayerSchema Schema { get; } = new() { ShowOutput = true, ShowBatchNormParams = true, ShowParam1 = true, ShowParam2 = true, OutputLabel = "Features (auto)", Param1Label = "Momentum", Param2Label = "Epsilon", Description = "Normalizes features for stable training." };
    public LayerRow CreateDefault(int inputSize, int outputSize) => new("BatchNorm", inputSize, outputSize, "Relu", "He", 0.2f, 0.9f, 0.00001f);
    public void Build(NeuralNetworkFactory<float> factory, LayerRow layer)
        => factory.AddBatchNormalizationLayer(features: layer.OutputSize, momentum: layer.Momentum > 0 ? layer.Momentum : 0.9f, epsilon: layer.Epsilon > 0 ? layer.Epsilon : 1e-5f, affine: true);
}

internal sealed class DropoutLayerDefinition : ILayerDefinition
{
    public string Name => "Dropout";
    public LayerSchema Schema { get; } = new() { ShowDropoutRate = true, ShowParam1 = true, Param1Label = "Dropout rate", Description = "Randomly disables activations during training to reduce overfitting." };
    public LayerRow CreateDefault(int inputSize, int outputSize) => new("Dropout", inputSize, outputSize, "Relu", "He", 0.2f, 0.9f, 0.00001f);
    public void Build(NeuralNetworkFactory<float> factory, LayerRow layer)
        => factory.AddDropoutLayer(dropoutRate: layer.DropoutRate > 0 ? layer.DropoutRate : 0.2, name: $"Dropout_{layer.OutputSize}");
}

internal sealed class Conv2DLayerDefinition : ILayerDefinition
{
    public string Name => "Conv2D";
    public LayerSchema Schema { get; } = new() { ShowInput = true, ShowOutput = true, ShowActivation = true, ShowInitializer = true, ShowParam1 = true, ShowParam2 = true, OutputLabel = "Out channels", Param1Label = "Kernel / Stride", Param2Label = "Padding", Description = "2D convolution (NCHW). Input=channels, Output=out channels. Param1 = kernel size (square). Param2 = padding." };
    public LayerRow CreateDefault(int inputSize, int outputSize) => new("Conv2D", Math.Max(1, inputSize), Math.Max(1, outputSize), "Relu", "He") { KernelSize = 3, Stride = 1, Padding = 0 };
    public void Build(NeuralNetworkFactory<float> factory, LayerRow layer)
    {
        Enum.TryParse<ActivationFunctionType>(layer.Activation, true, out var act);
        Enum.TryParse<InitializerType>(layer.Initializer, true, out var init);
        factory.AddConv2DLayer(Math.Max(1, layer.InputSize), Math.Max(1, layer.OutputSize), Math.Max(1, layer.KernelSize), Math.Max(1, layer.KernelSize),
            Math.Max(1, layer.Stride), Math.Max(0, layer.Padding), act, init, InitializerType.Zero, name: $"Conv2D_{layer.InputSize}_{layer.OutputSize}_k{layer.KernelSize}");
    }
}

internal sealed class FlattenLayerDefinition : ILayerDefinition
{
    public string Name => "Flatten";
    public LayerSchema Schema { get; } = new() { Description = "Flattens NCHW (or rank>2) to [N, features] before Dense layers." };
    public LayerRow CreateDefault(int inputSize, int outputSize) => new("Flatten", inputSize, outputSize, "None", "He");
    public void Build(NeuralNetworkFactory<float> factory, LayerRow layer) => factory.AddFlattenLayer(name: "Flatten");
}

internal sealed class PlaceholderLayerDefinition : ILayerDefinition
{
    public string Name { get; }
    public LayerSchema Schema { get; } = new() { Description = "Placeholder (not implemented yet)." };
    public PlaceholderLayerDefinition(string name) { Name = name; }
    public LayerRow CreateDefault(int inputSize, int outputSize) => new(Name, inputSize, outputSize, "Relu", "He");
    public void Build(NeuralNetworkFactory<float> factory, LayerRow layer) => throw new NotSupportedException($"{Name} is not implemented in the core yet.");
}

public static class LayerRegistry
{
    public static IReadOnlyList<ILayerDefinition> All { get; } = new ILayerDefinition[]
    {
        new DenseLayerDefinition(),
        new Conv2DLayerDefinition(),
        new FlattenLayerDefinition(),
        new BatchNormLayerDefinition(),
        new DropoutLayerDefinition(),
        new PlaceholderLayerDefinition("RNN (planned)"),
        new PlaceholderLayerDefinition("Transformer (planned)"),
    };

    public static ILayerDefinition Get(string? name)
        => All.FirstOrDefault(x => x.Name == name)
           ?? throw new InvalidOperationException($"Unknown layer type '{name}'. Available: {string.Join(", ", Names)}");

    public static IEnumerable<string> Names => All.Select(x => x.Name);
}
