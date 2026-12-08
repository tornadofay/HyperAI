using HyperAI.Core.NeuralNetworks;
using HyperAI.Core.NeuralNetworks.Factory;
using HyperAI.Visualizations;
using HyperAI_WPF.Models;
using HyperMath.src.Core.ActivationFunctions;
using HyperMath.src.Core.Initializers;
using HyperMath.src.Core.LossFunctions;
using HyperMath.src.Core.Optimizers;
using Microsoft.Extensions.Logging;

namespace HyperAI_WPF.Services;

public static class NetworkBuilderService
{
    public static NeuralNetwork<float> Build(ILoggerFactory loggerFactory, UiRunConfig ui)
    {
        var factory = new NeuralNetworkFactory<float>(new SimpleVisualizer<float>(), loggerFactory);
        for (int i = 0; i < ui.Layers.Count; i++)
        {
            var layer = ui.Layers[i];
            try
            {
                LayerRegistry.Get(layer.Type).Build(factory, layer);
            }
            catch (Exception ex)
            {
                throw new InvalidOperationException(
                    $"Failed building layer #{i + 1} ({layer.Type}) [In={layer.InputSize}, Out={layer.OutputSize}, Act={layer.Activation}, Init={layer.Initializer}, K={layer.KernelSize}, S={layer.Stride}, P={layer.Padding}, Dropout={layer.DropoutRate}, BN(m={layer.Momentum},e={layer.Epsilon})]. " +
                    $"Layers: {DescribeLayers(ui)}", ex);
            }
        }

        try
        {
            return factory.Build();
        }
        catch (Exception ex)
        {
            throw new InvalidOperationException($"Failed to build network. Layers: {DescribeLayers(ui)}", ex);
        }
    }

    private static string DescribeLayers(UiRunConfig ui)
        => string.Join(" | ", ui.Layers.Select((l, i) => $"#{i + 1}:{l.Type}(in={l.InputSize},out={l.OutputSize},k={l.KernelSize},s={l.Stride},p={l.Padding},act={l.Activation})"));

    public static ILossFunction<float> BuildLoss(UiRunConfig ui) => ui.Loss switch
    {
        "BinaryCrossEntropy" => new BinaryCrossEntropyLoss<float>(),
        "MeanSquaredError" => new MeanSquaredError<float>(),
        "CrossEntropy" => new CrossEntropyLoss<float>(),
        _ => new CategoricalCrossEntropyLoss<float>(axis: -1, labelSmoothing: 0.0)
    };

    public static IOptimizer<float> BuildOptimizer(UiRunConfig ui) => ui.Optimizer switch
    {
        "SGD" => new SGDOptimizer<float>(ui.LearningRate),
        _ => new AdamOptimizer<float>(ui.LearningRate, ui.AdamBeta1 > 0 ? ui.AdamBeta1 : 0.9f, ui.AdamBeta2 > 0 ? ui.AdamBeta2 : 0.999f)
    };
}
