using HyperAI_WPF.Models;
using HyperAI_WPF.Services;

namespace HyperAI_WPF.Tests;

[TestClass]
public sealed class NetworkLayoutServiceTests
{
    [TestMethod]
    public void CopyLayerRow_PreservesAllSettingsAndAllowsSizeOverrides()
    {
        var source = new LayerRow("Conv2D", 1, 8, "Relu", "He", dropoutRate: 0.3f, momentum: 0.8f, epsilon: 0.0001f)
        {
            KernelSize = 5,
            Stride = 2,
            Padding = 3
        };

        var copy = NetworkLayoutService.CopyLayerRow(source, inputSize: 4, outputSize: 16);

        Assert.AreEqual("Conv2D", copy.Type);
        Assert.AreEqual(4, copy.InputSize);
        Assert.AreEqual(16, copy.OutputSize);
        Assert.AreEqual(source.Activation, copy.Activation);
        Assert.AreEqual(source.Initializer, copy.Initializer);
        Assert.AreEqual(source.DropoutRate, copy.DropoutRate);
        Assert.AreEqual(source.Momentum, copy.Momentum);
        Assert.AreEqual(source.Epsilon, copy.Epsilon);
        Assert.AreEqual(source.KernelSize, copy.KernelSize);
        Assert.AreEqual(source.Stride, copy.Stride);
        Assert.AreEqual(source.Padding, copy.Padding);
    }

    [TestMethod]
    public void CloneLayer_PreservesAllSettings()
    {
        var source = new LayerRow("BatchNorm", 32, 32, "None", "He", dropoutRate: 0.3f, momentum: 0.8f, epsilon: 0.0001f)
        {
            KernelSize = 5,
            Stride = 2,
            Padding = 3
        };

        var clone = NetworkLayoutService.CloneLayer(source);

        Assert.AreNotSame(source, clone);
        Assert.AreEqual(source.Type, clone.Type);
        Assert.AreEqual(source.InputSize, clone.InputSize);
        Assert.AreEqual(source.OutputSize, clone.OutputSize);
        Assert.AreEqual(source.Activation, clone.Activation);
        Assert.AreEqual(source.Initializer, clone.Initializer);
        Assert.AreEqual(source.DropoutRate, clone.DropoutRate);
        Assert.AreEqual(source.Momentum, clone.Momentum);
        Assert.AreEqual(source.Epsilon, clone.Epsilon);
        Assert.AreEqual(source.KernelSize, clone.KernelSize);
        Assert.AreEqual(source.Stride, clone.Stride);
        Assert.AreEqual(source.Padding, clone.Padding);
    }

    [TestMethod]
    public void SyncLayerSizes_DenseChainKeepsInputsAndOutputsConnected()
    {
        var layers = new List<LayerRow>
        {
            new("Dense", 2, 4, "Relu", "He"),
            new("Dense", 8, 3, "Relu", "He"),
            new("Dense", 8, 2, "Identity", "He")
        };

        NetworkLayoutService.SyncLayerSizes(layers, changedIndex: 0);

        Assert.AreEqual(2, layers[0].InputSize);
        Assert.AreEqual(4, layers[0].OutputSize);
        Assert.AreEqual(4, layers[1].InputSize);
        Assert.AreEqual(3, layers[1].OutputSize);
        Assert.AreEqual(3, layers[2].InputSize);
        Assert.AreEqual(2, layers[2].OutputSize);
    }

    [TestMethod]
    public void SyncLayerSizes_PropagatesSizeThroughBatchNormAndDropout()
    {
        var layers = new List<LayerRow>
        {
            new("Dense", 2, 4, "Relu", "He"),
            new("BatchNorm", 8, 8, "None", "He"),
            new("Dropout", 8, 8, "None", "He"),
            new("Dense", 8, 2, "Identity", "He")
        };

        NetworkLayoutService.SyncLayerSizes(layers, changedIndex: 0);

        Assert.AreEqual(4, layers[1].OutputSize);
        Assert.AreEqual(4, layers[2].OutputSize);
        Assert.AreEqual(4, layers[3].InputSize);
    }

    [TestMethod]
    public void SyncLayerSizes_ImageChainDoesNotOverwriteFlattenDenseInput()
    {
        var layers = new List<LayerRow>
        {
            new("Conv2D", 1, 8, "Relu", "He"),
            new("Flatten", 0, 0, "None", "He"),
            new("Dense", 16 * 8 * 8, 2, "Identity", "He")
        };

        NetworkLayoutService.SyncLayerSizes(layers, changedIndex: 0);

        Assert.AreEqual(16 * 8 * 8, layers[2].InputSize);
    }

    [TestMethod]
    public void SyncLayerSizes_InvalidChangedIndex_DoesNotMutateLayers()
    {
        var layers = new List<LayerRow>
        {
            new("Dense", 2, 4, "Relu", "He"),
            new("Dense", 8, 2, "Identity", "He")
        };
        var snapshot = layers.Select(NetworkLayoutService.CloneLayer).ToList();

        NetworkLayoutService.SyncLayerSizes(layers, changedIndex: -1);
        NetworkLayoutService.SyncLayerSizes(layers, changedIndex: layers.Count);

        AssertLayerEquals(snapshot[0], layers[0]);
        AssertLayerEquals(snapshot[1], layers[1]);
    }

    private static void AssertLayerEquals(LayerRow expected, LayerRow actual)
    {
        Assert.AreEqual(expected.Type, actual.Type);
        Assert.AreEqual(expected.InputSize, actual.InputSize);
        Assert.AreEqual(expected.OutputSize, actual.OutputSize);
        Assert.AreEqual(expected.Activation, actual.Activation);
        Assert.AreEqual(expected.Initializer, actual.Initializer);
        Assert.AreEqual(expected.DropoutRate, actual.DropoutRate);
        Assert.AreEqual(expected.Momentum, actual.Momentum);
        Assert.AreEqual(expected.Epsilon, actual.Epsilon);
        Assert.AreEqual(expected.KernelSize, actual.KernelSize);
        Assert.AreEqual(expected.Stride, actual.Stride);
        Assert.AreEqual(expected.Padding, actual.Padding);
    }
}
