using HyperAI_WPF.Models;
using HyperAI_WPF.ViewModels;

namespace HyperAI_WPF.Tests;

[TestClass]
public sealed class NetworkViewModelTests
{
    [TestMethod]
    public void BuildNetworkSummary_Empty_ReturnsPrompt()
    {
        Assert.AreEqual("Model map: add layers to see the flow.", NetworkViewModel.BuildNetworkSummary([]));
    }

    [TestMethod]
    public void BuildNetworkSummary_DenseChain_RendersOriginalModelMap()
    {
        var layers = new List<LayerRow>
        {
            new("Dense", 2, 4, "Relu", "He"),
            new("Dense", 4, 3, "Identity", "He")
        };

        var summary = NetworkViewModel.BuildNetworkSummary(layers);

        Assert.AreEqual(
            "Model map: Input(2)  ->  Dense(2->4, Relu)  ->  Dense(4->3, Identity)  ->  Loss",
            summary);
    }

    [TestMethod]
    public void BuildNetworkSummary_BatchNormAndDropout_RenderSpecificEntries()
    {
        var layers = new List<LayerRow>
        {
            new("Dense", 2, 4, "Relu", "He"),
            new("BatchNorm", 4, 4, "None", "He") { Momentum = 0.75f },
            new("Dropout", 4, 4, "None", "He") { DropoutRate = 0.25f },
            new("Dense", 4, 2, "Identity", "He")
        };

        var summary = NetworkViewModel.BuildNetworkSummary(layers);

        StringAssert.Contains(summary, "BatchNorm(4, m=0.75)");
        StringAssert.Contains(summary, "Dropout(0.25)");
    }

    [TestMethod]
    public void BuildNetworkSummary_Conv2DAndFlatten_PreserveCurrentRendering()
    {
        var layers = new List<LayerRow>
        {
            new("Conv2D", 1, 8, "Relu", "He"),
            new("Flatten", 0, 0, "None", "He"),
            new("Dense", 128, 2, "Identity", "He")
        };

        var summary = NetworkViewModel.BuildNetworkSummary(layers);

        StringAssert.Contains(summary, "Dense(1->8, Relu)");
        StringAssert.Contains(summary, "Dense(0->0, None)");
    }

    [TestMethod]
    public void CreateAddTemplate_UsesSuggestedFeaturesAndClampsToAtLeastOne()
    {
        var vm = new NetworkViewModel();
        var emptyTemplate = vm.CreateAddTemplate();

        Assert.AreEqual(2, emptyTemplate.InputSize);
        Assert.AreEqual(2, emptyTemplate.OutputSize);
        Assert.AreEqual("Dense", emptyTemplate.Type);
        Assert.AreEqual("Relu", emptyTemplate.Activation);
        Assert.AreEqual("He", emptyTemplate.Initializer);

        vm.Layers.Add(new LayerRow("Dense", 2, 32, "Relu", "He"));
        var withPrevious = vm.CreateAddTemplate();

        Assert.AreEqual(32, withPrevious.InputSize);
        Assert.AreEqual(32, withPrevious.OutputSize);
    }

    [TestMethod]
    public void GetSuggestedFeatures_UsesPreviousOutputOrTwo()
    {
        var vm = new NetworkViewModel();
        Assert.AreEqual(2, vm.GetSuggestedFeatures());

        vm.Layers.Add(new LayerRow("Dense", 2, 32, "Relu", "He"));
        Assert.AreEqual(32, vm.GetSuggestedFeatures());
    }

    [TestMethod]
    public void GetSuggestedFeaturesForEdit_UsesPreviousOutputOrCurrentInput()
    {
        var vm = new NetworkViewModel();
        vm.Layers.Add(new LayerRow("Dense", 3, 8, "Relu", "He"));
        vm.Layers.Add(new LayerRow("Dense", 8, 4, "Relu", "He"));

        Assert.AreEqual(3, vm.GetSuggestedFeaturesForEdit(0));
        Assert.AreEqual(8, vm.GetSuggestedFeaturesForEdit(1));
    }

    [TestMethod]
    public void CloneForEdit_ReturnsIndependentCopyWithAllSettings()
    {
        var vm = new NetworkViewModel();
        var source = CreateFullLayer();
        vm.Layers.Add(source);

        var clone = vm.CloneForEdit(0);

        Assert.AreNotSame(source, clone);
        AssertLayerEquals(source, clone);
    }

    [TestMethod]
    public void Add_DenseLayer_AdjustsInputFromPreviousOutputAndSynchronizes()
    {
        var vm = new NetworkViewModel();
        vm.Layers.Add(new LayerRow("Dense", 2, 4, "Relu", "He"));
        var row = new LayerRow("Dense", 999, 3, "Identity", "He");

        int index = vm.Add(row);

        Assert.AreEqual(1, index);
        Assert.AreEqual(4, vm.Layers[1].InputSize);
        Assert.AreEqual(3, vm.Layers[1].OutputSize);
        Assert.AreEqual(2, vm.Layers.Count);
    }

    [TestMethod]
    public void Add_NonDenseLayer_DoesNotAdjustInputFromPreviousOutput()
    {
        var vm = new NetworkViewModel();
        vm.Layers.Add(new LayerRow("Dense", 2, 4, "Relu", "He"));
        var row = new LayerRow("BatchNorm", 999, 999, "None", "He");

        vm.Add(row);

        Assert.AreEqual(999, vm.Layers[1].InputSize);
        Assert.AreEqual(4, vm.Layers[1].OutputSize); // BatchNorm output/features are synchronized.
    }

    [TestMethod]
    public void ReplaceAt_ReplacesAndSynchronizes_OrReturnsFalseWhenInvalid()
    {
        var vm = new NetworkViewModel();
        vm.Layers.Add(new LayerRow("Dense", 2, 4, "Relu", "He"));
        vm.Layers.Add(new LayerRow("Dense", 4, 2, "Identity", "He"));

        Assert.IsTrue(vm.ReplaceAt(1, new LayerRow("Dense", 999, 3, "Tanh", "Xavier")));
        Assert.AreEqual(3, vm.Layers[1].OutputSize);
        Assert.IsFalse(vm.ReplaceAt(-1, new LayerRow("Dense", 1, 1, "Relu", "He")));
        Assert.IsFalse(vm.ReplaceAt(vm.Layers.Count, new LayerRow("Dense", 1, 1, "Relu", "He")));
    }

    [TestMethod]
    public void RemoveAt_RemovesAndSynchronizes_OrReturnsFalseWhenInvalid()
    {
        var vm = new NetworkViewModel();
        vm.Layers.Add(new LayerRow("Dense", 2, 4, "Relu", "He"));
        vm.Layers.Add(new LayerRow("Dense", 4, 2, "Identity", "He"));

        Assert.IsTrue(vm.RemoveAt(1));
        Assert.AreEqual(1, vm.Layers.Count);
        Assert.IsFalse(vm.RemoveAt(-1));
        Assert.IsFalse(vm.RemoveAt(1));
    }

    [TestMethod]
    public void Selection_RefreshesLayerCommandStates()
    {
        var vm = new NetworkViewModel();
        vm.Layers.Add(new LayerRow("Dense", 2, 4, "Relu", "He"));
        vm.Layers.Add(new LayerRow("Dense", 4, 2, "Identity", "He"));

        var changed = new List<string>();
        vm.EditLayerCommand.CanExecuteChanged += (_, _) => changed.Add("edit");
        vm.RemoveLayerCommand.CanExecuteChanged += (_, _) => changed.Add("remove");
        vm.MoveUpCommand.CanExecuteChanged += (_, _) => changed.Add("up");
        vm.MoveDownCommand.CanExecuteChanged += (_, _) => changed.Add("down");

        Assert.IsFalse(vm.EditLayerCommand.CanExecute(null));
        Assert.IsFalse(vm.RemoveLayerCommand.CanExecute(null));
        Assert.IsFalse(vm.MoveUpCommand.CanExecute(null));
        Assert.IsFalse(vm.MoveDownCommand.CanExecute(null));

        vm.SelectedIndex = 0;

        CollectionAssert.AreEquivalent(new[] { "edit", "remove", "up", "down" }, changed);
        Assert.IsTrue(vm.EditLayerCommand.CanExecute(null));
        Assert.IsTrue(vm.RemoveLayerCommand.CanExecute(null));
        Assert.IsFalse(vm.MoveUpCommand.CanExecute(null)); // first layer
        Assert.IsTrue(vm.MoveDownCommand.CanExecute(null));

        vm.SelectedIndex = 1;

        Assert.IsTrue(vm.EditLayerCommand.CanExecute(null));
        Assert.IsTrue(vm.RemoveLayerCommand.CanExecute(null));
        Assert.IsTrue(vm.MoveUpCommand.CanExecute(null));
        Assert.IsFalse(vm.MoveDownCommand.CanExecute(null)); // last layer
    }

    [TestMethod]
    public void Move_ReordersAndSynchronizes_OrReturnsNullWhenInvalid()
    {
        var vm = new NetworkViewModel();
        var first = new LayerRow("Dense", 2, 4, "Relu", "He");
        var second = new LayerRow("Dense", 4, 2, "Identity", "He");
        vm.Layers.Add(first);
        vm.Layers.Add(second);

        int? newIndex = vm.Move(1, -1);

        Assert.AreEqual(0, newIndex);
        Assert.AreSame(second, vm.Layers[0]);
        Assert.AreSame(first, vm.Layers[1]);
        Assert.IsNull(vm.Move(-1, 1));
        Assert.IsNull(vm.Move(0, -1));
        Assert.IsNull(vm.Move(0, 99));
    }

    [TestMethod]
    public void ReplaceAll_ClonesAndReplacesLayersAndSynchronizes()
    {
        var vm = new NetworkViewModel();
        vm.Layers.Add(new LayerRow("Dense", 99, 99, "Relu", "He"));
        var source = new List<LayerRow>
        {
            new("Dense", 2, 4, "Relu", "He"),
            new("Dense", 4, 2, "Identity", "He")
        };

        vm.ReplaceAll(source);

        Assert.AreEqual(2, vm.Layers.Count);
        Assert.AreNotSame(source[0], vm.Layers[0]);
        Assert.AreEqual(2, vm.Layers[0].InputSize);
        Assert.AreEqual(4, vm.Layers[1].InputSize);
        source[0].OutputSize = 999;
        Assert.AreEqual(4, vm.Layers[0].OutputSize);
    }

    [TestMethod]
    public void ReplaceAll_WhenNotSyncing_StillUpdatesSummaryWithoutChangingSizes()
    {
        var vm = new NetworkViewModel();
        var source = new List<LayerRow> { new("Dense", 2, 4, "Relu", "He"), new("Dense", 99, 2, "Identity", "He") };

        vm.ReplaceAll(source, syncSizes: false);

        Assert.AreEqual(99, vm.Layers[1].InputSize);
        StringAssert.Contains(vm.NetworkSummary, "Dense(99->2, Identity)");
    }

    [TestMethod]
    public void ApplyDatasetPreset_ReplacesLayersAndReturnsDatasetPreset()
    {
        var vm = new NetworkViewModel();

        var preset = vm.ApplyDatasetPreset("XOR", currentClasses: 3);

        Assert.AreEqual("XOR", preset.DatasetSelection);
        Assert.AreEqual(4, preset.BatchSize);
        Assert.AreEqual(300, preset.Epochs);
        Assert.AreEqual(2, vm.Layers.Count);
        Assert.AreEqual(2, vm.Layers[0].InputSize);
        Assert.AreEqual(1, vm.Layers[^1].OutputSize);
    }

    [TestMethod]
    public void ApplyNamedNetworkPreset_ReplacesLayersAndReturnsTrainingSettings()
    {
        var vm = new NetworkViewModel();

        var preset = vm.ApplyNamedNetworkPreset("Spiral", "MLP Small (fast)", classCount: 4);

        Assert.AreEqual(120, preset.Epochs);
        Assert.AreEqual(64, preset.BatchSize);
        Assert.AreEqual(2, vm.Layers.Count);
        Assert.AreEqual(16, vm.Layers[0].OutputSize);
        Assert.AreEqual(4, vm.Layers[^1].OutputSize);
    }

    [TestMethod]
    public void NetworkSummary_RaisesPropertyChangedWithCurrentSummary()
    {
        var vm = new NetworkViewModel();
        string? emitted = null;
        vm.PropertyChanged += (_, e) =>
        {
            if (e.PropertyName == nameof(NetworkViewModel.NetworkSummary)) emitted = vm.NetworkSummary;
        };

        vm.Layers.Add(new LayerRow("Dense", 2, 4, "Relu", "He"));

        Assert.AreEqual(vm.NetworkSummary, emitted);
        StringAssert.Contains(emitted!, "Dense(2->4, Relu)");
    }

    private static LayerRow CreateFullLayer() => new("Conv2D", 1, 8, "Relu", "He", dropoutRate: 0.3f, momentum: 0.8f, epsilon: 0.0001f)
    {
        KernelSize = 5,
        Stride = 2,
        Padding = 3
    };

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
