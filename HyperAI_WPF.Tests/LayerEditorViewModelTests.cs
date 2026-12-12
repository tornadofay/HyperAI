using HyperAI_WPF.Models;
using HyperAI_WPF.ViewModels;

namespace HyperAI_WPF.Tests;

[TestClass]
public sealed class LayerEditorViewModelTests
{
    [TestMethod]
    public void NewDenseLayer_UsesSuggestedSizeAndVisibleCoreFields()
    {
        var vm = new LayerEditorViewModel(suggestedFeatures: 7);

        Assert.AreEqual("Dense", vm.SelectedLayerType);
        Assert.AreEqual(7, vm.InputSize);
        Assert.AreEqual(7, vm.OutputSize);
        Assert.AreEqual("Relu", vm.SelectedActivation);
        Assert.AreEqual("He", vm.SelectedInitializer);
        Assert.IsTrue(vm.ShowInput);
        Assert.IsTrue(vm.ShowOutput);
        Assert.IsTrue(vm.ShowActivation);
        Assert.IsTrue(vm.ShowInitializer);
        Assert.IsFalse(vm.ShowParam1);
        Assert.IsFalse(vm.ShowParam2);
        Assert.IsFalse(vm.IsOutputReadOnly);

        var row = vm.BuildResult();
        Assert.AreEqual("Dense", row.Type);
        Assert.AreEqual(7, row.InputSize);
        Assert.AreEqual(7, row.OutputSize);
    }

    [TestMethod]
    public void BatchNorm_ShowsAutoFeaturesAndParamLabels()
    {
        var vm = new LayerEditorViewModel(new LayerRow("BatchNorm", 4, 9, "Relu", "He", momentum: 0.8f, epsilon: 0.001f));

        Assert.IsFalse(vm.ShowInput);
        Assert.IsFalse(vm.ShowActivation);
        Assert.IsFalse(vm.ShowInitializer);
        Assert.IsTrue(vm.ShowOutput);
        Assert.IsTrue(vm.IsOutputReadOnly);
        Assert.AreEqual("Features (auto)", vm.OutputLabel);
        Assert.AreEqual("Momentum", vm.Param1Label);
        Assert.AreEqual("Epsilon", vm.Param2Label);
        Assert.AreEqual(0.8, vm.Param1, 1e-6);
        Assert.AreEqual(0.001, vm.Param2, 1e-6);

        var row = vm.BuildResult();
        Assert.AreEqual("BatchNorm", row.Type);
        Assert.AreEqual(9, row.OutputSize);
        Assert.AreEqual(0.8f, row.Momentum, 1e-6f);
        Assert.AreEqual(0.001f, row.Epsilon, 1e-6f);
    }

    [TestMethod]
    public void BatchNorm_EmptyOutput_UsesSuggestedFeatures()
    {
        var vm = new LayerEditorViewModel(new LayerRow("BatchNorm", 1, 0, "Relu", "He"), suggestedFeatures: 12);

        Assert.AreEqual(12, vm.OutputSize);
    }

    [TestMethod]
    public void Dropout_UsesRateParameterAndHidesCoreFields()
    {
        var vm = new LayerEditorViewModel(new LayerRow("Dropout", 4, 4, "Relu", "He", dropoutRate: 0.35f));

        Assert.IsFalse(vm.ShowActivation);
        Assert.IsFalse(vm.ShowInitializer);
        Assert.IsFalse(vm.ShowInput);
        Assert.IsFalse(vm.ShowOutput);
        Assert.IsTrue(vm.ShowParam1);
        Assert.IsFalse(vm.ShowParam2);
        Assert.AreEqual("Dropout rate", vm.Param1Label);
        Assert.AreEqual(0.35, vm.Param1, 1e-6);

        var row = vm.BuildResult();
        Assert.AreEqual("Dropout", row.Type);
        Assert.AreEqual(0.35f, row.DropoutRate, 1e-6f);
    }

    [TestMethod]
    public void Conv2D_UsesKernelAndPaddingAndFixedStride()
    {
        var vm = new LayerEditorViewModel(new LayerRow("Conv2D", 3, 16, "Relu", "He") { KernelSize = 5, Padding = 2 });

        Assert.IsTrue(vm.ShowInput);
        Assert.IsTrue(vm.ShowOutput);
        Assert.AreEqual(5, vm.Param1, 1e-6);
        Assert.AreEqual(2, vm.Param2, 1e-6);

        var row = vm.BuildResult();
        Assert.AreEqual("Conv2D", row.Type);
        Assert.AreEqual(3, row.InputSize);
        Assert.AreEqual(16, row.OutputSize);
        Assert.AreEqual(5, row.KernelSize);
        Assert.AreEqual(1, row.Stride);
        Assert.AreEqual(2, row.Padding);
    }

    [TestMethod]
    public void ChangingLayerType_RefreshesSchemaAndClampsSizes()
    {
        var vm = new LayerEditorViewModel();
        vm.SelectedLayerType = "Dropout";

        Assert.IsTrue(vm.ShowParam1);
        Assert.IsFalse(vm.ShowActivation);

        vm.InputSize = 0;
        vm.OutputSize = 0;
        var row = vm.BuildResult();

        Assert.AreEqual(1, row.InputSize);
        Assert.AreEqual(1, row.OutputSize);
    }
}
