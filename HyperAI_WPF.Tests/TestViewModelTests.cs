using HyperAI_WPF.Models;
using HyperAI_WPF.Services;
using HyperAI_WPF.ViewModels;

namespace HyperAI_WPF.Tests;

[TestClass]
public sealed class TestViewModelTests
{
    [TestMethod]
    public void Datasets_Are2dOnly()
    {
        var vm = new TestViewModel();

        CollectionAssert.Contains(vm.Datasets, "XOR");
        CollectionAssert.Contains(vm.Datasets, "Spiral");
        CollectionAssert.Contains(vm.Datasets, DrawnDatasetStore.DatasetName);
        CollectionAssert.DoesNotContain(vm.Datasets, "Tiny Stripes (8x8, Conv2D)");
    }

    [TestMethod]
    public void EvaluateCommand_RequiresCurrentNetwork()
    {
        var vm = new TestViewModel();

        Assert.IsFalse(vm.HasCurrentNetwork);
        Assert.IsFalse(vm.EvaluateCommand.CanExecute(null));

        vm.SetCurrentNetwork(true, "XOR");

        Assert.IsTrue(vm.HasCurrentNetwork);
        Assert.IsTrue(vm.EvaluateCommand.CanExecute(null));
        Assert.AreEqual("XOR", vm.SelectedDataset);

        vm.SetCurrentNetwork(false);

        Assert.IsFalse(vm.EvaluateCommand.CanExecute(null));
        StringAssert.Contains(vm.StatusText, "Train a network");
    }

    [TestMethod]
    public void SetCurrentNetwork_UsesDatasetValidation()
    {
        var vm = new TestViewModel
        {
            ValidateDatasetRequested = dataset => dataset == "XOR" ? null : "not compatible"
        };

        vm.SetCurrentNetwork(true, "XOR");
        Assert.IsTrue(vm.EvaluateCommand.CanExecute(null));
        StringAssert.Contains(vm.StatusText, "Ready");

        vm.SelectedDataset = "Spiral";
        Assert.IsFalse(vm.EvaluateCommand.CanExecute(null));
        Assert.AreEqual("not compatible", vm.StatusText);
    }

    [TestMethod]
    public async Task Evaluate_InvokesRequestedCallback()
    {
        int calls = 0;
        var vm = new TestViewModel
        {
            EvaluateRequested = () => { calls++; return Task.CompletedTask; }
        };
        vm.SetCurrentNetwork(true, "XOR");

        await vm.EvaluateCommand.ExecuteAsync();

        Assert.AreEqual(1, calls);
    }

    [TestMethod]
    public void SetResult_ShowsSummaryStatusAndGraphData()
    {
        var vm = new TestViewModel();
        var points = new List<ScatterPoint> { new(0.1, 0.2, 0, 1), new(0.3, 0.4, 1, 1) };
        var confusion = new int[,] { { 1, 0 }, { 0, 1 } };
        var result = new NetworkEvaluationResult(
            DatasetName: "Spiral",
            Loss: 0.25f,
            Accuracy: 0.75f,
            TotalSamples: 4,
            Correct: 3,
            Predictions: points,
            Summary: "summary text",
            ClassCount: 2,
            Confusion: confusion,
            ClassCounts: new[] { 2, 2 },
            PerClassAccuracy: new[] { 1f, 0.5f });

        vm.SetResult(result);

        Assert.AreEqual("summary text", vm.ResultText);
        Assert.AreSame(points, vm.Predictions);
        Assert.AreSame(confusion, vm.Confusion);
        CollectionAssert.AreEqual(new[] { 1f, 0.5f }, vm.PerClassAccuracy);
        StringAssert.Contains(vm.StatusText, "Spiral");
        StringAssert.Contains(vm.StatusText, "75.00%");
        StringAssert.Contains(vm.StatusText, "3/4");
    }

    [TestMethod]
    public void ClearResult_ResetsGraphsAndStatus()
    {
        var vm = new TestViewModel();
        vm.SetCurrentNetwork(true, "XOR");
        vm.SetResult(new NetworkEvaluationResult(
            "XOR", 0f, 1f, 4, 4, [], "", 2, new int[2, 2], new[] { 2, 2 }, new[] { 1f, 1f }));

        vm.ClearResult();

        Assert.AreEqual("", vm.ResultText);
        Assert.AreEqual(0, vm.Predictions.Count);
        Assert.AreEqual(0, vm.Confusion.Length);
        StringAssert.Contains(vm.StatusText, "Ready");
    }
}
