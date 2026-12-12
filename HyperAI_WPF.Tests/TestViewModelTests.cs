using System.IO;
using HyperAI_WPF.Models;
using HyperAI_WPF.Services;
using HyperAI_WPF.ViewModels;

namespace HyperAI_WPF.Tests;

[TestClass]
public sealed class TestViewModelTests
{
    [TestMethod]
    public void EvaluateCommand_RequiresAnExistingWeightsFile()
    {
        using var temp = new TempFile();
        var vm = new TestViewModel();

        Assert.IsFalse(vm.EvaluateCommand.CanExecute(null));

        vm.NetworkFile = Path.Combine(temp.Directory, "missing.json");
        Assert.IsFalse(vm.EvaluateCommand.CanExecute(null));

        vm.NetworkFile = temp.Path;
        Assert.IsTrue(vm.EvaluateCommand.CanExecute(null));
    }

    [TestMethod]
    public void BrowseWeights_SetsPathRemembersRequestAndUpdatesStatus()
    {
        using var temp = new TempFile();
        var vm = new TestViewModel { BrowseWeightsRequested = () => temp.Path };

        vm.BrowseWeightsCommand.Execute(null);

        Assert.AreEqual(temp.Path, vm.NetworkFile);
        StringAssert.Contains(vm.StatusText, Path.GetFileName(temp.Path));
        Assert.IsTrue(vm.EvaluateCommand.CanExecute(null));
    }

    [TestMethod]
    public void UseSelectedHistory_SetsPathAndKeepsEmptyChoice()
    {
        using var temp = new TempFile();
        var vm = new TestViewModel { UseSelectedHistoryRequested = () => null };

        vm.UseSelectedHistoryCommand.Execute(null);
        Assert.AreEqual("", vm.NetworkFile);

        vm.UseSelectedHistoryRequested = () => temp.Path;
        vm.UseSelectedHistoryCommand.Execute(null);

        Assert.AreEqual(temp.Path, vm.NetworkFile);
        StringAssert.Contains(vm.StatusText, "selected history run");
    }

    [TestMethod]
    public async Task Evaluate_InvokesRequestedCallback()
    {
        using var temp = new TempFile();
        int calls = 0;
        var vm = new TestViewModel
        {
            NetworkFile = temp.Path,
            EvaluateRequested = () => { calls++; return Task.CompletedTask; }
        };

        await vm.EvaluateCommand.ExecuteAsync();

        Assert.AreEqual(1, calls);
    }

    [TestMethod]
    public void SetResult_ShowsSummaryStatusAndPredictions()
    {
        var vm = new TestViewModel();
        var points = new List<ScatterPoint> { new(0.1, 0.2, 0, 1), new(0.3, 0.4, 1, 1) };
        var result = new NetworkEvaluationResult(
            DatasetName: "Spiral",
            Loss: 0.25f,
            Accuracy: 0.75f,
            TotalSamples: 4,
            Correct: 3,
            Predictions: points,
            Summary: "summary text");

        vm.SetResult(result);

        Assert.AreEqual("summary text", vm.ResultText);
        Assert.AreSame(points, vm.Predictions);
        StringAssert.Contains(vm.StatusText, "Spiral");
        StringAssert.Contains(vm.StatusText, "75.00%");
        StringAssert.Contains(vm.StatusText, "3/4");
    }

    private sealed class TempFile : IDisposable
    {
        public string Directory { get; }
        public string Path { get; }

        public TempFile()
        {
            Directory = System.IO.Path.Combine(System.IO.Path.GetTempPath(), "HyperAI_WPF.Tests", Guid.NewGuid().ToString("N"));
            System.IO.Directory.CreateDirectory(Directory);
            Path = System.IO.Path.Combine(Directory, "weights.json");
            File.WriteAllText(Path, "{}");
        }

        public void Dispose()
        {
            try { System.IO.Directory.Delete(Directory, recursive: true); } catch { }
        }
    }
}
