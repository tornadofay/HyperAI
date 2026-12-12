using System.IO;
using HyperAI_WPF.Models;
using HyperAI_WPF.Services;
using HyperAI_WPF.ViewModels;

namespace HyperAI_WPF.Tests;

[TestClass]
public sealed class HistoryViewModelTests
{
    [TestMethod]
    public void AddHistoryRow_CreatesRowInsertsAtFrontAndUsesOriginalHistoryFields()
    {
        var temp = CreateTempPath();
        try
        {
            var vm = new HistoryViewModel(temp);
            var ui = CreateUiConfig();
            var existing = new RunHistoryRow { Dataset = "Older" };
            vm.History.Add(existing);

            vm.AddHistoryRow(ui, "Completed", valLoss: 0.123456f, accuracy: 0.987f, note: "note");

            Assert.AreEqual(2, vm.History.Count);
            var row = vm.History[0];
            Assert.AreEqual(ui.Dataset, row.Dataset);
            Assert.AreEqual("Completed", row.Status);
            Assert.AreEqual("0.123456", row.ValLoss);
            Assert.AreEqual("98.70%", row.Accuracy);
            Assert.AreEqual(ui.Epochs, row.Epochs);
            Assert.AreEqual(ui.BatchSize, row.BatchSize);
            Assert.AreEqual(ui.LearningRate.ToString(System.Globalization.CultureInfo.InvariantCulture), row.LearningRate);
            Assert.AreEqual("note", row.Note);
            Assert.AreEqual(existing, vm.History[1]);
        }
        finally { DeleteTemp(temp); }
    }

    [TestMethod]
    public void AddHistoryRow_NaNValuesUseDash()
    {
        var temp = CreateTempPath();
        try
        {
            var vm = new HistoryViewModel(temp);

            vm.AddHistoryRow(CreateUiConfig(), "Cancelled", float.NaN, float.NaN, "cancelled");

            Assert.AreEqual("-", vm.History[0].ValLoss);
            Assert.AreEqual("-", vm.History[0].Accuracy);
        }
        finally { DeleteTemp(temp); }
    }

    [TestMethod]
    public void AddHistoryRow_InsertsAtFrontAndCapsAtFiftyOldestRowsRemoved()
    {
        var temp = CreateTempPath();
        try
        {
            var vm = new HistoryViewModel(temp);
            for (int i = 1; i <= HistoryViewModel.MaxRows + 10; i++)
                vm.AddHistoryRow(new RunHistoryRow { Dataset = $"run {i}", Note = $"note {i}" });

            Assert.AreEqual(HistoryViewModel.MaxRows, vm.History.Count);
            Assert.AreEqual("run 60", vm.History[0].Dataset);
            Assert.AreEqual("run 11", vm.History[^1].Dataset);
        }
        finally { DeleteTemp(temp); }
    }

    [TestMethod]
    public void AddHistoryRow_SavesToDiskAfterInsertionAndTrimming()
    {
        var temp = CreateTempPath();
        try
        {
            var vm = new HistoryViewModel(temp);
            for (int i = 1; i <= HistoryViewModel.MaxRows + 1; i++)
                vm.AddHistoryRow(new RunHistoryRow { Dataset = $"run {i}" });

            var loaded = RunHistoryStore.Load(temp);

            Assert.AreEqual(HistoryViewModel.MaxRows, loaded.Count);
            Assert.AreEqual("run 51", loaded[0].Dataset);
            Assert.AreEqual("run 2", loaded[^1].Dataset);
        }
        finally { DeleteTemp(temp); }
    }

    [TestMethod]
    public void ClearHistory_RemovesRowsAndPersistsEmptyList()
    {
        var temp = CreateTempPath();
        try
        {
            var vm = new HistoryViewModel(temp);
            vm.AddHistoryRow(new RunHistoryRow { Dataset = "Spiral" });

            vm.ClearHistory();

            Assert.AreEqual(0, vm.History.Count);
            Assert.AreEqual(0, RunHistoryStore.Load(temp).Count);
        }
        finally { DeleteTemp(temp); }
    }

    [TestMethod]
    public void SaveThenLoad_RoundTripsAndRestoresHistory()
    {
        var temp = CreateTempPath();
        try
        {
            var first = new HistoryViewModel(temp);
            first.History.Add(new RunHistoryRow { Time = "12:00:00", Dataset = "Spiral", Status = "Completed", Note = "a" });
            first.History.Add(new RunHistoryRow { Time = "12:01:00", Dataset = "XOR", Status = "Cancelled", Note = "b" });
            first.SaveToDisk();

            var second = new HistoryViewModel(temp);
            second.LoadFromDisk();

            Assert.AreEqual(2, second.History.Count);
            // RunHistoryStore saves insertion order; AddHistoryRow normally inserts newest at front.
            Assert.AreEqual("Spiral", second.History[0].Dataset);
            Assert.AreEqual("XOR", second.History[1].Dataset);
        }
        finally { DeleteTemp(temp); }
    }

    [TestMethod]
    public void LoadFromDisk_MissingFileLeavesExistingHistory()
    {
        var temp = CreateTempPath();
        try
        {
            File.Delete(temp);
            var vm = new HistoryViewModel(temp);
            // Clear would write []; construct and then populate while suppressing? Use Save then delete, then restore existing.
            vm.History.Clear();
            var existing = new RunHistoryRow { Dataset = "keep" };
            // Populate without causing missing-file load; just verify missing-file Load itself leaves current rows.
            // Constructor Load would have seen missing; add row then delete saved file, retain in-memory, then call Load.
            vm.History.Add(existing); // saves
            File.Delete(temp);
            var countBefore = vm.History.Count;

            vm.LoadFromDisk();

            Assert.AreEqual(countBefore, vm.History.Count);
            Assert.AreEqual(existing, vm.History[0]);
        }
        finally { DeleteTemp(temp); }
    }

    [TestMethod]
    public void LoadFromDisk_CorruptedFileLeavesExistingHistory()
    {
        var temp = CreateTempPath();
        try
        {
            var vm = new HistoryViewModel(temp);
            vm.AddHistoryRow(new RunHistoryRow { Dataset = "keep" });
            File.WriteAllText(temp, "{ not valid json");

            vm.LoadFromDisk();

            Assert.AreEqual(1, vm.History.Count);
            Assert.AreEqual("keep", vm.History[0].Dataset);
        }
        finally { DeleteTemp(temp); }
    }

    [TestMethod]
    public void LoadFromDisk_EmptySavedListClearsHistory()
    {
        var temp = CreateTempPath();
        try
        {
            var vm = new HistoryViewModel(temp);
            vm.AddHistoryRow(new RunHistoryRow { Dataset = "remove" });
            RunHistoryStore.Save([], temp);

            vm.LoadFromDisk();

            Assert.AreEqual(0, vm.History.Count);
        }
        finally { DeleteTemp(temp); }
    }

    [TestMethod]
    public void LoadFromDisk_RestoresOnlyFirstFiftyRows()
    {
        var temp = CreateTempPath();
        try
        {
            var rows = Enumerable.Range(1, 60).Select(i => new RunHistoryRow { Dataset = $"run {i}" }).ToList();
            RunHistoryStore.Save(rows, temp);
            var vm = new HistoryViewModel(temp); // constructor LoadFromDisk not called; call explicitly on empty.

            vm.LoadFromDisk();

            Assert.AreEqual(HistoryViewModel.MaxRows, vm.History.Count);
            Assert.AreEqual("run 1", vm.History[0].Dataset);
            Assert.AreEqual("run 50", vm.History[^1].Dataset);
        }
        finally { DeleteTemp(temp); }
    }

    [TestMethod]
    public void SelectedRow_EnablesLoadAndContinueOnlyWhenRestorable()
    {
        var temp = CreateTempPath();
        try
        {
            var vm = new HistoryViewModel(temp);
            Assert.IsFalse(vm.LoadSelectedCommand.CanExecute(null));
            Assert.IsFalse(vm.ContinueTrainingCommand.CanExecute(null));

            var withoutConfig = new RunHistoryRow { Dataset = "legacy" };
            vm.History.Add(withoutConfig);
            vm.SelectedRow = withoutConfig;
            Assert.IsFalse(vm.LoadSelectedCommand.CanExecute(null), "Legacy rows without a config cannot be restored.");
            Assert.IsFalse(vm.ContinueTrainingCommand.CanExecute(null));

            var config = CreateUiConfig();
            var networkPath = Path.Combine(Path.GetDirectoryName(temp)!, "networks", "run-1.json");
            Directory.CreateDirectory(Path.GetDirectoryName(networkPath)!);
            File.WriteAllText(networkPath, "{}");
            var restorable = new RunHistoryRow { Dataset = "Spiral", Config = config, NetworkFile = "networks/run-1.json" };
            vm.History.Add(restorable);
            vm.SelectedRow = restorable;

            Assert.IsTrue(vm.LoadSelectedCommand.CanExecute(null));
            Assert.IsTrue(vm.ContinueTrainingCommand.CanExecute(null));

            File.Delete(networkPath);
            Assert.IsTrue(vm.LoadSelectedCommand.CanExecute(null), "Structure can still be restored without weights.");
            Assert.IsFalse(vm.ContinueTrainingCommand.CanExecute(null), "Continue requires saved weights.");
        }
        finally { DeleteTemp(temp); }
    }

    [TestMethod]
    public void LoadSelected_RaisesRequestWithSelectedRow()
    {
        var temp = CreateTempPath();
        try
        {
            var vm = new HistoryViewModel(temp);
            var row = new RunHistoryRow { Dataset = "Spiral", Config = CreateUiConfig() };
            vm.History.Add(row);
            RunHistoryRow? requested = null;
            vm.LoadRequested += r => requested = r;

            Assert.IsFalse(vm.LoadSelectedCommand.CanExecute(null));
            vm.SelectedRow = row;
            vm.LoadSelectedCommand.Execute(null);

            Assert.AreSame(row, requested);
        }
        finally { DeleteTemp(temp); }
    }

    [TestMethod]
    public void ContinueSelected_RequiresSavedWeightsAndRaisesRequest()
    {
        var temp = CreateTempPath();
        try
        {
            var vm = new HistoryViewModel(temp);
            var networkPath = Path.Combine(Path.GetDirectoryName(temp)!, "networks", "run-2.json");
            Directory.CreateDirectory(Path.GetDirectoryName(networkPath)!);
            File.WriteAllText(networkPath, "{}");
            var row = new RunHistoryRow { Dataset = "Spiral", Config = CreateUiConfig(), NetworkFile = "networks/run-2.json" };
            vm.History.Add(row);
            RunHistoryRow? requested = null;
            vm.ContinueRequested += r => requested = r;

            vm.SelectedRow = row;
            vm.ContinueTrainingCommand.Execute(null);

            Assert.AreSame(row, requested);
            Assert.AreEqual(Path.GetFullPath(networkPath), vm.ResolveNetworkPath(row));
        }
        finally { DeleteTemp(temp); }
    }

    private static UiRunConfig CreateUiConfig() => new()
    {
        Dataset = "Spiral",
        Epochs = 123,
        BatchSize = 64,
        LearningRate = 0.01f
    };

    private static string CreateTempPath()
    {
        var dir = Path.Combine(Path.GetTempPath(), "HyperAI_WPF.Tests", Guid.NewGuid().ToString("N"));
        Directory.CreateDirectory(dir);
        return Path.Combine(dir, "run-history.json");
    }

    private static void DeleteTemp(string path)
    {
        try
        {
            var dir = Path.GetDirectoryName(path);
            if (dir != null && Directory.Exists(dir)) Directory.Delete(dir, recursive: true);
        }
        catch { }
    }
}
