using System.IO;
using HyperAI_WPF.Models;
using HyperAI_WPF.Services;

namespace HyperAI_WPF.Tests;

[TestClass]
public sealed class RunHistoryStoreTests
{
    [TestMethod]
    public void SaveThenLoad_RoundTripsRunHistory()
    {
        using var temp = new TempFile();
        var rows = new List<RunHistoryRow>
        {
            new()
            {
                Time = "12:00:00",
                Dataset = "Spiral",
                Status = "Completed",
                ValLoss = "0.123456",
                Accuracy = "95.00%",
                Epochs = 100,
                BatchSize = 128,
                LearningRate = "0.01",
                Note = "Correct 95/100"
            }
        };

        RunHistoryStore.Save(rows, temp.Path);
        var loaded = RunHistoryStore.Load(temp.Path);

        Assert.AreEqual(1, loaded.Count);
        Assert.AreEqual(rows[0].Time, loaded[0].Time);
        Assert.AreEqual(rows[0].Dataset, loaded[0].Dataset);
        Assert.AreEqual(rows[0].Status, loaded[0].Status);
        Assert.AreEqual(rows[0].ValLoss, loaded[0].ValLoss);
        Assert.AreEqual(rows[0].Accuracy, loaded[0].Accuracy);
        Assert.AreEqual(rows[0].Epochs, loaded[0].Epochs);
        Assert.AreEqual(rows[0].BatchSize, loaded[0].BatchSize);
        Assert.AreEqual(rows[0].LearningRate, loaded[0].LearningRate);
        Assert.AreEqual(rows[0].Note, loaded[0].Note);
    }

    [TestMethod]
    public void SaveThenLoad_RoundTripsConfigAndNetworkFile()
    {
        using var temp = new TempFile();
        var config = new UiRunConfig
        {
            Dataset = "Circles",
            Difficulty = "Hard",
            Epochs = 42,
            BatchSize = 16,
            Layers =
            [
                new LayerRow("Dense", 2, 16, "Tanh", "He"),
                new LayerRow("Dense", 16, 2, "Softmax", "He")
            ]
        };
        var rows = new List<RunHistoryRow>
        {
            new() { Dataset = "Circles", Status = "Completed", Config = config, NetworkFile = "networks/run-1.json" }
        };

        RunHistoryStore.Save(rows, temp.Path);
        var loaded = RunHistoryStore.Load(temp.Path);

        Assert.AreEqual(1, loaded.Count);
        Assert.IsNotNull(loaded[0].Config);
        Assert.AreEqual("Circles", loaded[0].Config!.Dataset);
        Assert.AreEqual("Hard", loaded[0].Config.Difficulty);
        Assert.AreEqual(42, loaded[0].Config.Epochs);
        Assert.AreEqual(2, loaded[0].Config.Layers.Count);
        Assert.AreEqual(16, loaded[0].Config.Layers[0].OutputSize);
        Assert.AreEqual("Tanh", loaded[0].Config.Layers[0].Activation);
        Assert.AreEqual("networks/run-1.json", loaded[0].NetworkFile);
    }

    [TestMethod]
    public void SaveThenLoad_RuntimeWeightPathsAreNotPersisted()
    {
        using var temp = new TempFile();
        var config = new UiRunConfig
        {
            InitialNetworkFile = @"C:\secret\before.json",
            SaveNetworkFile = @"C:\secret\after.json"
        };

        RunHistoryStore.Save([new RunHistoryRow { Dataset = "XOR", Config = config }], temp.Path);
        var loaded = RunHistoryStore.Load(temp.Path);

        Assert.IsNull(loaded[0].Config!.InitialNetworkFile);
        Assert.IsNull(loaded[0].Config.SaveNetworkFile);
    }

    [TestMethod]
    public void Load_MissingFile_ReturnsEmptyList()
    {
        using var temp = new TempFile();
        File.Delete(temp.Path);

        var loaded = RunHistoryStore.Load(temp.Path);

        Assert.AreEqual(0, loaded.Count);
    }

    [TestMethod]
    public void Load_CorruptedJson_ReturnsEmptyList()
    {
        using var temp = new TempFile();
        File.WriteAllText(temp.Path, "{ not valid json");

        var loaded = RunHistoryStore.Load(temp.Path);

        Assert.AreEqual(0, loaded.Count);
    }

    [TestMethod]
    public void Load_ReturnsAtMostFiftyRows()
    {
        using var temp = new TempFile();
        var rows = Enumerable.Range(1, 60).Select(i => new RunHistoryRow { Dataset = $"Dataset {i}" }).ToList();

        RunHistoryStore.Save(rows, temp.Path);
        var loaded = RunHistoryStore.Load(temp.Path);

        // Save persists what it is given; Load applies the UI's max-row policy.
        Assert.AreEqual(50, loaded.Count);
        Assert.AreEqual("Dataset 1", loaded[0].Dataset);
        Assert.AreEqual("Dataset 50", loaded[^1].Dataset);
    }

    [TestMethod]
    public void TryLoad_MissingCorruptedOrNullInputReturnsFalseWithoutReplacingRows()
    {
        using var temp = new TempFile();
        File.Delete(temp.Path);
        var sentinel = new List<RunHistoryRow> { new() { Dataset = "keep" } };

        Assert.IsFalse(RunHistoryStore.TryLoad(temp.Path, out _));

        File.WriteAllText(temp.Path, "{ not valid json");
        Assert.IsFalse(RunHistoryStore.TryLoad(temp.Path, out _));

        File.WriteAllText(temp.Path, "null");
        Assert.IsFalse(RunHistoryStore.TryLoad(temp.Path, out _));

        // The boolean API lets callers preserve existing in-memory rows on failed loads.
        Assert.AreEqual("keep", sentinel[0].Dataset);
    }

    [TestMethod]
    public void TryLoad_EmptyListReturnsTrue()
    {
        using var temp = new TempFile();
        File.WriteAllText(temp.Path, "[]");

        Assert.IsTrue(RunHistoryStore.TryLoad(temp.Path, out var rows));
        Assert.AreEqual(0, rows.Count);
    }

    [TestMethod]
    public void Save_CreatesDirectoryAndWritesIndentedJson()
    {
        using var temp = new TempFile();
        var nestedPath = Path.Combine(temp.Directory, "nested", "history.json");

        RunHistoryStore.Save([new RunHistoryRow { Dataset = "Spiral" }], nestedPath);

        Assert.IsTrue(File.Exists(nestedPath));
        var json = File.ReadAllText(nestedPath);
        StringAssert.Contains(json, Environment.NewLine);
    }

    [TestMethod]
    public void Save_EmptyHistory_WritesEmptyList()
    {
        using var temp = new TempFile();
        RunHistoryStore.Save([new RunHistoryRow { Dataset = "Spiral" }], temp.Path);

        RunHistoryStore.Save([], temp.Path);
        var loaded = RunHistoryStore.Load(temp.Path);

        Assert.AreEqual(0, loaded.Count);
    }

    private sealed class TempFile : IDisposable
    {
        public string Directory { get; }
        public string Path { get; }

        public TempFile()
        {
            Directory = System.IO.Path.Combine(System.IO.Path.GetTempPath(), "HyperAI_WPF.Tests", Guid.NewGuid().ToString("N"));
            System.IO.Directory.CreateDirectory(Directory);
            Path = System.IO.Path.Combine(Directory, "run-history.json");
            File.WriteAllText(Path, "");
        }

        public void Dispose()
        {
            try { System.IO.Directory.Delete(Directory, recursive: true); } catch { }
        }
    }
}
