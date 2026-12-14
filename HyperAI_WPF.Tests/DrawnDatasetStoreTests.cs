using System.IO;
using HyperAI_WPF.Services;

namespace HyperAI_WPF.Tests;

[TestClass]
public sealed class DrawnDatasetStoreTests
{
    [TestMethod]
    public void SaveThenLoad_RoundTripsThreeClassPoints()
    {
        using var temp = new TempDirectory();
        var path = Path.Combine(temp.Path, "drawn.csv");
        var points = new List<DrawnPoint>
        {
            new(-0.75, 0.5, 0),
            new(0.25, -0.5, 1),
            new(0.9, 0.1, 2)
        };

        DrawnDatasetStore.Save(points, path);
        var loaded = DrawnDatasetStore.Load(path);

        Assert.AreEqual(3, loaded.Count);
        CollectionAssert.AreEqual(new[] { 0, 1, 2 }, loaded.Select(p => p.Label).ToArray());
        Assert.AreEqual(3, DrawnDatasetStore.GetClassCount(loaded));
        Assert.AreEqual(3, DrawnDatasetStore.GetClassCount(path));
    }

    [TestMethod]
    public void Save_EmptyPoints_DeletesExistingFile()
    {
        using var temp = new TempDirectory();
        var path = Path.Combine(temp.Path, "drawn.csv");
        DrawnDatasetStore.Save([new DrawnPoint(0, 0, 0)], path);
        Assert.IsTrue(File.Exists(path));

        DrawnDatasetStore.Save([], path);

        Assert.IsFalse(File.Exists(path));
        Assert.AreEqual(0, DrawnDatasetStore.Load(path).Count);
    }

    [TestMethod]
    public void Load_MissingOrCorruptedFile_ReturnsEmptyList()
    {
        using var temp = new TempDirectory();
        var path = Path.Combine(temp.Path, "drawn.csv");

        Assert.AreEqual(0, DrawnDatasetStore.Load(path).Count);

        File.WriteAllText(path, "x,y,label\nnot,a,point\n0.1,0.2,1\n0.3,0.4,5\n");
        var loaded = DrawnDatasetStore.Load(path);

        Assert.AreEqual(2, loaded.Count);
        Assert.AreEqual(1, loaded[0].Label);
        Assert.AreEqual(2, loaded[1].Label, "Labels above the supported class count are clamped to the last class.");
    }

    private sealed class TempDirectory : IDisposable
    {
        public string Path { get; }

        public TempDirectory()
        {
            Path = System.IO.Path.Combine(System.IO.Path.GetTempPath(), "HyperAI_WPF.Tests", Guid.NewGuid().ToString("N"));
            Directory.CreateDirectory(Path);
        }

        public void Dispose()
        {
            try { Directory.Delete(Path, recursive: true); } catch { }
        }
    }
}
