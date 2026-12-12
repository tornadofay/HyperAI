using System.IO;
using HyperAI_WPF.Services;

namespace HyperAI_WPF.Tests;

[TestClass]
public sealed class TrainedNetworkStoreTests
{
    [TestMethod]
    public void CreateNewPath_PlacesFileInsideNetworksFolder()
    {
        using var temp = new TempDirectory();
        var stamp = new DateTime(2026, 12, 12, 10, 30, 15, 250);

        var path = TrainedNetworkStore.CreateNewPath(temp.Path, stamp);

        Assert.AreEqual(Path.Combine(temp.Path, "networks"), Path.GetDirectoryName(path));
        StringAssert.Contains(Path.GetFileName(path), "20261212-103015-250");
        StringAssert.EndsWith(path, ".json");
    }

    [TestMethod]
    public void ToStoredPath_MissingFile_ReturnsNull()
    {
        using var temp = new TempDirectory();

        Assert.IsNull(TrainedNetworkStore.ToStoredPath(temp.Path, Path.Combine(temp.Path, "missing.json")));
        Assert.IsNull(TrainedNetworkStore.ToStoredPath(temp.Path, null));
        Assert.IsNull(TrainedNetworkStore.ToStoredPath(temp.Path, ""));
    }

    [TestMethod]
    public void ToStoredPath_ThenResolve_RoundTripsRelativePath()
    {
        using var temp = new TempDirectory();
        var networkPath = TrainedNetworkStore.CreateNewPath(temp.Path);
        Directory.CreateDirectory(Path.GetDirectoryName(networkPath)!);
        File.WriteAllText(networkPath, "{}");

        var stored = TrainedNetworkStore.ToStoredPath(temp.Path, networkPath);
        var resolved = TrainedNetworkStore.Resolve(temp.Path, stored);

        Assert.IsFalse(Path.IsPathRooted(stored), "Files under the history folder should be stored relative.");
        Assert.AreEqual(Path.GetFullPath(networkPath), resolved);
    }

    [TestMethod]
    public void ToStoredPath_OutsideHistoryFolder_KeepsAbsolutePath()
    {
        using var temp = new TempDirectory();
        using var other = new TempDirectory();
        var networkPath = Path.Combine(other.Path, "outside.json");
        File.WriteAllText(networkPath, "{}");

        var stored = TrainedNetworkStore.ToStoredPath(temp.Path, networkPath);

        Assert.AreEqual(Path.GetFullPath(networkPath), stored);
        Assert.AreEqual(Path.GetFullPath(networkPath), TrainedNetworkStore.Resolve(temp.Path, stored));
    }

    [TestMethod]
    public void Resolve_MissingOrBlankPath_ReturnsNull()
    {
        using var temp = new TempDirectory();

        Assert.IsNull(TrainedNetworkStore.Resolve(temp.Path, null));
        Assert.IsNull(TrainedNetworkStore.Resolve(temp.Path, ""));
        Assert.IsNull(TrainedNetworkStore.Resolve(temp.Path, "networks/missing.json"));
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
