using System.IO;
using System.Runtime.ExceptionServices;
using System.Windows;
using HyperAI_WPF.Services;

namespace HyperAI_WPF.Tests;

[TestClass]
[DoNotParallelize]
public sealed class DrawDatasetDialogTests
{
    [TestMethod]
    public void Dialog_LoadsSavedPointsAndExposesCanvas()
    {
        RunOnSta(() =>
        {
            var temp = Path.Combine(Path.GetTempPath(), "HyperAI_WPF.Tests", Guid.NewGuid().ToString("N"));
            var previousLocalAppData = Environment.GetEnvironmentVariable("LOCALAPPDATA");
            Directory.CreateDirectory(temp);
            Environment.SetEnvironmentVariable("LOCALAPPDATA", temp);
            try
            {
                DrawnDatasetStore.Save(
                [
                    new DrawnPoint(-0.5, 0.5, 0),
                    new DrawnPoint(0.5, -0.5, 1)
                ]);

                var dialog = new DrawDatasetDialog();

                Assert.AreEqual(2, dialog.Points.Count);
                Assert.IsNotNull(dialog.FindName("DrawCanvas"));
                Assert.IsNotNull(dialog.FindName("TxtStatus"));
                Assert.IsNotNull(dialog.FindName("RdoClass0"));
                Assert.IsNotNull(dialog.FindName("RdoClass1"));
            }
            finally
            {
                Environment.SetEnvironmentVariable("LOCALAPPDATA", previousLocalAppData);
                try { Directory.Delete(temp, recursive: true); } catch { }
            }
        });
    }

    private static void RunOnSta(Action action)
    {
        Exception? error = null;
        var thread = new Thread(() =>
        {
            try { action(); }
            catch (Exception ex) { error = ex; }
        });
        thread.SetApartmentState(ApartmentState.STA);
        thread.Start();
        thread.Join();

        if (error != null) ExceptionDispatchInfo.Capture(error).Throw();
    }
}
