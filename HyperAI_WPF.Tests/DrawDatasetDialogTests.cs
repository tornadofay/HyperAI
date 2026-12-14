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
                var canvas = (System.Windows.Controls.Canvas)(dialog.FindName("DrawCanvas") ?? throw new InvalidOperationException("DrawCanvas not found."));
                Assert.IsNotNull(canvas.Background, "The canvas needs a background to receive mouse input across its whole area.");
                Assert.IsTrue(canvas.IsHitTestVisible);
                Assert.AreEqual(System.Windows.Input.Cursors.Cross, canvas.Cursor);
                Assert.IsNotNull(dialog.FindName("TxtStatus"));
                Assert.IsNotNull(dialog.FindName("RdoClass0"));
                Assert.IsNotNull(dialog.FindName("RdoClass1"));
                Assert.IsNotNull(dialog.FindName("RdoClass2"));
            }
            finally
            {
                Environment.SetEnvironmentVariable("LOCALAPPDATA", previousLocalAppData);
                try { Directory.Delete(temp, recursive: true); } catch { }
            }
        });
    }

    [TestMethod]
    public void NormalizePoint_MapsCanvasCornersToNetworkSpace()
    {
        var topLeft = DrawDatasetDialog.NormalizePoint(new Point(0, 0), 400, 200, label: 1);
        var bottomRight = DrawDatasetDialog.NormalizePoint(new Point(400, 200), 400, 200, label: 0);
        var center = DrawDatasetDialog.NormalizePoint(new Point(200, 100), 400, 200, label: 1);

        Assert.IsNotNull(topLeft);
        Assert.AreEqual(-1.0, topLeft!.X, 1e-9);
        Assert.AreEqual(1.0, topLeft.Y, 1e-9);
        Assert.AreEqual(1, topLeft.Label);

        Assert.IsNotNull(bottomRight);
        Assert.AreEqual(1.0, bottomRight!.X, 1e-9);
        Assert.AreEqual(-1.0, bottomRight.Y, 1e-9);
        Assert.AreEqual(0, bottomRight.Label);

        Assert.IsNotNull(center);
        Assert.AreEqual(0.0, center!.X, 1e-9);
        Assert.AreEqual(0.0, center.Y, 1e-9);
        Assert.IsNull(DrawDatasetDialog.NormalizePoint(new Point(10, 10), 0, 0, label: 0));

        Assert.AreEqual(2, DrawDatasetDialog.NormalizePoint(new Point(200, 100), 400, 200, label: 7)!.Label,
            "Labels are clamped to the supported range.");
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
