using System.Threading;
using HyperAI_WPF.Views;

namespace HyperAI_WPF.Tests;

[TestClass]
public sealed class ResultsViewTests
{
    [TestMethod]
    public void ResultsView_PreservesOriginalResultTextBoxSettings()
    {
        RunOnSta(() =>
        {
            var view = new ResultsView();
            var textBox = view.TxtResultView;

            Assert.IsNotNull(textBox);
            Assert.IsTrue(textBox.IsReadOnly);
            Assert.IsTrue(textBox.AcceptsReturn);
            Assert.AreEqual("NoWrap", textBox.TextWrapping.ToString());
            Assert.AreEqual("Auto", textBox.VerticalScrollBarVisibility.ToString());
            Assert.AreEqual("Auto", textBox.HorizontalScrollBarVisibility.ToString());
            Assert.AreEqual(10.0, textBox.Margin.Left);
            Assert.AreEqual(10.0, textBox.Margin.Top);
            Assert.AreEqual(10.0, textBox.Margin.Right);
            Assert.AreEqual(10.0, textBox.Margin.Bottom);
            Assert.AreEqual(13.0, textBox.FontSize);
            Assert.IsTrue(textBox.FontFamily.Source.Contains("Consolas", StringComparison.OrdinalIgnoreCase));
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

        if (error != null) System.Runtime.ExceptionServices.ExceptionDispatchInfo.Capture(error).Throw();
    }
}
