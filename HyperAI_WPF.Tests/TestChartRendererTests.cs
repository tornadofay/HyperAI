using System.Runtime.ExceptionServices;
using HyperAI_WPF.Charts;
using HyperAI_WPF.Models;
using HyperAI_WPF.Services;
using ScottPlot.WPF;

namespace HyperAI_WPF.Tests;

[TestClass]
public sealed class TestChartRendererTests
{
    [TestMethod]
    public void Render_DrawsAllFourChartsWithoutThrowing()
    {
        RunOnSta(() =>
        {
            var actual = new WpfPlot();
            var predicted = new WpfPlot();
            var confusion = new WpfPlot();
            var perClass = new WpfPlot();

            var result = new NetworkEvaluationResult(
                "Circles",
                0.25f,
                0.75f,
                4,
                3,
                [
                    new ScatterPoint(0, 0, 0, 0),
                    new ScatterPoint(1, 1, 0, 1),
                    new ScatterPoint(2, 2, 1, 1),
                    new ScatterPoint(3, 3, 1, 1)
                ],
                "summary",
                2,
                new int[,] { { 1, 1 }, { 0, 2 } },
                new[] { 2, 2 },
                new[] { 0.5f, 1f });

            TestChartRenderer.Render(actual, predicted, confusion, perClass, result);

            Assert.IsTrue(actual.Plot.GetPlottables().Any());
            Assert.IsTrue(predicted.Plot.GetPlottables().Any());
            Assert.IsTrue(confusion.Plot.GetPlottables().Any());
            Assert.IsTrue(perClass.Plot.GetPlottables().Any());
        });
    }

    [TestMethod]
    public void Render_NullPlotsAndEmptyData_AreNoOp()
    {
        var result = new NetworkEvaluationResult(
            "XOR", 0f, 0f, 0, 0, [], "", 2, new int[2, 2], new[] { 0, 0 }, new[] { 0f, 0f });

        TestChartRenderer.Render(null, null, null, null, result);

        RunOnSta(() =>
        {
            var plot = new WpfPlot();
            TestChartRenderer.DrawConfusionMatrix(plot, null);
            TestChartRenderer.DrawPerClassAccuracy(plot, null);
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
