using System.Windows;
using System.Windows.Controls;
using HyperAI_WPF.Charts;
using HyperAI_WPF.ViewModels;
using ScottPlot.WPF;

namespace HyperAI_WPF.Views;

public partial class DashboardView : UserControl
{
    public DashboardView()
    {
        InitializeComponent();
        // Preserve original default when no DataContext/binding source is attached.
        SldPredictionSnapshotView.SetCurrentValue(System.Windows.Controls.Primitives.RangeBase.MaximumProperty, 0d);
        SldPredictionSnapshotView.SetCurrentValue(System.Windows.Controls.Primitives.RangeBase.ValueProperty, 0d);
    }

    public ProgressBar PrgEpochView => (ProgressBar)FindName("PrgEpoch");
    public ProgressBar PrgBatchView => (ProgressBar)FindName("PrgBatch");
    public TextBlock LblStatusView => (TextBlock)FindName("LblStatus");
    public TextBlock TxtDataSummaryView => (TextBlock)FindName("TxtDataSummary");
    public TextBox TxtProgressView => (TextBox)FindName("TxtProgress");
    public CheckBox ChkShowCorrectnessView => (CheckBox)FindName("ChkShowCorrectness");
    public Slider SldPredictionSnapshotView => (Slider)FindName("SldPredictionSnapshot");
    public TextBlock TxtSnapshotInfoView => (TextBlock)FindName("TxtSnapshotInfo");
    public TextBlock TxtPreviewInfoView => (TextBlock)FindName("TxtPreviewInfo");
    public WpfPlot PlotDatasetPreviewView => (WpfPlot)FindName("PlotDatasetPreview");
    public WpfPlot PlotPredictionsView => (WpfPlot)FindName("PlotPredictions");
    public WpfPlot PlotValidationView => (WpfPlot)FindName("PlotValidation");
    public WpfPlot PlotBatchView => (WpfPlot)FindName("PlotBatch");
    public WpfPlot PlotSmoothedView => (WpfPlot)FindName("PlotSmoothed");
    public WpfPlot PlotDeltaView => (WpfPlot)FindName("PlotDelta");

    private ProgressViewModel? Vm => DataContext as ProgressViewModel;

    public void RenderPredictionPoints() => DashboardChartRenderer.RenderPredictionPoints(PlotPredictionsView, Vm ?? new ProgressViewModel(), ChkShowCorrectnessView?.IsChecked == true);

    public void DrawChart()
    {
        if (Vm == null) return;
        DashboardChartRenderer.DrawChart(PlotValidationView, PlotBatchView, PlotSmoothedView, PlotDeltaView, PlotPredictionsView, Vm);
    }

    public void DrawPredictionChart()
    {
        if (Vm == null) { DashboardChartRenderer.DrawPredictionChart(PlotPredictionsView, new ProgressViewModel()); return; }
        DashboardChartRenderer.DrawPredictionChart(PlotPredictionsView, Vm);
    }

    private void PredictionView_Checked(object sender, RoutedEventArgs e)
    {
        if (!IsLoaded) return;
        RenderPredictionPoints();
    }

    private void PredictionSnapshot_ValueChanged(object sender, RoutedPropertyChangedEventArgs<double> e)
    {
        if (!IsLoaded || Vm == null) return;
        int requestedIndex = (int)Math.Round(SldPredictionSnapshotView.Value);
        if (!Vm.SelectPredictionSnapshot(requestedIndex, out int idx)) return;
        RenderPredictionPoints();
        Vm.SetSnapshotInfo($"{idx + 1}/{Vm.PredictionSnapshots.Count}");
    }
}
