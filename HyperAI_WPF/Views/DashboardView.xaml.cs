using System.ComponentModel;
using System.Windows;
using System.Windows.Controls;
using HyperAI_WPF.Charts;
using HyperAI_WPF.Services;
using HyperAI_WPF.ViewModels;
using ScottPlot.WPF;

namespace HyperAI_WPF.Views;

public partial class DashboardView : UserControl
{
    private ProgressViewModel? _observedViewModel;

    public DashboardView()
    {
        InitializeComponent();
        DataContextChanged += (_, _) => AttachViewModel();
        Loaded += (_, _) => AttachViewModel();
        Unloaded += (_, _) => DetachViewModel();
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

    private void AttachViewModel()
    {
        var vm = Vm;
        if (ReferenceEquals(_observedViewModel, vm)) return;

        DetachViewModel();
        _observedViewModel = vm;
        if (_observedViewModel != null)
            _observedViewModel.PropertyChanged += OnViewModelPropertyChanged;
    }

    private void DetachViewModel()
    {
        if (_observedViewModel == null) return;
        _observedViewModel.PropertyChanged -= OnViewModelPropertyChanged;
        _observedViewModel = null;
    }

    private void OnViewModelPropertyChanged(object? sender, PropertyChangedEventArgs e)
    {
        if (e.PropertyName is nameof(ProgressViewModel.ShowCorrectness) or nameof(ProgressViewModel.SnapshotIndex))
            RenderPredictionPoints();
    }

    public void RenderDatasetPreview(DatasetPreviewResult preview)
    {
        if (Vm != null) Vm.PreviewInfo = preview.Info;
        ChartRenderer.DrawScatter(PlotDatasetPreviewView, "", preview.Points, showLegend: false);
    }

    public void RenderPredictionPoints()
    {
        if (Vm == null)
        {
            DashboardChartRenderer.DrawPredictionChart(PlotPredictionsView, new ProgressViewModel());
            return;
        }

        DashboardChartRenderer.RenderPredictionPoints(PlotPredictionsView, Vm, Vm.ShowCorrectness);
    }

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
}
