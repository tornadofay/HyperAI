using System.Windows.Controls;
using ScottPlot.WPF;

namespace HyperAI_WPF.Views;

public partial class TestView : UserControl
{
    public TestView()
    {
        InitializeComponent();
    }

    public ComboBox CmbTestDatasetView => (ComboBox)FindName("CmbTestDataset");
    public TextBlock TxtTestStatusView => (TextBlock)FindName("TxtTestStatus");
    public TextBlock TxtTestResultView => (TextBlock)FindName("TxtTestResult");
    public Button BtnEvaluateView => (Button)FindName("BtnEvaluate");
    public WpfPlot PlotActualView => (WpfPlot)FindName("PlotActual");
    public WpfPlot PlotPredictedView => (WpfPlot)FindName("PlotPredicted");
    public WpfPlot PlotConfusionView => (WpfPlot)FindName("PlotConfusion");
    public WpfPlot PlotPerClassView => (WpfPlot)FindName("PlotPerClass");
}
