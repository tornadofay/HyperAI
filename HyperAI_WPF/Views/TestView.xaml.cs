using System.Windows.Controls;
using ScottPlot.WPF;

namespace HyperAI_WPF.Views;

public partial class TestView : UserControl
{
    public TestView()
    {
        InitializeComponent();
    }

    public TextBox TxtNetworkFileView => (TextBox)FindName("TxtNetworkFile");
    public TextBlock TxtTestStatusView => (TextBlock)FindName("TxtTestStatus");
    public TextBlock TxtTestResultView => (TextBlock)FindName("TxtTestResult");
    public Button BtnEvaluateView => (Button)FindName("BtnEvaluate");
    public WpfPlot PlotTestView => (WpfPlot)FindName("PlotTest");
}
