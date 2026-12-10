using System.Windows.Controls;

namespace HyperAI_WPF.Views;

public partial class ResultsView : UserControl
{
    public ResultsView()
    {
        InitializeComponent();
    }

    public TextBox TxtResultView => (TextBox)FindName("TxtResult");
}
