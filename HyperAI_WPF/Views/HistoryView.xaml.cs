using System.Windows.Controls;

namespace HyperAI_WPF.Views;

public partial class HistoryView : UserControl
{
    public HistoryView()
    {
        InitializeComponent();
    }

    public ListView GridHistoryView => (ListView)FindName("GridHistory");
}
