using System.Windows.Controls;

namespace HyperAI_WPF.Views;

public partial class AdvancedView : UserControl
{
    public AdvancedView()
    {
        InitializeComponent();
    }

    public CheckBox ChkUseBatchArenaView => (CheckBox)FindName("ChkUseBatchArena");
    public CheckBox ChkEnableCheckpointingView => (CheckBox)FindName("ChkEnableCheckpointing");
    public TextBox TxtCheckpointDirectoryView => (TextBox)FindName("TxtCheckpointDirectory");
    public Wpf.Ui.Controls.NumberBox TxtCheckpointIntervalView => (Wpf.Ui.Controls.NumberBox)FindName("TxtCheckpointInterval");
}
