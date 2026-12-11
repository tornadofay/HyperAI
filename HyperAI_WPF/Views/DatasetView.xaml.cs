using System.Windows;
using System.Windows.Controls;

namespace HyperAI_WPF.Views;

public partial class DatasetView : UserControl
{
    public DatasetView()
    {
        InitializeComponent();
    }

    public ComboBox CmbDatasetView => (ComboBox)FindName("CmbDataset");
    public ComboBox CmbDifficultyView => (ComboBox)FindName("CmbDifficulty");
    public Wpf.Ui.Controls.NumberBox TxtSpiralClassesView => (Wpf.Ui.Controls.NumberBox)FindName("TxtSpiralClasses");
    public Wpf.Ui.Controls.NumberBox TxtSpiralSamplesView => (Wpf.Ui.Controls.NumberBox)FindName("TxtSpiralSamples");
    public Wpf.Ui.Controls.NumberBox TxtSeedView => (Wpf.Ui.Controls.NumberBox)FindName("TxtSeed");
    public Wpf.Ui.Controls.NumberBox TxtValidationSplitView => (Wpf.Ui.Controls.NumberBox)FindName("TxtValidationSplit");
    public TextBox TxtCustomPathView => (TextBox)FindName("TxtCustomPath");

    private void BrowseCsv_Click(object sender, RoutedEventArgs e)
    {
        var dlg = new Microsoft.Win32.OpenFileDialog
        {
            Filter = "CSV files (*.csv)|*.csv|All files (*.*)|*.*",
            Title = "Select classification CSV"
        };
        if (dlg.ShowDialog(Window.GetWindow(this)) != true) return;

        if (DataContext is ViewModels.DatasetViewModel vm) vm.CustomPath = dlg.FileName;
        else TxtCustomPathView.Text = dlg.FileName;
    }
}
