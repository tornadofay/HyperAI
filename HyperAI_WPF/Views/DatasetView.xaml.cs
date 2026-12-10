using System.Windows;
using System.Windows.Controls;

namespace HyperAI_WPF.Views;

public partial class DatasetView : UserControl
{
    public DatasetView()
    {
        InitializeComponent();
        // Fallbacks for standalone/test construction without DataContext.
        if (CmbDatasetView.ItemsSource == null)
        {
            CmbDatasetView.ItemsSource = ViewModels.DatasetViewModel.BuiltInDatasets;
            CmbDatasetView.SelectedItem = "Spiral";
        }
        if (CmbDifficultyView.ItemsSource == null)
        {
            CmbDifficultyView.ItemsSource = new[] { "Easy", "Medium", "Hard" };
            CmbDifficultyView.SelectedItem = "Medium";
        }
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
        if (dlg.ShowDialog(Window.GetWindow(this)) == true)
        {
            // Two-way binding (UpdateSourceTrigger=PropertyChanged) writes this to the VM.
            TxtCustomPathView.Text = dlg.FileName;
        }
    }
}
