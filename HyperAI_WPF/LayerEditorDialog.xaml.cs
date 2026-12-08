using System.Globalization;
using System.Windows;
using HyperMath.src.Core.ActivationFunctions;
using HyperMath.src.Core.Initializers;
using HyperAI_WPF.Models;
using HyperAI_WPF.Services;

namespace HyperAI_WPF;

public partial class LayerEditorDialog : Window
{
    public LayerRow? Result { get; private set; }

    private readonly int _suggestedFeatures;

    public LayerEditorDialog(LayerRow? existing = null, int suggestedFeatures = 0)
    {
        InitializeComponent();
        _suggestedFeatures = suggestedFeatures;

        CmbLayerType.ItemsSource = LayerRegistry.Names.ToList();
        CmbActivation.ItemsSource = Enum.GetNames(typeof(ActivationFunctionType));
        CmbInitializer.ItemsSource = Enum.GetNames(typeof(InitializerType));

        var row = existing ?? new LayerRow("Dense", Math.Max(1, suggestedFeatures), Math.Max(1, suggestedFeatures), "Relu", "He");
        CmbLayerType.SelectedItem = LayerRegistry.Names.Contains(row.Type) ? row.Type : "Dense";
        CmbActivation.SelectedItem = string.IsNullOrWhiteSpace(row.Activation) ? "Relu" : row.Activation;
        CmbInitializer.SelectedItem = string.IsNullOrWhiteSpace(row.Initializer) ? "He" : row.Initializer;
        TxtInputSize.Text = row.InputSize.ToString();
        TxtOutputSize.Text = row.OutputSize.ToString();

        if (row.Type == "BatchNorm")
        {
            TxtParam1.Text = row.Momentum.ToString(CultureInfo.InvariantCulture);
            TxtParam2.Text = row.Epsilon.ToString(CultureInfo.InvariantCulture);
        }
        else if (row.Type == "Dropout")
        {
            TxtParam1.Text = row.DropoutRate.ToString(CultureInfo.InvariantCulture);
            TxtParam2.Text = "0";
        }
        else if (row.Type == "Conv2D")
        {
            TxtParam1.Text = row.KernelSize.ToString(CultureInfo.InvariantCulture);
            TxtParam2.Text = row.Padding.ToString(CultureInfo.InvariantCulture);
        }
        else
        {
            TxtParam1.Text = "0.9";
            TxtParam2.Text = "0.00001";
        }

        ApplySchema(row.Type);
    }

    private void LayerType_Changed(object sender, System.Windows.Controls.SelectionChangedEventArgs e)
    {
        ApplySchema(CmbLayerType.SelectedItem?.ToString() ?? "Dense");
    }

    private void ApplySchema(string type)
    {
        var def = LayerRegistry.Get(type);
        var s = def.Schema;

        LblActivation.Visibility = CmbActivation.Visibility = s.ShowActivation ? Visibility.Visible : Visibility.Collapsed;
        LblInitializer.Visibility = CmbInitializer.Visibility = s.ShowInitializer ? Visibility.Visible : Visibility.Collapsed;
        LblInputSize.Visibility = TxtInputSize.Visibility = s.ShowInput ? Visibility.Visible : Visibility.Collapsed;
        LblOutputSize.Visibility = TxtOutputSize.Visibility = s.ShowOutput ? Visibility.Visible : Visibility.Collapsed;
        LblOutputSize.Text = s.OutputLabel;
        TxtOutputSize.IsReadOnly = type == "BatchNorm";
        TxtOutputSize.Background = type == "BatchNorm" ? System.Windows.Media.Brushes.WhiteSmoke : System.Windows.Media.Brushes.White;

        LblParam1.Visibility = TxtParam1.Visibility = s.ShowParam1 ? Visibility.Visible : Visibility.Collapsed;
        LblParam2.Visibility = TxtParam2.Visibility = s.ShowParam2 ? Visibility.Visible : Visibility.Collapsed;
        LblParam1.Text = s.Param1Label;
        LblParam2.Text = s.Param2Label;
        TxtHint.Text = s.Description ?? "";

        if (type == "BatchNorm")
        {
            if (_suggestedFeatures > 0 && (!int.TryParse(TxtOutputSize.Text, out var f) || f <= 0))
                TxtOutputSize.Text = _suggestedFeatures.ToString();
            if (string.IsNullOrWhiteSpace(TxtParam1.Text) || TxtParam1.Text == "0") TxtParam1.Text = "0.9";
            if (string.IsNullOrWhiteSpace(TxtParam2.Text) || TxtParam2.Text == "0") TxtParam2.Text = "0.00001";
        }
        else if (type == "Dropout")
        {
            if (string.IsNullOrWhiteSpace(TxtParam1.Text) || TxtParam1.Text == "0") TxtParam1.Text = "0.2";
        }
        else if (type == "Conv2D")
        {
            if (string.IsNullOrWhiteSpace(TxtParam1.Text) || TxtParam1.Text == "0") TxtParam1.Text = "3";
            if (string.IsNullOrWhiteSpace(TxtParam2.Text)) TxtParam2.Text = "1";
        }
    }

    private void Save_Click(object sender, RoutedEventArgs e)
    {
        int.TryParse(TxtInputSize.Text, out var inSize);
        int.TryParse(TxtOutputSize.Text, out var outSize);
        float.TryParse(TxtParam1.Text, NumberStyles.Float, CultureInfo.InvariantCulture, out var p1);
        float.TryParse(TxtParam2.Text, NumberStyles.Float, CultureInfo.InvariantCulture, out var p2);
        var type = CmbLayerType.SelectedItem?.ToString() ?? "Dense";

        var row = new LayerRow(
            type,
            Math.Max(1, inSize),
            Math.Max(1, outSize),
            CmbActivation.SelectedItem?.ToString() ?? "Relu",
            CmbInitializer.SelectedItem?.ToString() ?? "He");

        if (type == "Dropout") row.DropoutRate = p1 > 0 ? p1 : 0.2f;
        if (type == "BatchNorm") { row.Momentum = p1 > 0 ? p1 : 0.9f; row.Epsilon = p2 > 0 ? p2 : 0.00001f; }
        if (type == "Conv2D") { row.KernelSize = (int)(p1 > 0 ? p1 : 3); row.Stride = 1; row.Padding = (int)Math.Max(0, p2); }

        Result = row;
        DialogResult = true;
    }

    private void Cancel_Click(object sender, RoutedEventArgs e)
    {
        DialogResult = false;
    }
}
