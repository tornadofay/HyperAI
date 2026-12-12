using System.ComponentModel;
using HyperAI_WPF.Models;
using HyperAI_WPF.Services;
using HyperMath.src.Core.ActivationFunctions;
using HyperMath.src.Core.Initializers;

namespace HyperAI_WPF.ViewModels;

/// <summary>
/// State and schema rules for the layer editor dialog. The view only binds and saves the result.
/// </summary>
public sealed class LayerEditorViewModel : INotifyPropertyChanged
{
    public event PropertyChangedEventHandler? PropertyChanged;
    private void Raise(string name) => PropertyChanged?.Invoke(this, new PropertyChangedEventArgs(name));

    private readonly int _suggestedFeatures;

    public IReadOnlyList<string> LayerTypes { get; } = LayerRegistry.Names.ToList();
    public IReadOnlyList<string> Activations { get; } = Enum.GetNames(typeof(ActivationFunctionType));
    public IReadOnlyList<string> Initializers { get; } = Enum.GetNames(typeof(InitializerType));

    private string _selectedLayerType = "Dense";
    public string SelectedLayerType
    {
        get => _selectedLayerType;
        set
        {
            if (_selectedLayerType == value) return;
            _selectedLayerType = value;
            Raise(nameof(SelectedLayerType));
            ApplySchema();
        }
    }

    private string _selectedActivation = "Relu";
    public string SelectedActivation { get => _selectedActivation; set { if (_selectedActivation == value) return; _selectedActivation = value; Raise(nameof(SelectedActivation)); } }

    private string _selectedInitializer = "He";
    public string SelectedInitializer { get => _selectedInitializer; set { if (_selectedInitializer == value) return; _selectedInitializer = value; Raise(nameof(SelectedInitializer)); } }

    private int _inputSize;
    public int InputSize { get => _inputSize; set { if (_inputSize == value) return; _inputSize = value; Raise(nameof(InputSize)); } }

    private int _outputSize;
    public int OutputSize { get => _outputSize; set { if (_outputSize == value) return; _outputSize = value; Raise(nameof(OutputSize)); } }

    private double _param1;
    public double Param1 { get => _param1; set { if (_param1 == value) return; _param1 = value; Raise(nameof(Param1)); } }

    private double _param2;
    public double Param2 { get => _param2; set { if (_param2 == value) return; _param2 = value; Raise(nameof(Param2)); } }

    private bool _showActivation;
    public bool ShowActivation { get => _showActivation; private set { if (_showActivation == value) return; _showActivation = value; Raise(nameof(ShowActivation)); } }

    private bool _showInitializer;
    public bool ShowInitializer { get => _showInitializer; private set { if (_showInitializer == value) return; _showInitializer = value; Raise(nameof(ShowInitializer)); } }

    private bool _showInput;
    public bool ShowInput { get => _showInput; private set { if (_showInput == value) return; _showInput = value; Raise(nameof(ShowInput)); } }

    private bool _showOutput;
    public bool ShowOutput { get => _showOutput; private set { if (_showOutput == value) return; _showOutput = value; Raise(nameof(ShowOutput)); } }

    private bool _showParam1;
    public bool ShowParam1 { get => _showParam1; private set { if (_showParam1 == value) return; _showParam1 = value; Raise(nameof(ShowParam1)); } }

    private bool _showParam2;
    public bool ShowParam2 { get => _showParam2; private set { if (_showParam2 == value) return; _showParam2 = value; Raise(nameof(ShowParam2)); } }

    private bool _isOutputReadOnly;
    public bool IsOutputReadOnly { get => _isOutputReadOnly; private set { if (_isOutputReadOnly == value) return; _isOutputReadOnly = value; Raise(nameof(IsOutputReadOnly)); } }

    private string _outputLabel = "Output size";
    public string OutputLabel { get => _outputLabel; private set { if (_outputLabel == value) return; _outputLabel = value; Raise(nameof(OutputLabel)); } }

    private string _param1Label = "Param 1";
    public string Param1Label { get => _param1Label; private set { if (_param1Label == value) return; _param1Label = value; Raise(nameof(Param1Label)); } }

    private string _param2Label = "Param 2";
    public string Param2Label { get => _param2Label; private set { if (_param2Label == value) return; _param2Label = value; Raise(nameof(Param2Label)); } }

    private string _hint = "";
    public string Hint { get => _hint; private set { if (_hint == value) return; _hint = value; Raise(nameof(Hint)); } }

    public LayerEditorViewModel(LayerRow? existing = null, int suggestedFeatures = 0)
    {
        _suggestedFeatures = suggestedFeatures;

        var row = existing ?? new LayerRow("Dense", Math.Max(1, suggestedFeatures), Math.Max(1, suggestedFeatures), "Relu", "He");
        _selectedLayerType = LayerTypes.Contains(row.Type) ? row.Type : "Dense";
        _selectedActivation = string.IsNullOrWhiteSpace(row.Activation) ? "Relu" : row.Activation;
        _selectedInitializer = string.IsNullOrWhiteSpace(row.Initializer) ? "He" : row.Initializer;
        _inputSize = row.InputSize;
        _outputSize = row.OutputSize;

        if (row.Type == "BatchNorm")
        {
            _param1 = row.Momentum;
            _param2 = row.Epsilon;
        }
        else if (row.Type == "Dropout")
        {
            _param1 = row.DropoutRate;
            _param2 = 0;
        }
        else if (row.Type == "Conv2D")
        {
            _param1 = row.KernelSize;
            _param2 = row.Padding;
        }
        else
        {
            _param1 = 0.9;
            _param2 = 0.00001;
        }

        ApplySchema();
    }

    private void ApplySchema()
    {
        var type = SelectedLayerType ?? "Dense";
        var schema = LayerRegistry.Get(type).Schema;

        ShowActivation = schema.ShowActivation;
        ShowInitializer = schema.ShowInitializer;
        ShowInput = schema.ShowInput;
        ShowOutput = schema.ShowOutput;
        OutputLabel = schema.OutputLabel;
        IsOutputReadOnly = type == "BatchNorm";
        ShowParam1 = schema.ShowParam1;
        ShowParam2 = schema.ShowParam2;
        Param1Label = schema.Param1Label;
        Param2Label = schema.Param2Label;
        Hint = schema.Description ?? "";

        if (type == "BatchNorm")
        {
            if (_suggestedFeatures > 0 && OutputSize <= 0) OutputSize = _suggestedFeatures;
            if (Param1 <= 0) Param1 = 0.9;
            if (Param2 <= 0) Param2 = 0.00001;
        }
        else if (type == "Dropout")
        {
            if (Param1 <= 0) Param1 = 0.2;
        }
        else if (type == "Conv2D")
        {
            if (Param1 <= 0) Param1 = 3;
        }
    }

    public LayerRow BuildResult()
    {
        int inSize = Math.Max(1, InputSize);
        int outSize = Math.Max(1, OutputSize);
        float p1 = (float)Param1;
        float p2 = (float)Param2;

        var row = new LayerRow(
            SelectedLayerType,
            inSize,
            outSize,
            string.IsNullOrWhiteSpace(SelectedActivation) ? "Relu" : SelectedActivation,
            string.IsNullOrWhiteSpace(SelectedInitializer) ? "He" : SelectedInitializer);

        if (SelectedLayerType == "Dropout") row.DropoutRate = p1 > 0 ? p1 : 0.2f;
        if (SelectedLayerType == "BatchNorm") { row.Momentum = p1 > 0 ? p1 : 0.9f; row.Epsilon = p2 > 0 ? p2 : 0.00001f; }
        if (SelectedLayerType == "Conv2D") { row.KernelSize = (int)(p1 > 0 ? p1 : 3); row.Stride = 1; row.Padding = (int)Math.Max(0, p2); }

        return row;
    }
}
