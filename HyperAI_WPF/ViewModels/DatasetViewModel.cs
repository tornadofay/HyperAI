using System.Collections.ObjectModel;
using System.ComponentModel;
using HyperAI_WPF.Services;
using HyperMath.src.Core.Tensor;

namespace HyperAI_WPF.ViewModels;

public sealed class DatasetViewModel : INotifyPropertyChanged
{
    public static readonly string[] BuiltInDatasets =
    [
        "XOR",
        "Noisy XOR",
        "Spiral",
        "Circles",
        "Moons",
        "Gaussian Blobs",
        "Concentric Rings",
        "Checkerboard",
        "Pinwheel",
        "Tiny Stripes (8x8, Conv2D)",
        "Tiny Squares (8x8, Conv2D)",
        "Custom (CSV)",
        "Custom (Drawn)"
    ];

    public ObservableCollection<string> Datasets { get; } = new(BuiltInDatasets);
    public ObservableCollection<string> Difficulties { get; } = new(["Easy", "Medium", "Hard"]);

    /// <summary>Raised by the view command; the window owns dialog creation.</summary>
    public Action? DrawCustomDatasetRequested { get; set; }
    public RelayCommand DrawCustomDatasetCommand { get; }

    public DatasetViewModel()
    {
        DrawCustomDatasetCommand = new RelayCommand(() => DrawCustomDatasetRequested?.Invoke());
    }

    string _selectedDataset = "Spiral";
    public string SelectedDataset { get => _selectedDataset; set { if (_selectedDataset == value) return; _selectedDataset = value; OnPropertyChanged(nameof(SelectedDataset)); } }

    string _difficulty = "Medium";
    public string Difficulty { get => _difficulty; set { if (_difficulty == value) return; _difficulty = value; OnPropertyChanged(nameof(Difficulty)); } }

    int _spiralSamples = 1000;
    public int SpiralSamples { get => _spiralSamples; set { if (_spiralSamples == value) return; _spiralSamples = value; OnPropertyChanged(nameof(SpiralSamples)); } }

    int _spiralClasses = 3;
    public int SpiralClasses { get => _spiralClasses; set { if (_spiralClasses == value) return; _spiralClasses = value; OnPropertyChanged(nameof(SpiralClasses)); } }

    int _spiralSeed = 42;
    public int SpiralSeed { get => _spiralSeed; set { if (_spiralSeed == value) return; _spiralSeed = value; OnPropertyChanged(nameof(SpiralSeed)); } }

    float _validationSplit = 0.2f;
    public float ValidationSplit { get => _validationSplit; set { if (Math.Abs(_validationSplit - value) < 0.0001f) return; _validationSplit = value; OnPropertyChanged(nameof(ValidationSplit)); } }

    string _customPath = "";
    public string CustomPath { get => _customPath; set { if (_customPath == value) return; _customPath = value ?? ""; OnPropertyChanged(nameof(CustomPath)); } }

    bool _difficultyEnabled = true; public bool DifficultyEnabled { get => _difficultyEnabled; set { if (_difficultyEnabled == value) return; _difficultyEnabled = value; OnPropertyChanged(nameof(DifficultyEnabled)); } }
    bool _seedEnabled = true; public bool SeedEnabled { get => _seedEnabled; set { if (_seedEnabled == value) return; _seedEnabled = value; OnPropertyChanged(nameof(SeedEnabled)); } }
    bool _validationSplitEnabled = true; public bool ValidationSplitEnabled { get => _validationSplitEnabled; set { if (_validationSplitEnabled == value) return; _validationSplitEnabled = value; OnPropertyChanged(nameof(ValidationSplitEnabled)); } }
    bool _samplesEnabled = true; public bool SamplesEnabled { get => _samplesEnabled; set { if (_samplesEnabled == value) return; _samplesEnabled = value; OnPropertyChanged(nameof(SamplesEnabled)); } }
    bool _classesEnabled = true; public bool ClassesEnabled { get => _classesEnabled; set { if (_classesEnabled == value) return; _classesEnabled = value; OnPropertyChanged(nameof(ClassesEnabled)); } }

    public bool SuppressPreview { get; set; }

    public event PropertyChangedEventHandler? PropertyChanged;
    private void OnPropertyChanged(string n) => PropertyChanged?.Invoke(this, new PropertyChangedEventArgs(n));

    public DatasetDefaults CreateDefaults(string dataset, int currentClasses, int currentSamples)
        => PresetFactory.CreateDatasetDefaults(dataset, currentClasses, currentSamples);

    public static bool CanRenderScatterPreview(Tensor<float> trainData)
        => trainData.Rank == 2 && trainData.Shape[1] >= 1;

    public static List<(double x, double y, int label)> BuildScatterPreview(Tensor<float> trainData, Tensor<float> trainLabels, int maxPoints = 2000)
    {
        var points = new List<(double x, double y, int label)>();
        if (!CanRenderScatterPreview(trainData)) return points;

        int totalRows = trainData.Shape[0];
        if (totalRows == 0) return points;

        int n = Math.Min(totalRows, Math.Max(1, maxPoints));
        int step = Math.Max(1, totalRows / n);
        for (int i = 0; i < totalRows; i += step)
        {
            double x = Convert.ToDouble(trainData[i, 0]);
            double y = trainData.Shape[1] > 1 ? Convert.ToDouble(trainData[i, 1]) : 0.0;
            int label = LabelForRow(trainLabels, i);
            points.Add((x, y, label));
        }

        return points;
    }

    /// <summary>
    /// Single-column labels are binary 0/1 values; multi-column labels are one-hot rows.
    /// Treating a 0/1 column as one-hot made every binary dataset show as class 0.
    /// </summary>
    public static int LabelForRow(Tensor<float> labels, int row)
    {
        if (labels.Rank != 2 || labels.Shape[0] <= row || labels.Shape[1] == 0) return 0;
        if (labels.Shape[1] == 1) return labels[row, 0] >= 0.5f ? 1 : 0;
        return ArgMaxLabel(labels, row);
    }

    public static int ArgMaxLabel(Tensor<float> labels, int row)
    {
        int best = 0;
        float bestV = labels[row, 0];
        for (int j = 1; j < labels.Shape[1]; j++)
        {
            float v = labels[row, j];
            if (v > bestV) { bestV = v; best = j; }
        }
        return best;
    }
}
