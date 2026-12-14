using HyperAI_WPF.Models;

namespace HyperAI_WPF.Services;

public static class PresetFactory
{
    public const string RecommendedPreset = "Recommended (Auto)";
    public const string Conv2DImagePreset = "Conv2D (image)";

    public static string GetPresetHint(string? preset) => preset switch
    {
        RecommendedPreset => "Uses the recommended network and training defaults for the selected dataset.",
        "MLP Small (fast)" => "Small 2-layer MLP. Fast, good for quick experiments.",
        "MLP Medium" => "Balanced 3-layer MLP for most 2D datasets.",
        "MLP Deep" => "Deeper MLP for harder boundaries (spiral/pinwheel/checkerboard).",
        "MLP Wide" => "Wider MLP (more neurons) with fewer layers.",
        "Tanh Deep" => "Tanh-based MLP, often good for XOR/noisy XOR and smooth boundaries.",
        "BatchNorm + MLP" => "MLP with BatchNorm for more stable/deeper training.",
        Conv2DImagePreset => "Conv2D + Flatten + Dense for image datasets (Tiny Stripes/Squares).",
        _ => "Preset auto-adjusts to dataset input/output/classes."
    };

    public static bool IsImageDataset(string dataset)
        => dataset.Contains("8x8", StringComparison.OrdinalIgnoreCase)
            && dataset.Contains("Conv2D", StringComparison.OrdinalIgnoreCase);

    public static string? GetNamedPresetBlockingMessage(string dataset, string preset)
    {
        bool isImage = IsImageDataset(dataset);

        if (preset == Conv2DImagePreset)
        {
            return isImage
                ? null
                : "Conv2D (image) preset is for image datasets (Tiny Stripes / Tiny Squares). Select an image dataset first.";
        }

        return isImage
            ? "This is an image dataset. Use the 'Conv2D (image)' or 'Recommended (Auto)' preset."
            : null;
    }

    public static DatasetPreset CreateDatasetPreset(string dataset, int spiralClasses)
    {
        return dataset switch
        {
            "XOR" => new DatasetPreset
            {
                DatasetSelection = "XOR",
                Layers =
                [
                    new LayerRow("Dense", 2, 8, "Tanh", "Xavier"),
                    new LayerRow("Dense", 8, 1, "Sigmoid", "Xavier")
                ],
                BatchSize = 4,
                Epochs = 300,
                LearningRate = 0.05f,
                Loss = "BinaryCrossEntropy",
                Optimizer = "Adam",
                EarlyStop = false
            },
            "Custom (Drawn)" => CreateDrawnPreset(spiralClasses),
            "Spiral" => new DatasetPreset
            {
                DatasetSelection = "Spiral",
                Layers =
                [
                    new LayerRow("Dense", 2, 64, "Relu", "He"),
                    new LayerRow("Dense", 64, 64, "Relu", "He"),
                    new LayerRow("Dense", 64, 64, "Relu", "He"),
                    new LayerRow("Dense", 64, Math.Max(2, spiralClasses), "Identity", "He")
                ],
                BatchSize = 256,
                Epochs = 300,
                LearningRate = 0.01f,
                Loss = "CategoricalCrossEntropy",
                Optimizer = "Adam",
                EarlyStop = true,
                EarlyStopPatience = 20,
                EarlyStopMinDelta = 0.0001f
            },
            "Circles" => CreateSimpleCirclePreset("Circles"),
            "Moons" => CreateSimpleCirclePreset("Moons"),
            "Gaussian Blobs" => new DatasetPreset
            {
                DatasetSelection = "Gaussian Blobs",
                Layers =
                [
                    new LayerRow("Dense", 2, 16, "Relu", "He"),
                    new LayerRow("Dense", 16, 16, "Relu", "He"),
                    new LayerRow("Dense", 16, Math.Max(2, spiralClasses), "Identity", "He")
                ],
                BatchSize = 64,
                Epochs = 200,
                LearningRate = 0.01f,
                Loss = "CategoricalCrossEntropy",
                Optimizer = "Adam",
                EarlyStop = true,
                EarlyStopPatience = 15,
                EarlyStopMinDelta = 0.0001f
            },
            "Noisy XOR" => new DatasetPreset
            {
                DatasetSelection = "Noisy XOR",
                Layers =
                [
                    new LayerRow("Dense", 2, 16, "Tanh", "Xavier"),
                    new LayerRow("Dense", 16, 16, "Tanh", "Xavier"),
                    new LayerRow("Dense", 16, 1, "Sigmoid", "Xavier")
                ],
                BatchSize = 32,
                Epochs = 400,
                LearningRate = 0.01f,
                Loss = "BinaryCrossEntropy",
                Optimizer = "Adam",
                EarlyStop = true,
                EarlyStopPatience = 30,
                EarlyStopMinDelta = 0.0001f
            },
            "Concentric Rings" => new DatasetPreset
            {
                DatasetSelection = "Concentric Rings",
                Layers =
                [
                    new LayerRow("Dense", 2, 32, "Relu", "He"),
                    new LayerRow("Dense", 32, 32, "Relu", "He"),
                    new LayerRow("Dense", 32, Math.Max(2, spiralClasses), "Identity", "He")
                ],
                BatchSize = 128,
                Epochs = 300,
                LearningRate = 0.01f,
                Loss = "CategoricalCrossEntropy",
                Optimizer = "Adam",
                EarlyStop = true,
                EarlyStopPatience = 20,
                EarlyStopMinDelta = 0.0001f
            },
            "Checkerboard" => new DatasetPreset
            {
                DatasetSelection = "Checkerboard",
                Layers =
                [
                    new LayerRow("Dense", 2, 64, "Tanh", "Xavier"),
                    new LayerRow("Dense", 64, 64, "Tanh", "Xavier"),
                    new LayerRow("Dense", 64, 32, "Relu", "He"),
                    new LayerRow("Dense", 32, 2, "Identity", "He")
                ],
                BatchSize = 128,
                Epochs = 400,
                LearningRate = 0.005f,
                Loss = "CategoricalCrossEntropy",
                Optimizer = "Adam",
                EarlyStop = true,
                EarlyStopPatience = 30,
                EarlyStopMinDelta = 0.0001f
            },
            "Pinwheel" => new DatasetPreset
            {
                DatasetSelection = "Pinwheel",
                Layers =
                [
                    new LayerRow("Dense", 2, 64, "Relu", "He"),
                    new LayerRow("Dense", 64, 64, "Relu", "He"),
                    new LayerRow("Dense", 64, 64, "Relu", "He"),
                    new LayerRow("Dense", 64, Math.Max(3, spiralClasses), "Identity", "He")
                ],
                BatchSize = 128,
                Epochs = 400,
                LearningRate = 0.01f,
                Loss = "CategoricalCrossEntropy",
                Optimizer = "Adam",
                EarlyStop = true,
                EarlyStopPatience = 25,
                EarlyStopMinDelta = 0.0001f
            },
            "Tiny Stripes (8x8, Conv2D)" or "Tiny Squares (8x8, Conv2D)" => new DatasetPreset
            {
                // Dataset selection is handled by the caller.
                Layers = CreateConv2DImageLayers(),
                BatchSize = 32,
                Epochs = 25,
                LearningRate = 0.01f,
                Loss = "CategoricalCrossEntropy",
                Optimizer = "Adam",
                EarlyStop = true,
                EarlyStopPatience = 5,
                EarlyStopMinDelta = 0.001f
            },
            _ => new DatasetPreset
            {
                DatasetSelection = "Custom (CSV)",
                Layers =
                [
                    new LayerRow("Dense", 2, 32, "Relu", "He"),
                    new LayerRow("Dense", 32, 16, "Relu", "He"),
                    new LayerRow("Dense", 16, 2, "Identity", "He")
                ],
                BatchSize = 64,
                Epochs = 200,
                LearningRate = 0.01f,
                Loss = "CategoricalCrossEntropy",
                Optimizer = "Adam",
                EarlyStop = true,
                EarlyStopPatience = 15,
                EarlyStopMinDelta = 0.0001f
            }
        };
    }

    public static NamedNetworkPreset CreateNamedNetworkPreset(string dataset, string preset, int classCount)
    {
        int input = 2;
        int classes = Math.Max(2, classCount);
        bool binary = dataset is "XOR" or "Noisy XOR" || (dataset == DrawnDatasetStore.DatasetName && classes == 2);
        int output = dataset switch
        {
            "XOR" or "Noisy XOR" => 1,
            DrawnDatasetStore.DatasetName => binary ? 1 : classes,
            "Spiral" => classes,
            "Circles" or "Moons" or "Checkerboard" => 2,
            "Gaussian Blobs" or "Concentric Rings" or "Pinwheel" => classes,
            _ => classes
        };
        string outAct = binary ? "Sigmoid" : "Identity";
        string hidden = preset == "Tanh Deep" ? "Tanh" : (dataset is "Checkerboard" or "Custom (Drawn)" ? "Tanh" : "Relu");
        string init = hidden == "Tanh" ? "Xavier" : "He";

        List<LayerRow> layers;
        int epochs;
        int batchSize;
        float learningRate;

        switch (preset)
        {
            case "MLP Small (fast)":
                layers =
                [
                    new LayerRow("Dense", input, 16, hidden, init),
                    new LayerRow("Dense", 16, output, outAct, init)
                ];
                epochs = 120; batchSize = 64; learningRate = 0.01f;
                break;
            case "MLP Deep":
                layers =
                [
                    new LayerRow("Dense", input, 64, hidden, init),
                    new LayerRow("Dense", 64, 64, hidden, init),
                    new LayerRow("Dense", 64, 64, hidden, init),
                    new LayerRow("Dense", 64, output, outAct, init)
                ];
                epochs = 350; batchSize = 128; learningRate = 0.01f;
                break;
            case "MLP Wide":
                layers =
                [
                    new LayerRow("Dense", input, 128, hidden, init),
                    new LayerRow("Dense", 128, 64, hidden, init),
                    new LayerRow("Dense", 64, output, outAct, init)
                ];
                epochs = 250; batchSize = 128; learningRate = 0.005f;
                break;
            case "Tanh Deep":
                layers =
                [
                    new LayerRow("Dense", input, 32, "Tanh", "Xavier"),
                    new LayerRow("Dense", 32, 32, "Tanh", "Xavier"),
                    new LayerRow("Dense", 32, 16, "Tanh", "Xavier"),
                    new LayerRow("Dense", 16, output, outAct, "Xavier")
                ];
                epochs = 400; batchSize = binary ? 16 : 64; learningRate = 0.01f;
                break;
            case "BatchNorm + MLP":
                layers =
                [
                    new LayerRow("Dense", input, 64, "Relu", "He"),
                    new LayerRow("BatchNorm", 64, 64, "None", "He", 0.2f, 0.9f, 0.00001f),
                    new LayerRow("Dense", 64, 64, "Relu", "He"),
                    new LayerRow("BatchNorm", 64, 64, "None", "He", 0.2f, 0.9f, 0.00001f),
                    new LayerRow("Dense", 64, output, outAct, "He")
                ];
                epochs = 300; batchSize = 128; learningRate = 0.01f;
                break;
            default: // MLP Medium
                layers =
                [
                    new LayerRow("Dense", input, 64, hidden, init),
                    new LayerRow("Dense", 64, 64, hidden, init),
                    new LayerRow("Dense", 64, output, outAct, init)
                ];
                epochs = 250; batchSize = 128; learningRate = 0.01f;
                break;
        }

        return new NamedNetworkPreset
        {
            Layers = layers,
            Epochs = epochs,
            BatchSize = batchSize,
            LearningRate = learningRate,
            Loss = binary ? "BinaryCrossEntropy" : "CategoricalCrossEntropy",
            Optimizer = "Adam",
            EarlyStop = true,
            EarlyStopPatience = 20,
            EarlyStopMinDelta = 0.0001f
        };
    }

    public static DatasetDefaults CreateDatasetDefaults(string dataset, int currentClasses, int currentSamples)
    {
        var defaults = new DatasetDefaults
        {
            DifficultyEnabled = dataset is not "XOR" and not "Custom (CSV)",
            SeedEnabled = dataset is "Spiral" or "Circles" or "Moons" or "Gaussian Blobs" or "Noisy XOR" or "Concentric Rings" or "Checkerboard" or "Pinwheel",
            ValidationSplitEnabled = dataset == "Custom (CSV)",
            SamplesEnabled = dataset != "XOR" && dataset != "Custom (CSV)",
            ClassesEnabled = dataset is "Spiral" or "Gaussian Blobs" or "Concentric Rings" or "Pinwheel",
            Loss = "CategoricalCrossEntropy",
            BatchSize = 64,
            Epochs = 100,
            LearningRate = 0.01f
        };

        switch (dataset)
        {
            case "XOR":
                return defaults with { Loss = "BinaryCrossEntropy", BatchSize = 4, Epochs = 150, SpiralClasses = 2, ClassesEnabled = false };
            case "Noisy XOR":
                return defaults with
                {
                    Loss = "BinaryCrossEntropy",
                    BatchSize = 32,
                    Epochs = 300,
                    SpiralClasses = 2,
                    ClassesEnabled = false,
                    SpiralSamples = currentSamples <= 0 ? 200 : null
                };
            case "Spiral":
                return defaults with
                {
                    BatchSize = 3000,
                    Epochs = 200,
                    SpiralClasses = currentClasses == 2 ? 3 : null,
                    ClassesEnabled = true
                };
            case "Circles":
            case "Moons":
                return defaults with { BatchSize = 128, Epochs = 200, SpiralClasses = 2, ClassesEnabled = false };
            case "Gaussian Blobs":
                return defaults with
                {
                    BatchSize = 128,
                    Epochs = 150,
                    SpiralClasses = currentClasses == 2 ? 3 : null,
                    ClassesEnabled = true
                };
            case "Concentric Rings":
                return defaults with
                {
                    BatchSize = 128,
                    Epochs = 250,
                    SpiralClasses = currentClasses == 2 ? 3 : null,
                    ClassesEnabled = true
                };
            case "Checkerboard":
                return defaults with { BatchSize = 128, Epochs = 300, SpiralClasses = 2, ClassesEnabled = false };
            case "Pinwheel":
                return defaults with
                {
                    BatchSize = 128,
                    Epochs = 300,
                    SpiralClasses = currentClasses < 3 ? 5 : null,
                    ClassesEnabled = true
                };
            case "Tiny Stripes (8x8, Conv2D)":
            case "Tiny Squares (8x8, Conv2D)":
                return defaults with { BatchSize = 32, Epochs = 30, SpiralSamples = 200, SpiralClasses = 2, ClassesEnabled = false };
            case "Custom (Drawn)":
            {
                int classes = Math.Max(2, currentClasses);
                return defaults with
                {
                    Loss = classes == 2 ? "BinaryCrossEntropy" : "CategoricalCrossEntropy",
                    BatchSize = 32,
                    Epochs = 300,
                    SpiralClasses = classes,
                    DifficultyEnabled = false,
                    SeedEnabled = true,
                    ValidationSplitEnabled = true,
                    SamplesEnabled = false,
                    ClassesEnabled = false
                };
            }
            default:
                return defaults with { ClassesEnabled = true };
        }
    }

    private static DatasetPreset CreateDrawnPreset(int spiralClasses)
    {
        int classes = Math.Max(2, spiralClasses);
        bool binary = classes == 2;
        return new DatasetPreset
        {
            DatasetSelection = DrawnDatasetStore.DatasetName,
            Layers =
            [
                new LayerRow("Dense", 2, 32, "Tanh", "Xavier"),
                new LayerRow("Dense", 32, 32, "Tanh", "Xavier"),
                new LayerRow("Dense", 32, binary ? 1 : classes, binary ? "Sigmoid" : "Identity", "Xavier")
            ],
            BatchSize = 32,
            Epochs = 300,
            LearningRate = 0.01f,
            Loss = binary ? "BinaryCrossEntropy" : "CategoricalCrossEntropy",
            Optimizer = "Adam",
            EarlyStop = true,
            EarlyStopPatience = 20,
            EarlyStopMinDelta = 0.0001f
        };
    }

    private static DatasetPreset CreateSimpleCirclePreset(string datasetName)
    {
        return new DatasetPreset
        {
            DatasetSelection = datasetName,
            Layers =
            [
                new LayerRow("Dense", 2, 32, "Relu", "He"),
                new LayerRow("Dense", 32, 32, "Relu", "He"),
                new LayerRow("Dense", 32, 16, "Relu", "He"),
                new LayerRow("Dense", 16, 2, "Identity", "He")
            ],
            BatchSize = 64,
            Epochs = 300,
            LearningRate = 0.01f,
            Loss = "CategoricalCrossEntropy",
            Optimizer = "Adam",
            EarlyStop = true,
            EarlyStopPatience = 20,
            EarlyStopMinDelta = 0.0001f
        };
    }

    private static List<LayerRow> CreateConv2DImageLayers()
    {
        var conv1 = new LayerRow("Conv2D", 1, 8, "Relu", "He") { KernelSize = 3, Stride = 1, Padding = 1 };
        var conv2 = new LayerRow("Conv2D", 8, 16, "Relu", "He") { KernelSize = 3, Stride = 1, Padding = 1 };
        return
        [
            conv1,
            conv2,
            new LayerRow("Flatten", 0, 0, "None", "He"),
            new LayerRow("Dense", 16 * 8 * 8, 32, "Relu", "He"),
            new LayerRow("Dense", 32, 2, "Identity", "He")
        ];
    }
}

public sealed record DatasetPreset
{
    public string? DatasetSelection { get; init; }
    public List<LayerRow> Layers { get; init; } = [];
    public int BatchSize { get; init; }
    public int Epochs { get; init; }
    public float LearningRate { get; init; }
    public string Loss { get; init; } = "CategoricalCrossEntropy";
    public string Optimizer { get; init; } = "Adam";
    public bool EarlyStop { get; init; }
    public int? EarlyStopPatience { get; init; }
    public float? EarlyStopMinDelta { get; init; }
}

public sealed record NamedNetworkPreset
{
    public List<LayerRow> Layers { get; init; } = [];
    public int Epochs { get; init; }
    public int BatchSize { get; init; }
    public float LearningRate { get; init; }
    public string Loss { get; init; } = "CategoricalCrossEntropy";
    public string Optimizer { get; init; } = "Adam";
    public bool EarlyStop { get; init; }
    public int EarlyStopPatience { get; init; }
    public float EarlyStopMinDelta { get; init; }
}

public sealed record DatasetDefaults
{
    public bool DifficultyEnabled { get; init; }
    public bool SeedEnabled { get; init; }
    public bool ValidationSplitEnabled { get; init; }
    public bool SamplesEnabled { get; init; }
    public bool ClassesEnabled { get; init; }
    public string Loss { get; init; } = "CategoricalCrossEntropy";
    public int BatchSize { get; init; }
    public int Epochs { get; init; }
    public float LearningRate { get; init; }
    public int? SpiralClasses { get; init; }
    public int? SpiralSamples { get; init; }
}
