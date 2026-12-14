using HyperAI.Core.Data.Datasets;
using HyperAI_WPF.Models;
using HyperMath.src.Core.Tensor;
using System.Globalization;
using System.IO;

namespace HyperAI_WPF.Services;

public sealed record DatasetBundle(
    string Name,
    string Details,
    Tensor<float> TrainData,
    Tensor<float> TrainLabels,
    Tensor<float> ValData,
    Tensor<float> ValLabels,
    bool IsBinaryXor = false);

public static class DatasetFactory
{
    public static DatasetBundle Build(UiRunConfig ui)
    {
        return ui.Dataset switch
        {
            "XOR" => BuildXor(),
            "Noisy XOR" => BuildNoisyXor(ui),
            "Spiral" => BuildSpiral(ui),
            "Circles" or "Moons" or "Gaussian Blobs" or "Concentric Rings" or "Checkerboard" or "Pinwheel" => BuildSynthetic(ui),
            "Tiny Stripes (8x8, Conv2D)" => BuildTinyStripes(ui),
            "Tiny Squares (8x8, Conv2D)" => BuildTinySquares(ui),
            "Custom (CSV)" => BuildCustom(ui),
            "Custom (Drawn)" => BuildDrawn(ui),
            _ => BuildSpiral(ui)
        };
    }

    private static DatasetBundle BuildXor()
    {
        float[,] inputsArray = { { 0, 0 }, { 0, 1 }, { 1, 0 }, { 1, 1 } };
        float[,] targetsArray = { { 0 }, { 1 }, { 1 }, { 0 } };
        var input = TensorFromArray(inputsArray);
        var target = TensorFromArray(targetsArray);
        return new DatasetBundle("XOR", "4 samples, 2 features, 1 output", input, target, input, target, IsBinaryXor: true);
    }

    private static DatasetBundle BuildDrawn(UiRunConfig ui)
    {
        var points = DrawnDatasetStore.Load();
        if (points.Count < 2)
            throw new InvalidOperationException("The drawn dataset is empty. Draw points of both classes, then save.");

        int classCount = DrawnDatasetStore.GetClassCount(points);
        if (classCount < 2)
            throw new InvalidOperationException("The drawn dataset needs points from at least two classes. Draw and save again.");

        bool binary = classCount == 2;
        int labelWidth = binary ? 1 : classCount;
        int n = points.Count;
        float split = ui.ValidationSplit <= 0f || ui.ValidationSplit >= 0.9f ? 0.2f : ui.ValidationSplit;
        int validationCount = Math.Clamp((int)Math.Round(n * split), 1, n - 1);
        int trainCount = n - validationCount;

        var order = new int[n];
        for (int i = 0; i < n; i++) order[i] = i;
        var random = new Random(ui.SpiralSeed);
        for (int i = n - 1; i > 0; i--)
        {
            int j = random.Next(i + 1);
            (order[i], order[j]) = (order[j], order[i]);
        }

        var trainData = new float[trainCount, 2];
        var trainLabels = new float[trainCount, labelWidth];
        var validationData = new float[validationCount, 2];
        var validationLabels = new float[validationCount, labelWidth];

        for (int k = 0; k < n; k++)
        {
            var point = points[order[k]];
            bool isTraining = k < trainCount;
            int row = isTraining ? k : k - trainCount;
            if (isTraining)
            {
                trainData[row, 0] = (float)point.X;
                trainData[row, 1] = (float)point.Y;
                SetLabel(trainLabels, row, point.Label, binary);
            }
            else
            {
                validationData[row, 0] = (float)point.X;
                validationData[row, 1] = (float)point.Y;
                SetLabel(validationLabels, row, point.Label, binary);
            }
        }

        return new DatasetBundle(
            DrawnDatasetStore.DatasetName,
            $"drawn points={n}, classes={classCount}, validation split={split:0.##}, seed={ui.SpiralSeed}",
            TensorFromArray(trainData),
            TensorFromArray(trainLabels),
            TensorFromArray(validationData),
            TensorFromArray(validationLabels),
            IsBinaryXor: binary);
    }

    private static void SetLabel(float[,] labels, int row, int label, bool binary)
    {
        if (binary)
        {
            labels[row, 0] = label;
            return;
        }

        if (label >= 0 && label < labels.GetLength(1))
            labels[row, label] = 1f;
    }

    private static DatasetBundle BuildSpiral(UiRunConfig ui)
    {
        float noise = ui.Difficulty switch { "Easy" => 0.02f, "Hard" => 0.12f, _ => 0.06f };
        var config = new SpiralDataset.SpiralConfig(samplesPerClass: ui.SpiralSamples, numClasses: ui.SpiralClasses, noiseLevel: noise, turnsMultiplier: 2.0f, randomSeed: ui.SpiralSeed);
        var (trainData, trainLabels) = SpiralDataset.Generate(config);
        var (valData, valLabels) = SpiralDataset.GenerateTestSet(config);
        return new DatasetBundle("Spiral", $"classes={ui.SpiralClasses}, samples/class={ui.SpiralSamples}, seed={ui.SpiralSeed}, difficulty={ui.Difficulty}", trainData, trainLabels, valData, valLabels);
    }

    private static DatasetBundle BuildNoisyXor(UiRunConfig ui)
    {
        float noise = ui.Difficulty switch { "Easy" => 0.08f, "Hard" => 0.28f, _ => 0.18f };
        var (trainData, trainLabels) = SyntheticDatasets.MakeNoisyXor(samplesPerClass: Math.Max(50, ui.SpiralSamples / 2), noise: noise, seed: ui.SpiralSeed);
        var (valData, valLabels) = SyntheticDatasets.MakeNoisyXor(samplesPerClass: Math.Max(25, ui.SpiralSamples / 8), noise: noise, seed: ui.SpiralSeed + 1);
        return new DatasetBundle("Noisy XOR", $"samples/class={Math.Max(50, ui.SpiralSamples / 2)}, noise={noise:0.##}, seed={ui.SpiralSeed}, difficulty={ui.Difficulty}", trainData, trainLabels, valData, valLabels, IsBinaryXor: true);
    }

    private static DatasetBundle BuildSynthetic(UiRunConfig ui)
    {
        var (noiseCircles, factorCircles, noiseMoons, spreadBlobs) = DifficultyParams(ui.Difficulty);
        float ringNoise = ui.Difficulty switch { "Easy" => 0.04f, "Hard" => 0.12f, _ => 0.08f };
        float checkerNoise = ui.Difficulty switch { "Easy" => 0.03f, "Hard" => 0.12f, _ => 0.08f };
        float pinwheelNoise = ui.Difficulty switch { "Easy" => 0.10f, "Hard" => 0.35f, _ => 0.20f };

        (Tensor<float> trainData, Tensor<float> trainLabels) = ui.Dataset switch
        {
            "Circles" => SyntheticDatasets.MakeCircles(samplesPerClass: ui.SpiralSamples, noise: noiseCircles, factor: factorCircles, seed: ui.SpiralSeed),
            "Moons" => SyntheticDatasets.MakeMoons(samplesPerClass: ui.SpiralSamples, noise: noiseMoons, seed: ui.SpiralSeed),
            "Gaussian Blobs" => SyntheticDatasets.MakeBlobs(samplesPerClass: ui.SpiralSamples, classes: ui.SpiralClasses, spread: spreadBlobs, seed: ui.SpiralSeed),
            "Concentric Rings" => SyntheticDatasets.MakeRings(samplesPerClass: ui.SpiralSamples, classes: Math.Max(2, ui.SpiralClasses), noise: ringNoise, seed: ui.SpiralSeed),
            "Checkerboard" => SyntheticDatasets.MakeCheckerboard(samplesPerClass: ui.SpiralSamples, noise: checkerNoise, seed: ui.SpiralSeed),
            "Pinwheel" => SyntheticDatasets.MakePinwheel(samplesPerClass: Math.Max(50, ui.SpiralSamples / 2), classes: Math.Max(3, ui.SpiralClasses), noise: pinwheelNoise, seed: ui.SpiralSeed),
            _ => SyntheticDatasets.MakeCircles(samplesPerClass: ui.SpiralSamples, noise: noiseCircles, factor: factorCircles, seed: ui.SpiralSeed)
        };
        (Tensor<float> valData, Tensor<float> valLabels) = ui.Dataset switch
        {
            "Circles" => SyntheticDatasets.MakeCircles(samplesPerClass: Math.Max(50, ui.SpiralSamples / 4), noise: Math.Max(0.02f, noiseCircles - 0.02f), factor: factorCircles, seed: ui.SpiralSeed + 1),
            "Moons" => SyntheticDatasets.MakeMoons(samplesPerClass: Math.Max(50, ui.SpiralSamples / 4), noise: Math.Max(0.02f, noiseMoons - 0.02f), seed: ui.SpiralSeed + 1),
            "Gaussian Blobs" => SyntheticDatasets.MakeBlobs(samplesPerClass: Math.Max(50, ui.SpiralSamples / 4), classes: ui.SpiralClasses, spread: spreadBlobs, seed: ui.SpiralSeed + 1),
            "Concentric Rings" => SyntheticDatasets.MakeRings(samplesPerClass: Math.Max(50, ui.SpiralSamples / 4), classes: Math.Max(2, ui.SpiralClasses), noise: Math.Max(0.02f, ringNoise - 0.02f), seed: ui.SpiralSeed + 1),
            "Checkerboard" => SyntheticDatasets.MakeCheckerboard(samplesPerClass: Math.Max(50, ui.SpiralSamples / 4), noise: Math.Max(0.02f, checkerNoise - 0.02f), seed: ui.SpiralSeed + 1),
            "Pinwheel" => SyntheticDatasets.MakePinwheel(samplesPerClass: Math.Max(30, ui.SpiralSamples / 8), classes: Math.Max(3, ui.SpiralClasses), noise: Math.Max(0.05f, pinwheelNoise - 0.05f), seed: ui.SpiralSeed + 1),
            _ => SyntheticDatasets.MakeCircles(samplesPerClass: Math.Max(50, ui.SpiralSamples / 4), noise: Math.Max(0.02f, noiseCircles - 0.02f), factor: factorCircles, seed: ui.SpiralSeed + 1)
        };
        string details = ui.Dataset switch
        {
            "Concentric Rings" => $"classes={Math.Max(2, ui.SpiralClasses)}, samples/class={ui.SpiralSamples}, seed={ui.SpiralSeed}, difficulty={ui.Difficulty}",
            "Checkerboard" => $"classes=2, samples/class={ui.SpiralSamples}, seed={ui.SpiralSeed}, difficulty={ui.Difficulty}",
            "Pinwheel" => $"classes={Math.Max(3, ui.SpiralClasses)}, samples/class={Math.Max(50, ui.SpiralSamples / 2)}, seed={ui.SpiralSeed}, difficulty={ui.Difficulty}",
            _ => $"samples/class={ui.SpiralSamples}, seed={ui.SpiralSeed}, difficulty={ui.Difficulty}"
        };
        return new DatasetBundle(ui.Dataset, details, trainData, trainLabels, valData, valLabels);
    }

    private static (float noiseCircles, float factorCircles, float noiseMoons, float spreadBlobs) DifficultyParams(string? difficulty)
        => difficulty switch
        {
            "Easy" => (0.06f, 0.50f, 0.10f, 0.55f),
            "Hard" => (0.18f, 0.75f, 0.28f, 1.15f),
            _ => (0.12f, 0.65f, 0.20f, 0.90f)
        };

    private static DatasetBundle BuildTinyStripes(UiRunConfig ui)
    {
        int perClass = Math.Max(50, ui.SpiralSamples / 4);
        var (trainData, trainLabels) = MakeStripes(perClass, ui.SpiralSeed);
        var (valData, valLabels) = MakeStripes(Math.Max(20, perClass / 4), ui.SpiralSeed + 1);
        return new DatasetBundle("Tiny Stripes (8x8, Conv2D)", $"8x8 grayscale, classes=2 (vertical/horizontal), samples/class={perClass}, seed={ui.SpiralSeed}", trainData, trainLabels, valData, valLabels);
    }

    private static (Tensor<float> data, Tensor<float> labels) MakeStripes(int perClass, int seed)
    {
        var rnd = new Random(seed);
        int n = perClass * 2;
        var x = new Tensor<float>(new[] { n, 1, 8, 8 });
        var y = new Tensor<float>(new[] { n, 2 });
        for (int i = 0; i < n; i++)
        {
            int label = i < perClass ? 0 : 1; // 0=vertical, 1=horizontal
            int stripePos = rnd.Next(0, 8);
            for (int r = 0; r < 8; r++)
                for (int c = 0; c < 8; c++)
                {
                    float baseVal = (float)(rnd.NextDouble() * 0.1);
                    bool on = label == 0 ? (c == stripePos) : (r == stripePos);
                    x[i, 0, r, c] = on ? 1f - (float)(rnd.NextDouble() * 0.1) : baseVal;
                }
            y[i, label] = 1f;
        }
        return Shuffle(x, y, rnd);
    }

    private static DatasetBundle BuildTinySquares(UiRunConfig ui)
    {
        int perClass = Math.Max(50, ui.SpiralSamples / 4);
        var (trainData, trainLabels) = MakeSquares(perClass, ui.SpiralSeed);
        var (valData, valLabels) = MakeSquares(Math.Max(20, perClass / 4), ui.SpiralSeed + 1);
        return new DatasetBundle("Tiny Squares (8x8, Conv2D)", $"8x8 grayscale, classes=2 (top-left/bottom-right square), samples/class={perClass}, seed={ui.SpiralSeed}", trainData, trainLabels, valData, valLabels);
    }

    private static (Tensor<float> data, Tensor<float> labels) MakeSquares(int perClass, int seed)
    {
        var rnd = new Random(seed);
        int n = perClass * 2;
        var x = new Tensor<float>(new[] { n, 1, 8, 8 });
        var y = new Tensor<float>(new[] { n, 2 });
        for (int i = 0; i < n; i++)
        {
            int label = i < perClass ? 0 : 1;
            int r0 = label == 0 ? rnd.Next(0, 3) : rnd.Next(4, 6);
            int c0 = label == 0 ? rnd.Next(0, 3) : rnd.Next(4, 6);
            for (int r = 0; r < 8; r++)
                for (int c = 0; c < 8; c++)
                {
                    float noise = (float)(rnd.NextDouble() * 0.1);
                    bool on = (r >= r0 && r < r0 + 2 && c >= c0 && c < c0 + 2);
                    x[i, 0, r, c] = on ? 1f - noise : noise;
                }
            y[i, label] = 1f;
        }
        return Shuffle(x, y, rnd);
    }

    private static (Tensor<float> data, Tensor<float> labels) Shuffle(Tensor<float> x, Tensor<float> y, Random rnd)
    {
        int n = x.Shape[0];
        var idx = Enumerable.Range(0, n).OrderBy(_ => rnd.Next()).ToArray();
        var xs = new Tensor<float>(x.Shape.ToArray());
        var ys = new Tensor<float>(y.Shape.ToArray());
        bool is4D = x.Rank == 4;
        for (int i = 0; i < n; i++)
        {
            int s = idx[i];
            if (is4D)
            {
                for (int c = 0; c < x.Shape[1]; c++)
                    for (int r = 0; r < x.Shape[2]; r++)
                        for (int kcol = 0; kcol < x.Shape[3]; kcol++)
                            xs[i, c, r, kcol] = x[s, c, r, kcol];
            }
            else
            {
                for (int j = 0; j < x.Shape[1]; j++) xs[i, j] = x[s, j];
            }
            for (int j = 0; j < y.Shape[1]; j++) ys[i, j] = y[s, j];
        }
        return (xs, ys);
    }

    private static DatasetBundle BuildCustom(UiRunConfig ui)
    {
        var path = ui.CustomPath;
        if (string.IsNullOrWhiteSpace(path) || !File.Exists(path))
            throw new FileNotFoundException("Custom CSV file not found.", path);

        var (data, labels, classCount) = LoadCsvClassification(path);
        int n = data.Shape[0];
        float split = ui.ValidationSplit;
        if (split <= 0f || split >= 0.9f) split = 0.2f;
        int trainN = Math.Max(1, (int)(n * (1f - split)));
        int valN = n - trainN;
        if (valN <= 0) { valN = 1; trainN = n - 1; }
        return new DatasetBundle($"Custom CSV ({Path.GetFileName(path)})", $"Samples: {n}, Features: {data.Shape[1]}, Classes: {classCount}, Split: {1f - split:P0}/{split:P0}", SliceRows(data, 0, trainN), SliceRows(labels, 0, trainN), SliceRows(data, trainN, valN), SliceRows(labels, trainN, valN));
    }

    private static (Tensor<float> data, Tensor<float> labels, int classCount) LoadCsvClassification(string path)
    {
        var lines = File.ReadAllLines(path).Where(l => !string.IsNullOrWhiteSpace(l)).ToList();
        if (lines.Count == 0) throw new InvalidOperationException("CSV is empty.");

        int start = 0;
        var firstParts = SplitCsvLine(lines[0]);
        if (firstParts.Length > 0 && !float.TryParse(firstParts[0], NumberStyles.Float, CultureInfo.InvariantCulture, out _))
            start = 1;

        var rows = new List<float[]>();
        for (int i = start; i < lines.Count; i++)
        {
            var parts = SplitCsvLine(lines[i]);
            if (parts.Length < 2) continue;
            rows.Add(parts.Select(p => float.Parse(p, CultureInfo.InvariantCulture)).ToArray());
        }
        if (rows.Count == 0) throw new InvalidOperationException("No data rows found in CSV.");

        int cols = rows[0].Length;
        int featureCount = cols - 1;
        int n = rows.Count;
        var data = new Tensor<float>(new[] { n, featureCount });
        var labelInts = new List<int>(n);
        for (int i = 0; i < n; i++)
        {
            for (int j = 0; j < featureCount; j++) data[i, j] = rows[i][j];
            labelInts.Add((int)Math.Round(rows[i][cols - 1]));
        }
        int classCount = labelInts.Max() + 1;
        var labels = new Tensor<float>(new[] { n, classCount });
        for (int i = 0; i < n; i++)
            labels[i, Math.Clamp(labelInts[i], 0, classCount - 1)] = 1f;
        return (data, labels, classCount);
    }

    private static string[] SplitCsvLine(string line) => line.Split(new[] { ',', ';', '\t' }, StringSplitOptions.RemoveEmptyEntries | StringSplitOptions.TrimEntries);

    private static Tensor<float> SliceRows(Tensor<float> t, int start, int length)
    {
        var result = new Tensor<float>(new[] { length, t.Shape[1] });
        for (int i = 0; i < length; i++)
            for (int j = 0; j < t.Shape[1]; j++)
                result[i, j] = t[start + i, j];
        return result;
    }

    private static Tensor<float> TensorFromArray(float[,] array)
    {
        int dim0 = array.GetLength(0); int dim1 = array.GetLength(1);
        var tensor = new Tensor<float>(dim0, dim1);
        for (int i = 0; i < dim0; i++) for (int j = 0; j < dim1; j++) tensor[i, j] = array[i, j];
        return tensor;
    }
}

