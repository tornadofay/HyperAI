using HyperMath.src.Core.Tensor;

namespace HyperAI.Core.Data.Datasets;

public static class SyntheticDatasets
{
    public static (Tensor<float> Inputs, Tensor<float> Targets) MakeCircles(int samplesPerClass = 500, float noise = 0.12f, float factor = 0.65f, int? seed = 42)
    {
        var random = seed.HasValue ? new Random(seed.Value) : new Random();
        int n = samplesPerClass * 2;
        var x = new Tensor<float>(new[] { n, 2 });
        var y = new Tensor<float>(new[] { n, 2 });
        for (int i = 0; i < samplesPerClass; i++)
        {
            double angle = 2 * Math.PI * random.NextDouble();
            float r1 = 1f + (float)(noise * NextGaussian(random));
            float r2 = factor + (float)(noise * NextGaussian(random));
            x[i, 0] = r1 * (float)Math.Cos(angle);
            x[i, 1] = r1 * (float)Math.Sin(angle);
            y[i, 0] = 1f;
            x[i + samplesPerClass, 0] = r2 * (float)Math.Cos(angle);
            x[i + samplesPerClass, 1] = r2 * (float)Math.Sin(angle);
            y[i + samplesPerClass, 1] = 1f;
        }
        return Shuffle(x, y, random);
    }

    public static (Tensor<float> Inputs, Tensor<float> Targets) MakeMoons(int samplesPerClass = 500, float noise = 0.20f, int? seed = 42)
    {
        var random = seed.HasValue ? new Random(seed.Value) : new Random();
        int n = samplesPerClass * 2;
        var x = new Tensor<float>(new[] { n, 2 });
        var y = new Tensor<float>(new[] { n, 2 });
        for (int i = 0; i < samplesPerClass; i++)
        {
            double angle = Math.PI * random.NextDouble();
            float nx = (float)(noise * NextGaussian(random));
            float ny = (float)(noise * NextGaussian(random));
            x[i, 0] = (float)Math.Cos(angle) + nx;
            x[i, 1] = (float)Math.Sin(angle) + ny;
            y[i, 0] = 1f;

            x[i + samplesPerClass, 0] = 1f - (float)Math.Cos(angle) + nx;
            x[i + samplesPerClass, 1] = 0.5f - (float)Math.Sin(angle) + ny;
            y[i + samplesPerClass, 1] = 1f;
        }
        return Shuffle(x, y, random);
    }

    public static (Tensor<float> Inputs, Tensor<float> Targets) MakeBlobs(int samplesPerClass = 300, int classes = 3, float spread = 0.9f, int? seed = 42)
    {
        if (classes < 2) throw new ArgumentOutOfRangeException(nameof(classes));
        var random = seed.HasValue ? new Random(seed.Value) : new Random();
        int n = samplesPerClass * classes;
        var x = new Tensor<float>(new[] { n, 2 });
        var y = new Tensor<float>(new[] { n, classes });
        float radius = 1.4f;
        for (int c = 0; c < classes; c++)
        {
            double angle = 2 * Math.PI * c / classes;
            float cx = radius * (float)Math.Cos(angle);
            float cy = radius * (float)Math.Sin(angle);
            for (int i = 0; i < samplesPerClass; i++)
            {
                int row = c * samplesPerClass + i;
                x[row, 0] = cx + (float)(spread * NextGaussian(random));
                x[row, 1] = cy + (float)(spread * NextGaussian(random));
                y[row, c] = 1f;
            }
        }
        return Shuffle(x, y, random);
    }

    public static (Tensor<float> Inputs, Tensor<float> Targets) MakeNoisyXor(int samplesPerClass = 200, float noise = 0.18f, int? seed = 42)
    {
        var random = seed.HasValue ? new Random(seed.Value) : new Random();
        int n = samplesPerClass * 4;
        var x = new Tensor<float>(new[] { n, 2 });
        var y = new Tensor<float>(new[] { n, 1 });
        int row = 0;
        var centers = new (float x0, float x1, float label)[] { (0, 0, 0), (0, 1, 1), (1, 0, 1), (1, 1, 0) };
        foreach (var c in centers)
        {
            for (int i = 0; i < samplesPerClass; i++, row++)
            {
                x[row, 0] = c.x0 + (float)(noise * NextGaussian(random));
                x[row, 1] = c.x1 + (float)(noise * NextGaussian(random));
                y[row, 0] = c.label;
            }
        }
        return Shuffle(x, y, random);
    }

    public static (Tensor<float> Inputs, Tensor<float> Targets) MakeRings(int samplesPerClass = 300, int classes = 3, float noise = 0.08f, int? seed = 42)
    {
        if (classes < 2) throw new ArgumentOutOfRangeException(nameof(classes));
        var random = seed.HasValue ? new Random(seed.Value) : new Random();
        int n = samplesPerClass * classes;
        var x = new Tensor<float>(new[] { n, 2 });
        var y = new Tensor<float>(new[] { n, classes });
        for (int c = 0; c < classes; c++)
        {
            float radius = 0.35f + c * (1.2f / classes);
            for (int i = 0; i < samplesPerClass; i++)
            {
                int row = c * samplesPerClass + i;
                double angle = 2 * Math.PI * random.NextDouble();
                float r = radius + (float)(noise * NextGaussian(random));
                x[row, 0] = r * (float)Math.Cos(angle);
                x[row, 1] = r * (float)Math.Sin(angle);
                y[row, c] = 1f;
            }
        }
        return Shuffle(x, y, random);
    }

    public static (Tensor<float> Inputs, Tensor<float> Targets) MakeCheckerboard(int samplesPerClass = 400, float noise = 0.08f, int? seed = 42)
    {
        var random = seed.HasValue ? new Random(seed.Value) : new Random();
        int n = samplesPerClass * 2;
        var x = new Tensor<float>(new[] { n, 2 });
        var y = new Tensor<float>(new[] { n, 2 });
        int a = 0, b = 0;
        for (int i = 0; i < n; i++)
        {
            float x0 = (float)(random.NextDouble() * 2.0 - 1.0);
            float x1 = (float)(random.NextDouble() * 2.0 - 1.0);
            bool isWhite = ((int)Math.Floor((x0 + 1.0f) * 2.0) + (int)Math.Floor((x1 + 1.0f) * 2.0)) % 2 == 0;
            int label = isWhite ? 0 : 1;
            float n0 = (float)(noise * 0.15 * NextGaussian(random));
            float n1 = (float)(noise * 0.15 * NextGaussian(random));
            int row = label == 0 ? a : samplesPerClass + b;
            if (label == 0 && a < samplesPerClass) { a++; }
            else if (label == 1 && b < samplesPerClass) { b++; row = samplesPerClass + (b - 1); }
            else { row = i; } // fallback
            x[row, 0] = Math.Clamp(x0 + n0, -1f, 1f);
            x[row, 1] = Math.Clamp(x1 + n1, -1f, 1f);
            y[row, label] = 1f;
        }
        // fill any missing due to distribution (simple pass)
        for (int i = 0; i < n; i++)
        {
            if (y[i, 0] == 0 && y[i, 1] == 0)
            {
                bool isWhite = ((int)Math.Floor((x[i, 0] + 1.0f) * 2.0) + (int)Math.Floor((x[i, 1] + 1.0f) * 2.0)) % 2 == 0;
                y[i, isWhite ? 0 : 1] = 1f;
            }
        }
        return Shuffle(x, y, random);
    }

    public static (Tensor<float> Inputs, Tensor<float> Targets) MakePinwheel(int samplesPerClass = 200, int classes = 5, float noise = 0.2f, int? seed = 42)
    {
        if (classes < 2) throw new ArgumentOutOfRangeException(nameof(classes));
        var random = seed.HasValue ? new Random(seed.Value) : new Random();
        int n = samplesPerClass * classes;
        var x = new Tensor<float>(new[] { n, 2 });
        var y = new Tensor<float>(new[] { n, classes });
        for (int c = 0; c < classes; c++)
        {
            double baseAngle = 2.0 * Math.PI * c / classes;
            for (int i = 0; i < samplesPerClass; i++)
            {
                int row = c * samplesPerClass + i;
                float r = (float)random.NextDouble();
                double angle = baseAngle + r * 0.8 + noise * NextGaussian(random);
                x[row, 0] = r * (float)Math.Sin(angle);
                x[row, 1] = r * (float)Math.Cos(angle);
                y[row, c] = 1f;
            }
        }
        return Shuffle(x, y, random);
    }

    private static double NextGaussian(Random random)
    {
        double u1 = 1.0 - random.NextDouble();
        double u2 = 1.0 - random.NextDouble();
        return Math.Sqrt(-2.0 * Math.Log(u1)) * Math.Cos(2.0 * Math.PI * u2);
    }

    private static (Tensor<float> Inputs, Tensor<float> Targets) Shuffle(Tensor<float> x, Tensor<float> y, Random random)
    {
        int n = x.Shape[0];
        int inCols = x.Shape[1];
        int outCols = y.Shape[1];
        var xs = new Tensor<float>(new[] { n, inCols });
        var ys = new Tensor<float>(new[] { n, outCols });
        var idx = Enumerable.Range(0, n).ToArray();
        for (int i = n - 1; i > 0; i--)
        {
            int j = random.Next(i + 1);
            (idx[i], idx[j]) = (idx[j], idx[i]);
        }
        for (int i = 0; i < n; i++)
        {
            int s = idx[i];
            for (int c = 0; c < inCols; c++) xs[i, c] = x[s, c];
            for (int c = 0; c < outCols; c++) ys[i, c] = y[s, c];
        }
        return (xs, ys);
    }
}

