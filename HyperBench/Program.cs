using System.Diagnostics;
using HyperAI.Core.NeuralNetworks.Factory;
using HyperAI.Visualizations;
using HyperMath.src.Core.ActivationFunctions;
using HyperMath.src.Core.Initializers;
using HyperMath.src.Core.LossFunctions;
using HyperMath.src.Core.Optimizers;
using HyperMath.src.Core.Tensor;

static class Program
{
    static async Task<int> Main()
    {
        Console.WriteLine("HyperAI benchmark (manual Stopwatch)");
        Console.WriteLine($"Runtime: {System.Runtime.InteropServices.RuntimeInformation.FrameworkDescription}");
        Console.WriteLine();

        await BenchXorAsync();
        BenchTensorOps();
        return 0;
    }

    static async Task BenchXorAsync()
    {
        var visualizer = new SimpleVisualizer<float>();
        using var network = new NeuralNetworkFactory<float>(visualizer)
            .AddDenseLayer(2, 16, ActivationFunctionType.Tanh, weightInitializer: InitializerType.Xavier)
            .AddDenseLayer(16, 1, ActivationFunctionType.Sigmoid, weightInitializer: InitializerType.Xavier)
            .Build();

        var trainer = new HyperAI.Core.Trainings.Trainers.Trainer<float>(
            network,
            new BinaryCrossEntropyLoss<float>(),
            new AdamOptimizer<float>(0.01f, 0.9f, 0.999f),
            epochs: 200,
            batchSize: 4)
        {
            UseBatchArena = true,
            MaxBatchParallelism = 1
        };

        var data = new Tensor<float>(new[] { 0f, 0f, 0f, 1f, 1f, 0f, 1f, 1f }, new[] { 4, 2 });
        var labels = new Tensor<float>(new[] { 0f, 1f, 1f, 0f }, new[] { 4, 1 });

        // Warmup
        await trainer.TrainAsync(data, labels);

        var sw = Stopwatch.StartNew();
        for (int i = 0; i < 5; i++)
        {
            await trainer.TrainAsync(data, labels);
        }
        sw.Stop();

        Console.WriteLine($"XOR training (5x200 epochs, batch arena on): {sw.ElapsedMilliseconds} ms");
    }

    static void BenchTensorOps()
    {
        const int n = 1024;
        var a = new Tensor<float>(new[] { n, n });
        var b = new Tensor<float>(new[] { n, n });
        a.Fill(1.5f);
        b.Fill(2.0f);

        // Warmup
        var warm = a.Add(b);
        var warm2 = warm.MultiplyScalar(0.5f);

        var sw = Stopwatch.StartNew();
        Tensor<float>? result = null;
        for (int i = 0; i < 50; i++)
        {
            result = a.Add(b);
        }
        sw.Stop();
        Console.WriteLine($"Tensor Add {n}x{n} x50: {sw.ElapsedMilliseconds} ms (last[0]={result![0,0]})");

        sw.Restart();
        for (int i = 0; i < 50; i++)
        {
            result = a.MultiplyScalar(0.5f);
        }
        sw.Stop();
        Console.WriteLine($"Tensor MultiplyScalar {n}x{n} x50: {sw.ElapsedMilliseconds} ms (last[0]={result![0,0]})");
    }
}
