using System;
using System.Collections.Generic;
using System.Linq;
using System.Text;
using System.Threading.Tasks;

namespace HyperAI.Core.NeuralNetworks
{
    //public class NeuralNetwork<T> : IDisposable
    //    where T : unmanaged, INumber<T>, IExponentialFunctions<T>, ITrigonometricFunctions<T>, ILogarithmicFunctions<T>, IFloatingPointIeee754<T>, IRootFunctions<T>
    //{
    //    // Properties
    //    public List<ILayer<T>> Layers { get; private set; }
    //    public Tensor<T>? Input { get; private set; }
    //    public Tensor<T>? Output { get; private set; }
    //    public int InputSize { get; private set; }
    //    public int OutputSize { get; private set; }
    //    public int TotalParameters { get; private set; }
    //    public ILogger Logger { get; private set; }
    //    public IVisualizer<T> Visualizer { get; private set; }

    //    // Constructor
    //    public NeuralNetwork(IVisualizer<T> visualizer, ILogger<NeuralNetwork<T>>? logger = null)
    //    {
    //        Layers = new List<ILayer<T>>();
    //        Logger = logger ?? NullLogger<NeuralNetwork<T>>.Instance;
    //        Visualizer = visualizer;
    //        InputSize = 0;
    //        OutputSize = 0;
    //        TotalParameters = 0;
    //    }

    //    public void Dispose()
    //    {
    //        foreach (var layer in Layers)
    //        {
    //            if (layer is IDisposable disposableLayer)
    //            {
    //                disposableLayer.Dispose();
    //            }
    //        }
    //        Layers.Clear();
    //        Input?.Dispose();
    //        Input = null;
    //        Output?.Dispose();
    //        Output = null;
    //        Logger.LogInformation("Disposed resources for NeuralNetwork.");
    //    }

    //    // Methods

    //    /// <summary>
    //    /// Adds a new layer to the neural network.
    //    /// </summary>
    //    public NeuralNetwork<T> AddLayer(ILayer<T> layer)
    //    {
    //        Layers.Add(layer);
    //        TotalParameters += layer.TotalParameters;

    //        // Update InputSize and OutputSize
    //        if (Layers.Count == 1)
    //        {
    //            InputSize = layer.NumInputs;
    //        }
    //        OutputSize = layer.NumOutputs;
    //      //  Logger.LogInformation($"Added layer: {layer.Name}. Total parameters: {TotalParameters}");

    //        return this;
    //    }

    //    /// <summary>
    //    /// Removes a layer at the specified index.
    //    /// </summary>
    //    public void RemoveLayer(int index)
    //    {
    //        if (index < 0 || index >= Layers.Count)
    //        {
    //            throw new ArgumentOutOfRangeException(nameof(index), "Layer index is out of range.");
    //        }
    //        var removedLayer = Layers[index];
    //        TotalParameters -= removedLayer.TotalParameters;
    //        Layers.RemoveAt(index);

    //        // Update InputSize and OutputSize
    //        if (Layers.Count == 0)
    //        {
    //            InputSize = 0;
    //            OutputSize = 0;
    //        }
    //        else if (index == 0)
    //        {
    //            InputSize = Layers[0].NumInputs;
    //        }
    //        if (index == Layers.Count)
    //        {
    //            OutputSize = Layers[Layers.Count - 1].NumOutputs;
    //        }

    //     //   Logger.LogInformation($"Removed layer: {removedLayer.Name}. Total parameters: {TotalParameters}");
    //    }

    //    /// <summary>
    //    /// Initializes weights of all layers using the provided random generator.
    //    /// </summary>
    //    public void InitializeWeights()
    //    {
    //        var networkTotalParamaters = 0;
    //        foreach (var layer in Layers)
    //        {
    //            layer.Initialize();
    //            networkTotalParamaters += layer.TotalParameters;
    //            //  
    //        }
    //        Logger.LogInformation($"Network Initialized With Total Parameters: {networkTotalParamaters}");
    //    }



    //    /// <summary>
    //    /// Performs a forward pass through the network.
    //    /// </summary>
    //    public Tensor<T> Forward(Tensor<T> input)
    //    {
    //        Input = input;
    //        var output = input;
    //        foreach (var layer in Layers)
    //        {
    //            output = layer.Forward(output);
    //        }
    //        Output = output;
    //       // Logger.LogInformation("Forward pass completed.");
    //        return output;
    //    }

    //    //public async Task TrainAsync(Tensor<T> input, Tensor<T> target, int epochs, int batchSize, CancellationToken cancellationToken)
    //    //{
    //    //    int numSamples = input.Shape[0];
    //    //    InitializeWeights();

    //    //    Logger.Log(GetNetworkSummary(), LogLevel.Info); // Log the model summary at the start

    //    //    for (int epoch = 0; epoch < epochs; epoch++)
    //    //    {
    //    //        if (cancellationToken.IsCancellationRequested)
    //    //        {
    //    //            Logger.Log("Training cancelled.", LogLevel.Warning);
    //    //            break;
    //    //        }

    //    //        // Adjust learning rate
    //    //        if (LearningRateScheduler != null)
    //    //        {
    //    //            var newLearningRate = LearningRateScheduler.GetLearningRate(epoch);
    //    //            Optimizer.LearningRate = newLearningRate;
    //    //            Logger.Log($"Adjusted learning rate to {newLearningRate} for epoch {epoch + 1}", LogLevel.Info);
    //    //        }

    //    //        var epochStart = DateTime.UtcNow;
    //    //        Metrics.Epoch = epoch + 1;
    //    //        Metrics.ClearBatchErrors();

    //    //        //for (int batchStart = 0; batchStart < numSamples; batchStart += batchSize)
    //    //        for (int batchIndex = 0, batchStart = 0; batchStart < numSamples; batchIndex++, batchStart += batchSize)
    //    //        {
    //    //            int currentBatchSize = Math.Min(batchSize, numSamples - batchStart);

    //    //            // Adjusted slicing to match Tensor<T>
    //    //            var batchInput = input.Slice(batchStart, currentBatchSize);
    //    //            var batchTarget = target.Slice(batchStart, currentBatchSize);

    //    //            var batchStartTime = DateTime.UtcNow;

    //    //            // Forward pass
    //    //            var output = Forward(batchInput);

    //    //            // Compute loss
    //    //            T loss = LossFunction.ComputeLoss(output, batchTarget);

    //    //            if (Regularization != null)
    //    //            {
    //    //                foreach (var layer in Layers)
    //    //                {
    //    //                    foreach (var param in layer.GetParameters())
    //    //                    {
    //    //                        loss += Regularization.ComputePenalty(param);
    //    //                    }
    //    //                }
    //    //            }

    //    //            CurrentEpoch = epoch + 1;
    //    //            CurrentBatch = batchIndex + 1;
    //    //            CurrentLoss = loss;

    //    //            // Backward pass
    //    //            var gradOutput = LossFunction.ComputeGradient(output, batchTarget);
    //    //            Backward(gradOutput);

    //    //            // Gradient clipping
    //    //            ClipGradients();

    //    //            // Update weights
    //    //            UpdateWeights();

    //    //            // Clear gradients
    //    //            ClearGradients();

    //    //            // Record metrics
    //    //            Metrics.AddBatchError(loss);

    //    //            var batchDuration = DateTime.UtcNow - batchStartTime;
    //    //            Logger.Log($"Epoch {epoch + 1}, Batch {(batchStart / batchSize) + 1}/{(numSamples + batchSize - 1) / batchSize}: Loss = {loss}, Time = {batchDuration.TotalSeconds:F2}s", LogLevel.Info);

    //    //            // Raise batch completed event
    //    //            BatchCompleted?.Invoke(epoch + 1, batchIndex + 1, loss);
    //    //        }

    //    //        var epochDuration = DateTime.UtcNow - epochStart;
    //    //        Metrics.EpochDuration = epochDuration;


    //    //        Metrics.CalculateStatistics();

    //    //        // Raise epoch completed event
    //    //        EpochCompleted?.Invoke(epoch + 1, epochs, Metrics.AverageError);

    //    //        LogMetrics();
    //    //        //  Visualize();

    //    //        Logger.Log($"Epoch {epoch + 1} completed in {epochDuration.TotalSeconds:F2}s. Average Loss: {Metrics.AverageError}", LogLevel.Info);
    //    //    }

    //    //    await Task.CompletedTask;
    //    //}

    //    /// <summary>
    //    /// Saves the neural network to the specified file path.
    //    /// </summary>
    //    public void Save(string filePath)
    //    {
    //        var modelData = new NeuralNetworkData<T>
    //        {
    //            LayersData = Layers.Select(layer => layer.GetLayerData()).ToList(),
    //            //   LossFunctionType = LossFunction.GetType().AssemblyQualifiedName,
    //            //  OptimizerType = Optimizer.GetType().AssemblyQualifiedName,
    //            // Include any other necessary data
    //        };

    //        var options = new JsonSerializerOptions
    //        {
    //            WriteIndented = true
    //        };

    //        var json = JsonSerializer.Serialize(modelData, options);
    //        File.WriteAllText(filePath, json);
    //        Logger.LogInformation($"Neural network saved to {filePath}");
    //    }

    //    /// <summary>
    //    /// Loads the neural network state from the specified file path.
    //    /// </summary>
    //    public void Load(string filePath)
    //    {
    //        var json = File.ReadAllText(filePath);
    //        var options = new JsonSerializerOptions();
    //        var modelData = JsonSerializer.Deserialize<NeuralNetworkData<T>>(json, options);
    //        if (modelData == null)
    //            throw new InvalidOperationException("Failed to deserialize the neural network data.");

    //        // Dispose existing layers
    //        foreach (var layer in Layers)
    //        {
    //            if (layer is IDisposable disposableLayer)
    //            {
    //                disposableLayer.Dispose();
    //            }
    //        }
    //        Layers.Clear();
    //        foreach (var layerData in modelData.LayersData)
    //        {
    //            var layer = LayerFactory<T>.CreateLayerFromData(layerData);
    //            AddLayer(layer);
    //        }
    //        Logger.LogInformation($"Neural network loaded from {filePath}");
    //    }

    //    /// <summary>
    //    /// Visualizes the neural network.
    //    /// </summary>
    //    public void Visualize()
    //    {
    //        Visualizer.GetNetworkVisualization(this);
    //    }

    //    public void SetLogger(ILogger<T> logger)
    //    {
    //        Logger = logger ?? throw new ArgumentNullException(nameof(logger));
    //    }

    //    public void SetVisualizer(IVisualizer<T> visualizer)
    //    {
    //        Visualizer = visualizer ?? throw new ArgumentNullException(nameof(visualizer));
    //    }

    //    public string GetNetworkSummary()
    //    {
    //        StringBuilder sb = new StringBuilder();
    //        sb.AppendLine("Neural Network Structure:");
    //        sb.AppendLine(new string('=', 30));

    //        int layerIndex = 1;
    //        foreach (var layer in Layers)
    //        {
    //            sb.AppendLine($"Layer {layerIndex}:");
    //            sb.AppendLine(layer.GetSummary());
    //            sb.AppendLine(new string('-', 30));
    //            layerIndex++;
    //        }

    //        sb.AppendLine($"Total Parameters: {TotalParameters}");
    //        return sb.ToString();
    //    }

    //    public class LayerInfo
    //    {
    //        public string LayerName { get; set; }
    //        public string LayerType { get; set; }
    //        public int NumInputs { get; set; }
    //        public int NumOutputs { get; set; }
    //        public string ActivationFunction { get; set; }
    //    }

    //    public List<LayerInfo> GetLayerInfo()
    //    {
    //        var layerInfoList = new List<LayerInfo>();
    //        foreach (var layer in Layers)
    //        {
    //            layerInfoList.Add(new LayerInfo
    //            {
    //                LayerName = layer.Name,
    //                LayerType = layer.GetType().Name,
    //                NumInputs = layer.NumInputs,
    //                NumOutputs = layer.NumOutputs,
    //                ActivationFunction = layer.ActivationFunctionName
    //            });
    //        }
    //        return layerInfoList;
    //    }

    //}


}
