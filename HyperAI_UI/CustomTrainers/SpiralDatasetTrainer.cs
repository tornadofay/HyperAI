using HyperAI.Core.Data.Datasets;
using HyperAI.Core.NeuralNetworks;
using HyperAI.Core.NeuralNetworks.Factory;
using HyperAI.Core.Trainings.Evaluators;
using HyperAI.Core.Trainings.Trainers;
using HyperAI.Visualizations;
using HyperMath.src.Core.ActivationFunctions;
using HyperMath.src.Core.Initializers;
using HyperMath.src.Core.LossFunctions;
using HyperMath.src.Core.LossFunctions.Factory;
using HyperMath.src.Core.Optimizers;
using HyperMath.src.Core.Optimizers.Factory;
using HyperMath.src.Core.Tensor;
using Microsoft.Extensions.Logging;

namespace HyperAI_UI.CustomTrainers
{
    public class SpiralDatasetTrainer
    {
        private readonly ILogger _logger;
        private readonly ILoggerFactory _loggerFactory;
        private readonly IProgress<TrainingProgress>? _progressReporter;

        public class TrainingConfig
        {
            public int DataSetSize { get; set; } = 100;
            public int FeatureAxis { get; set; } = 1;
            public float LearningRate { get; set; } = 0.01f;
            public int BatchSize { get; set; } = 300;
            public int Epochs { get; set; } = 200;
            public bool EarlyStopping { get; set; } = false;
            public int EarlyStoppingPatience { get; set; } = 10;
            public string CheckpointDirectory { get; set; } = "checkpoints";
            public int CheckpointInterval { get; set; } = 1;
        }

        public record TrainingProgress(int CurrentEpoch, int TotalEpochs, int CurrentBatch, int TotalBatches, float ValidationLoss, float? ValidationAccuracy = null);

        public SpiralDatasetTrainer(ILoggerFactory loggerFactory, IProgress<TrainingProgress>? progressReporter = null)
        {
            _loggerFactory = loggerFactory ?? throw new ArgumentNullException(nameof(loggerFactory));
            _logger = loggerFactory.CreateLogger<SpiralDatasetTrainer>();
            _progressReporter = progressReporter;
        }

        public async Task<(float ValidationLoss, float Accuracy)> TrainAsync(TrainingConfig config, CancellationToken cancellationToken = default)
        {
            try
            {
                // Generate dataset
                var (trainingData, trainingLabels, validationData, validationLabels) = await GenerateDatasetAsync(config, cancellationToken);

                // Validate data
                await ValidateDataAsync(trainingData, trainingLabels, validationData, validationLabels);

                // Create and configure neural network
                var neuralNetwork = CreateNeuralNetwork(config);

                // Configure training components
                var (trainer, lossFunction) = ConfigureTrainer(config, neuralNetwork);

                // Train the model
                await TrainModelAsync(
                    trainer,
                    trainingData,
                    trainingLabels,
                    validationData,
                    validationLabels,
                    config,
                    cancellationToken);

                // Evaluate final results
                return await EvaluateModelAsync(
                    neuralNetwork,
                    validationData,
                    validationLabels,
                    lossFunction,
                    config.BatchSize);
            }
            catch (Exception ex)
            {
                _logger.LogError(ex, "Error during training process");
                throw;
            }
        }

        private NeuralNetwork<float> CreateNeuralNetwork(TrainingConfig config)
        {
            var factory = new NeuralNetworkFactory<float>(
                new SimpleVisualizer<float>(),
                _loggerFactory);

            return factory.AddDenseLayer(
                    inputSize: 2,
                    outputSize: 64,
                    activationFunction: ActivationFunctionType.Relu,
                    weightInitializer: InitializerType.He,
                    biasInitializer: InitializerType.Zero,
                    name: "HiddenLayer1"
                )
                .AddDenseLayer(
                    inputSize: 64,
                    outputSize: 64,
                    activationFunction: ActivationFunctionType.Relu,
                    weightInitializer: InitializerType.He,
                    biasInitializer: InitializerType.Zero,
                    name: "HiddenLayer2"
                )
                .AddDenseLayer(
                    inputSize: 64,
                    outputSize: 3, // 3 classes in the spiral dataset
                    activationFunction: ActivationFunctionType.Identity,
                    weightInitializer: InitializerType.He,
                    biasInitializer: InitializerType.Zero,
                    name: "OutputLayer"
                ).Build();
        }

        private (Trainer<float> Trainer, ILossFunction<float> LossFunction) ConfigureTrainer(TrainingConfig config, NeuralNetwork<float> neuralNetwork)
        {
            var lossFunction = LossFunctionFactory<float>.CreateLossFunction(
                LossFunctionType.CategoricalCrossEntropyLoss,
                _loggerFactory,
                config.FeatureAxis,
                posClassWeight: 1,
                negClassWeight: 1,
                labelSmoothing: 0);

            var optimizer = OptimizerFactory<float>.CreateOptimizer(
                OptimizerType.Adam,
                config.LearningRate,
                beta1: 0.9f,
                beta2: 0.999f,
                _loggerFactory);

            var trainer = new Trainer<float>(
                neuralNetwork,
                lossFunction,
                optimizer,
                _loggerFactory.CreateLogger<Trainer<float>>(),
                config.Epochs,
                config.BatchSize,
                null,
                null,
                _loggerFactory.CreateLogger<Evaluator<float>>());

            ConfigureTrainerSettings(trainer, config);

            return (trainer, lossFunction);
        }

        private static void ConfigureTrainerSettings(Trainer<float> trainer, TrainingConfig config)
        {
            trainer.UseEarlyStopping = config.EarlyStopping;
            trainer.EarlyStoppingPatience = config.EarlyStoppingPatience;
            trainer.EnableCheckpointing = true;
            trainer.CheckpointDirectory = config.CheckpointDirectory;
            trainer.CheckpointInterval = config.CheckpointInterval;
        }

        private async Task ValidateDataAsync(params Tensor<float>[] tensors)
        {
            await Task.Run(() =>
            {
                foreach (var tensor in tensors)
                {
                    // Add detailed logging for debugging
                    for (int i = 0; i < tensor.Data.Length; i++)
                    {
                        if (float.IsNaN(tensor.Data[i]))
                        {
                            _logger.LogError($"NaN value found at index {i}");
                            //tensor.Data[i] = Tensor<float>.MinValue;
                            //throw new InvalidOperationException(
                            //    $"Dataset contains NaN value at index {i}");
                        }
                        if (float.IsInfinity(tensor.Data[i]))
                        {
                            _logger.LogError($"Infinity value found at index {i}");
                            throw new InvalidOperationException(
                                $"Dataset contains Infinity value at index {i}");
                        }
                    }
                }
            });
        }

        private async Task TrainModelAsync(Trainer<float> trainer, Tensor<float> trainingData, Tensor<float> trainingLabels, Tensor<float> validationData, Tensor<float> validationLabels, TrainingConfig config, CancellationToken cancellationToken)
        {
            // Calculate total batches for progress reporting
            int totalBatches = (trainingData.Shape[0] + config.BatchSize - 1) / config.BatchSize;

            // Subscribe to training events
            float previousValidationLoss = float.MaxValue;

            trainer.BatchCompleted += (epoch, batch, loss) =>
            {
                _progressReporter?.Report(new TrainingProgress(
                    CurrentEpoch: epoch,
                    TotalEpochs: config.Epochs,
                    CurrentBatch: batch,
                    TotalBatches: totalBatches,
                    ValidationLoss: loss));
            };

            trainer.EpochCompleted += (epoch, totalEpochs, validationLoss) =>
            {
                float lossDiff = validationLoss - previousValidationLoss;
                _logger.LogInformation(
                    "Epoch {Epoch}/{TotalEpochs}: Validation Loss = {ValidationLoss} ({Direction}{Difference})",
                    epoch,
                    totalEpochs,
                    validationLoss,
                    lossDiff > 0 ? "+" : lossDiff < 0 ? "-" : "0",
                    Math.Abs(lossDiff));

                _progressReporter?.Report(new TrainingProgress(
                    CurrentEpoch: epoch,
                    TotalEpochs: totalEpochs,
                    CurrentBatch: 0, // Reset batch progress
                    TotalBatches: totalBatches,
                    ValidationLoss: validationLoss));

                previousValidationLoss = validationLoss;
            };

            // await trainer.InitializeAsync();

            // Start training
            await trainer.TrainAsync(
                trainingData: trainingData,
                trainingLabels: trainingLabels,
                validationData: validationData,
                validationLabels: validationLabels,
                cancellationToken: cancellationToken);
        }

        private async Task<(float ValidationLoss, float Accuracy)> EvaluateModelAsync(NeuralNetwork<float> network, Tensor<float> validationData, Tensor<float> validationLabels, ILossFunction<float> lossFunction, int batchSize)
        {
            var evaluator = new Evaluator<float>(
                network,
                batchSize,
                _loggerFactory.CreateLogger<Evaluator<float>>());

            var validationLoss = await evaluator.EvaluateAsync(
                validationData,
                validationLabels,
                lossFunction);

            var accuracy = await CalculateAccuracyAsync(
                network,
                validationData,
                validationLabels);

            return (validationLoss, accuracy);
        }

        private async Task<(Tensor<float> TrainingData, Tensor<float> TrainingLabels, Tensor<float> ValidationData, Tensor<float> ValidationLabels)> GenerateDatasetAsync(TrainingConfig config, CancellationToken cancellationToken)
        {
            try
            {
                var spiralConfig = new SpiralDataset.SpiralConfig(
                    samplesPerClass: config.DataSetSize,
                    numClasses: 3,
                    noiseLevel: 0.05f,  // Reduced noise
                    turnsMultiplier: 2.0f,  // Reduced multiplier
                    randomSeed: 42);

                _logger.LogInformation("Generating training data...");
                var (trainingData, trainingLabels) = await Task.Run(() => SpiralDataset.Generate(spiralConfig), cancellationToken);

                // Validate and clean training data
                trainingData = await CleanDataAsync(trainingData, "training");

                _logger.LogInformation("Generating validation data...");
                var (validationData, validationLabels) =
                    await Task.Run(() => SpiralDataset.GenerateTestSet(spiralConfig), cancellationToken);

                // Validate and clean validation data
                validationData = await CleanDataAsync(validationData, "validation");

                

               // _logger.LogInformation("Starting data normalization...");
                return (trainingData, trainingLabels,
                    validationData, validationLabels);
            }
            catch (Exception ex)
            {
                _logger.LogError(ex, "Error during dataset generation and preparation");
                throw;
            }
        }

        private async Task<Tensor<float>> CleanDataAsync(Tensor<float> data, string datasetName)
        {
            return await Task.Run(() =>
            {
                var cleanData = new Tensor<float>(data.Shape);
                int nanCount = 0;
                int infCount = 0;
                int extremeCount = 0;

                // Define reasonable bounds for your data
                float minAllowed = Tensor<float>.MinValue;
                float maxAllowed = Tensor<float>.MaxValue;

                for (int i = 0; i < data.Shape[0]; i++)
                {
                    for (int j = 0; j < data.Shape[1]; j++)
                    {
                        float value = data[i, j];

                        if (float.IsNaN(value))
                        {
                            nanCount++;
                            // Replace NaN with 0
                            value = 0.0f;
                        }
                        else if (float.IsInfinity(value))
                        {
                            infCount++;
                            // Replace Infinity with the closest allowed value
                            value = float.IsPositiveInfinity(value) ? maxAllowed : minAllowed;
                        }
                        else if (value < minAllowed || value > maxAllowed)
                        {
                            extremeCount++;
                            // Clamp extreme values
                            value = Math.Clamp(value, minAllowed, maxAllowed);
                        }

                        cleanData[i, j] = value;
                    }
                }

                // Log statistics
                if (nanCount > 0 || infCount > 0 || extremeCount > 0)
                {
                    _logger.LogWarning(
                        "{DatasetName} data cleaning stats - NaN: {NanCount}, " +
                        "Infinity: {InfCount}, Extreme Values: {ExtremeCount}",
                        datasetName, nanCount, infCount, extremeCount);
                }

                return cleanData;
            });
        }

        //private async Task<(Tensor<float> NormTrainingData, Tensor<float> TrainingLabels, Tensor<float> NormValidationData, Tensor<float> ValidationLabels)> NormalizeDatasetAsync(Tensor<float> trainingData, Tensor<float> trainingLabels, Tensor<float> validationData, Tensor<float> validationLabels)
        //{
        //    return await Task.Run(async () =>
        //    {
        //        try
        //        {
        //            _logger.LogInformation("Starting robust normalization...");

        //            // Use simpler min-max normalization instead of IQR for more stability
        //            var (normalizedTrainingData, minVals, ranges) = MinMaxNormalization(trainingData);

                   

        //            // Apply same normalization to validation data
        //            var normalizedValidationData = new Tensor<float>(validationData.Shape);
        //            for (int i = 0; i < validationData.Shape[0]; i++)
        //            {
        //                for (int j = 0; j < validationData.Shape[1]; j++)
        //                {
        //                    float value = validationData[i, j];
        //                    // Clamp and normalize
        //                    value = Math.Clamp(value, minVals[j], minVals[j] + ranges[j]);
        //                    normalizedValidationData[i, j] = ranges[j] > Tensor<float>.Epsilon
        //                        ? (value - minVals[j]) / ranges[j]
        //                        : 0.0f;
        //                }
        //            }

        //            _logger.LogInformation("Normalization completed successfully");
        //            return (normalizedTrainingData, trainingLabels,
        //                normalizedValidationData, validationLabels);
        //        }
        //        catch (Exception ex)
        //        {
        //            _logger.LogError(ex, "Error during dataset normalization");
        //            throw;
        //        }
        //    });
        //}

        //private (Tensor<float>, float[], float[]) MinMaxNormalization(Tensor<float> data)
        //{
        //    int features = data.Shape[1];
        //    float[] minVals = new float[features];
        //    float[] ranges = new float[features];
        //    var normalizedData = new Tensor<float>(data.Shape);
        //    const float epsilon = 1e-7f; // Offset for tiny ranges

        //    for (int j = 0; j < features; j++)
        //    {
        //        minVals[j] = float.MaxValue;
        //        float maxVal = float.MinValue;

        //        // Find min and max with validity check
        //        for (int i = 0; i < data.Shape[0]; i++)
        //        {
        //            float value = data[i, j];
        //            if (float.IsNaN(value) || float.IsInfinity(value))
        //            {
        //                _logger.LogWarning($"Data contains NaN/Infinity in feature {j}, row {i}. Replacing with 0.");
        //                value = 0.0f; // Replace with 0 or another default
        //            }

        //            minVals[j] = Math.Min(minVals[j], value);
        //            maxVal = Math.Max(maxVal, value);
        //        }

        //        // Calculate range and ensure it’s above epsilon
        //        ranges[j] = maxVal - minVals[j];
        //        if (ranges[j] < epsilon)
        //        {
        //            ranges[j] = epsilon;  // Set to epsilon to prevent zero or near-zero range
        //            _logger.LogWarning($"Feature {j} has near-zero range. Adjusting to epsilon to avoid NaNs.");
        //        }

        //        // Log min, max, and range for debugging
        //        _logger.LogDebug($"Feature {j}: min={minVals[j]}, max={maxVal}, range={ranges[j]}");

        //        // Normalize feature, with final NaN replacement
        //        for (int i = 0; i < data.Shape[0]; i++)
        //        {
        //            normalizedData[i, j] = (data[i, j] - minVals[j]) / ranges[j];

        //            // Final NaN check, set to zero if encountered
        //            if (float.IsNaN(normalizedData[i, j]) || float.IsInfinity(normalizedData[i, j]))
        //            {
        //                normalizedData[i, j] = 0.0f;
        //                _logger.LogWarning($"NaN/Infinity detected during normalization in feature {j}, row {i}. Set to 0.");
        //            }
        //        }
        //    }

        // //   ValidateDataAsync(normalizedData).RunSynchronously();

        //    return (normalizedData, minVals, ranges);
        //}


        private async Task<float> CalculateAccuracyAsync(NeuralNetwork<float> network, Tensor<float> validationData, Tensor<float> validationLabels)
        {
            var predictions = await network.ForwardAsync(validationData);
            int correct = 0;
            int total = validationData.Shape[0];

            for (int i = 0; i < total; i++)
            {
                var predictionSlice = predictions.Slice(i, 1);
                var targetSlice = validationLabels.Slice(i, 1);

                // Use numerically stable softmax for predictions
                var stablePredictions = NumericallyStableSoftmax(predictionSlice);

                int predictedClass = ArgMax(stablePredictions);
                int actualClass = ArgMax(targetSlice);

                if (predictedClass == actualClass)
                {
                    correct++;
                }
            }

            return (float)correct / total;
        }

        private static Tensor<float> NumericallyStableSoftmax(Tensor<float> input)
        {
            var output = new Tensor<float>(input.Shape);

            // Find max for numerical stability
            float max = float.MinValue;
            for (int i = 0; i < input.Shape[^1]; i++)
            {
                max = Math.Max(max, input[0, i]);
            }

            // Compute exp(x - max) and sum
            float sum = 0;
            for (int i = 0; i < input.Shape[^1]; i++)
            {
                float exp = MathF.Exp(input[0, i] - max);
                output[0, i] = exp;
                sum += exp;
            }

            // Normalize
            if (sum > Tensor<float>.Epsilon)
            {
                for (int i = 0; i < input.Shape[^1]; i++)
                {
                    output[0, i] /= sum;
                }
            }
            else
            {
                // If sum is too small, use uniform distribution
                float uniform = 1.0f / input.Shape[^1];
                for (int i = 0; i < input.Shape[^1]; i++)
                {
                    output[0, i] = uniform;
                }
            }

            return output;
        }

        private static int ArgMax(Tensor<float> tensor)
        {
            float maxValue = float.MinValue;
            int maxIndex = 0;

            // Assuming the class probabilities are in the last dimension
            int lastDim = tensor.Shape[^1];

            for (int i = 0; i < lastDim; i++)
            {
                if (tensor[0, i] > maxValue)
                {
                    maxValue = tensor[0, i];
                    maxIndex = i;
                }
            }

            return maxIndex;
        }
    }
}
