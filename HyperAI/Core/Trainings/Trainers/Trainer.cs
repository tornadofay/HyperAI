using HyperAI.Core.Layers;
using HyperAI.Core.NeuralNetworks;
using HyperAI.Core.Trainings.Evaluators;
using HyperAI.Core.Trainings.Metrics;
using HyperAI.LearningRateSchedulers;
using HyperAI.Loggings;
using HyperMath.src.Core.LossFunctions;
using HyperMath.src.Core.Optimizers;
using HyperMath.src.Core.Regularizations;
using HyperMath.src.Core.Tensor;
using Microsoft.Extensions.Logging;
using Microsoft.Extensions.Logging.Abstractions;
using System.Numerics;
using System.Threading.Tasks.Dataflow;

namespace HyperAI.Core.Trainings.Trainers
{
    public sealed record EpochMetrics<T>(
        int Epoch,
        int TotalEpochs,
        T TrainLoss,
        T ValidationLoss,
        T LearningRate,
        double EpochSeconds,
        bool HasValidation,
        double SamplesPerSecond,
        T BestValidationLoss);

    public class Trainer<T>
        where T : unmanaged, INumber<T>, IExponentialFunctions<T>, ITrigonometricFunctions<T>, ILogarithmicFunctions<T>, IFloatingPointIeee754<T>, IRootFunctions<T>, IMinMaxValue<T>
    {
        public Evaluator<T> Evaluator { get; private set; }
        public TrainingMetrics<T> Metrics { get; private set; } = new TrainingMetrics<T>();

        // Add these properties at the beginning of the Trainer<T> class
        public IRegularization<T>? Regularization { get; set; }
        public ILearningRateScheduler<T>? LearningRateScheduler { get; set; }


        // Properties
        public NeuralNetwork<T> Network { get; private set; }
        public ILossFunction<T> LossFunction { get; private set; }
        public IOptimizer<T> Optimizer { get; private set; }
        public ILogger Logger { get; private set; }
        public int Epochs { get; set; }
        public int BatchSize { get; set; }
        public T GradientClippingThreshold { get; set; } = T.CreateChecked(1.0);

        /// <summary>
        /// Maximum number of batches processed concurrently. Kept at 1 because
        /// batches share the network, loss-function caches and optimizer state.
        /// </summary>
        public int MaxBatchParallelism
        {
            get => 1;
            set
            {
                if (value > 1)
                    Logger.LogWarning("MaxBatchParallelism > 1 is not supported (shared network/loss/optimizer state); using 1.");
            }
        }

        private bool _useBatchArena = true;

        /// <summary>
        /// When enabled, serial batch execution uses a short-lived
        /// <see cref="TensorArena{T}"/> for forward, loss and backward
        /// intermediates. Parallel batches fall back to ordinary tensor
        /// ownership because the network and loss function keep shared caches.
        /// </summary>
        public bool UseBatchArena
        {
            get => _useBatchArena;
            set
            {
                _useBatchArena = value;
                if (Evaluator != null)
                {
                    Evaluator.UseBatchArena = value;
                }
            }
        }

        // Early Stopping Properties
        public bool UseEarlyStopping { get; set; } = false;
        public int EarlyStoppingPatience { get; set; } = 5;
        public T EarlyStoppingMinDelta { get; set; } = T.Zero;
        public T BestValidationLoss { get; private set; }
        public int NoImprovementEpochs { get; private set; }
        private bool _earlyStopTriggered;
        public bool EarlyStopTriggered => _earlyStopTriggered;
        private int[]? _shuffleIndices;

        // Checkpointing Properties
        public bool EnableCheckpointing { get; set; } = false;
        public string CheckpointDirectory { get; set; } = "checkpoints";
        public int CheckpointInterval { get; set; } = 1; // Save every n epochs

        /// <summary>
        /// Keeps the weights already present in the network instead of re-initializing
        /// them at the start of training. Used when continuing a saved network.
        /// </summary>
        public bool SkipWeightInitialization { get; set; } = false;

        // Events
        public event Action<int, int, T>? EpochCompleted;
        public event Action<int, int, T>? BatchCompleted;
        public event Action<EpochMetrics<T>>? EpochMetricsAvailable;



        // Constructor
        public Trainer(
            NeuralNetwork<T> network,
            ILossFunction<T> lossFunction,
            IOptimizer<T> optimizer,
            ILogger<Trainer<T>>? logger = null,
            int epochs = 100,
            int batchSize = 32,
            IRegularization<T>? regularization = null,
            ILearningRateScheduler<T>? learningRateScheduler = null,
            ILogger<Evaluator<T>>? evalLogger = null)
        {
            Network = network;
            LossFunction = lossFunction;
            Optimizer = optimizer;
            Logger = logger ?? NullLogger<Trainer<T>>.Instance;
            Epochs = epochs;
            BatchSize = batchSize;
            BestValidationLoss = T.MaxValue;
            Regularization = regularization;
            LearningRateScheduler = learningRateScheduler;

            //var evalLogger = logger.CreateLogger<Evaluator<float>>();
            // Initialize Evaluator with the same network, logger, and batch size
            Evaluator = new Evaluator<T>(Network, BatchSize, evalLogger)
            {
                UseBatchArena = _useBatchArena
            };
        }

        public async ValueTask TrainAsync(Tensor<T> trainingData, Tensor<T> trainingLabels, Tensor<T>? validationData = null, Tensor<T>? validationLabels = null, CancellationToken cancellationToken = default)
        {
            try
            {
                using (Logger.BeginScope("Trainer"))
                {
                    int numSamples = trainingData.Shape[0];
                    int totalBatches = (numSamples + BatchSize - 1) / BatchSize;
                    var trainData = trainingData;
                    var trainLabels = trainingLabels;
                    NoImprovementEpochs = 0;
                    BestValidationLoss = T.MaxValue;
                    _earlyStopTriggered = false;

                    if (!SkipWeightInitialization)
                        await Network.InitializeWeightsAsync(cancellationToken);
                    for (int epoch = 0; epoch < Epochs; epoch++)
                    {
                        using (Logger.BeginScope("Epoch: {Epoch}", epoch + 1))
                        {
                            Network.SetTraining(true);
                            if (cancellationToken.IsCancellationRequested)
                            {
                                Logger.LogWarning("Training cancelled.");
                                break;
                            }

                            (trainData, trainLabels) = await ProcessEpochAsync(epoch, trainData, trainLabels,
                                validationData, validationLabels, numSamples, totalBatches,
                                cancellationToken);

                            if (_earlyStopTriggered)
                            {
                                Logger.LogWarning("Early stopping: training stopped at epoch {Epoch}/{Epochs} (patience {Patience}, best validation loss {BestLoss}).",
                                    epoch + 1, Epochs, EarlyStoppingPatience, BestValidationLoss);
                                break;
                            }
                        }
                    }
                }
            }
            catch (OperationCanceledException)
            {
                Logger.LogWarning("Training operation was cancelled.");
            }
            catch (Exception ex)
            {
                Logger.LogError($"An exception occurred during training: {ex.Message}");
                throw;
            }
        }

        private async Task<(Tensor<T> trainingData, Tensor<T> trainingLabels)> ProcessEpochAsync(int epoch, Tensor<T> trainingData, Tensor<T> trainingLabels, Tensor<T>? validationData, Tensor<T>? validationLabels, int numSamples, int totalBatches, CancellationToken cancellationToken)
        {
            var epochStartTime = DateTime.UtcNow;

            if (LearningRateScheduler != null)
            {
                using (Logger.BeginScope("Learning Rate Scheduler"))
                {
                    var newLearningRate = LearningRateScheduler.GetLearningRate(epoch);
                    Optimizer.LearningRate = newLearningRate;
                    Logger.LogInformation($"Adjusted learning rate to {newLearningRate} for epoch {epoch + 1}");
                }
            }

            ShuffleData(ref trainingData, ref trainingLabels);

            var batchDurations = new double[totalBatches];
            var batchLosses = new T[totalBatches];

            // Batches are processed sequentially because they share the same
            // network, loss-function cache, and optimizer state.
            bool useBatchArena = UseBatchArena;

            for (int batchIndex = 0; batchIndex < totalBatches; batchIndex++)
            {
                using (Logger.BeginScope("Batch: {Batch}", batchIndex + 1))
                {
                    await ProcessBatchAsync(batchIndex, trainingData, trainingLabels, numSamples, totalBatches, batchLosses, batchDurations, epoch, useBatchArena, cancellationToken);
                }
            }

            await ProcessEpochCompletionAsync(epoch, batchLosses, totalBatches, numSamples, validationData, validationLabels, epochStartTime, cancellationToken);
            return (trainingData, trainingLabels);
        }

        private async Task ProcessBatchAsync(int batchIndex, Tensor<T> trainingData, Tensor<T> trainingLabels, int numSamples, int totalBatches, T[] batchLosses, double[] batchDurations, int epoch, bool useBatchArena, CancellationToken cancellationToken)
        {
            using TensorArena<T>? batchArena = useBatchArena ? new TensorArena<T>() : null;
            using IDisposable? arenaScope = batchArena?.BeginScope();

            var batchStartTime = DateTime.UtcNow;

            cancellationToken.ThrowIfCancellationRequested();

            int batchStart = batchIndex * BatchSize;
            int currentBatchSize = Math.Min(BatchSize, numSamples - batchStart);

            var batchData = trainingData.Slice(batchStart, currentBatchSize);
            var batchLabels = trainingLabels.Slice(batchStart, currentBatchSize);

            var predictions = await Network.ForwardAsync(batchData, cancellationToken);
            try
            {
                T loss = LossFunction.ComputeLoss(predictions, batchLabels);

                if (Regularization != null)
                {
                    loss = await ApplyRegularizationAsync(loss);
                }

                var gradients = LossFunction.ComputeGradient(predictions, batchLabels);
                await BackwardAsync(gradients);

                if (Regularization != null)
                {
                    await ApplyRegularizationGradientsAsync();
                }

                ClipGradients();
                UpdateWeights();
                ClearGradients();

                lock (batchLosses)
                {
                    batchLosses[batchIndex] = loss;
                }

                Metrics.AddBatchError(loss);

                var batchEndTime = DateTime.UtcNow;
                batchDurations[batchIndex] = (batchEndTime - batchStartTime).TotalSeconds;

                if (Logger.IsEnabled(LogLevel.Debug))
                {
                    Logger.LogDebug($"Epoch {epoch + 1}, Batch {batchIndex + 1}/{totalBatches} " +
                        $"completed in {batchDurations[batchIndex]:F2}s. Loss: {loss}");
                }

                BatchCompleted?.Invoke(epoch + 1, batchIndex + 1, loss);
            }
            finally
            {
                // Batch tensors are arena-backed when UseBatchArena is enabled.
                // Otherwise they are ordinary handles; storage is reclaimed by GC.
            }
        }

        private async Task ProcessEpochCompletionAsync(int epoch, T[] batchLosses, int totalBatches, int numSamples, Tensor<T>? validationData, Tensor<T>? validationLabels, DateTime epochStartTime, CancellationToken cancellationToken)
        {
            T epochLossSum = T.Zero;
            for (int i = 0; i < totalBatches; i++) epochLossSum += batchLosses[i];
            T epochLoss = epochLossSum / T.CreateChecked(totalBatches);

            T validationLoss = T.Zero;
            bool hasValidation = validationData != null && validationLabels != null;

            if (hasValidation)
            {
                validationLoss = await EvaluateAsync(validationData!, validationLabels!,
                    cancellationToken);

                Logger.LogInformation($"Epoch {epoch + 1}/{Epochs}, Training Loss: {epochLoss}, " +
                    $"Validation Loss: {validationLoss}");

                if (UseEarlyStopping)
                {
                    await HandleEarlyStoppingAsync(epoch, validationLoss);
                }
            }
            else
            {
                Logger.LogInformation($"Epoch {epoch + 1}/{Epochs}, Training Loss: {epochLoss}");
            }

            if (EnableCheckpointing && (epoch + 1) % CheckpointInterval == 0)
            {
                await SaveCheckpointAsync(epoch + 1, validationLoss);
            }

            EpochCompleted?.Invoke(epoch + 1, Epochs, validationLoss);

            double epochSeconds = (DateTime.UtcNow - epochStartTime).TotalSeconds;
            double samplesPerSecond = epochSeconds > 0 ? numSamples / epochSeconds : 0;
            EpochMetricsAvailable?.Invoke(new EpochMetrics<T>(
                Epoch: epoch + 1,
                TotalEpochs: Epochs,
                TrainLoss: epochLoss,
                ValidationLoss: validationLoss,
                LearningRate: Optimizer.LearningRate,
                EpochSeconds: epochSeconds,
                HasValidation: hasValidation,
                SamplesPerSecond: samplesPerSecond,
                BestValidationLoss: BestValidationLoss));

            await LogEpochMetricsAsync(epoch, epochStartTime);
        }

        private async Task<T> ApplyRegularizationAsync(T loss)
        {
            using (Logger.BeginScope("Regularization"))
            {
                foreach (var layer in Network.Layers)
                {
                    foreach (var param in layer.GetParameters())
                    {
                        loss = loss + Regularization!.ComputePenalty(param);
                    }
                }
            }
            return loss;
        }

        private async Task ApplyRegularizationGradientsAsync()
        {
            using (Logger.BeginScope("Regularization"))
            {
                foreach (var layer in Network.Layers)
                {
                    var parameters = layer.GetParameters().ToList();
                    var gradientsList = layer.GetGradients().ToList();
                    for (int i = 0; i < parameters.Count; i++)
                    {
                        var regGradient = Regularization!.ComputeGradient(parameters[i]);
                        gradientsList[i].AddInPlace(regGradient);
                    }
                }
            }
        }

        private Task BackwardAsync(Tensor<T> gradients)
        {
            var grad = gradients;

            foreach (var layer in Network.Layers.Reverse()) //for (int i = Network.Layers.Count - 1; i >= 0; i--)
            {
                grad = layer.Backward(grad);
            }

            return Task.CompletedTask;
        }

        private async Task<T> EvaluateAsync(Tensor<T> data, Tensor<T> labels, CancellationToken cancellationToken)
        {
            // return await Task.Run(() => Evaluate(data, labels), cancellationToken);
            
            return await Evaluator.EvaluateAsync(data, labels, LossFunction, cancellationToken);
        }

        private async Task HandleEarlyStoppingAsync(int epoch, T validationLoss)
        {
            using (Logger.BeginScope("Use Early Stopping"))
            {
                // Improvement if loss decreased by more than MinDelta.
                if (validationLoss.CompareTo(BestValidationLoss - EarlyStoppingMinDelta) < 0)
                {
                    BestValidationLoss = validationLoss;
                    NoImprovementEpochs = 0;
                    if (EnableCheckpointing)
                    {
                        await SaveCheckpointAsync(epoch + 1, validationLoss);
                    }
                }
                else
                {
                    NoImprovementEpochs++;
                    if (NoImprovementEpochs >= EarlyStoppingPatience)
                    {
                        _earlyStopTriggered = true;
                        Logger.LogWarning("Early stopping triggered (no validation improvement for {Patience} epochs, minDelta={MinDelta}). Best validation loss: {BestLoss}.", EarlyStoppingPatience, EarlyStoppingMinDelta, BestValidationLoss);
                    }
                }
            }
        }

        private async Task LogEpochMetricsAsync(int epoch, DateTime epochStartTime)
        {
            using (Logger.BeginScope("Metrics"))
            {
                var epochEndTime = DateTime.UtcNow;
                var epochDuration = (epochEndTime - epochStartTime);

                Metrics.Epoch = epoch + 1;
                Metrics.EpochDuration = epochDuration;

                Metrics.CalculateFinalMetrics();
                string finalSummary = Metrics.GetFinalSummary();
                Logger.LogDebug(finalSummary);

                Metrics.Clear();
            }
        }

        private async Task SaveCheckpointAsync(int epoch, T validationLoss)
        {
            if (!Directory.Exists(CheckpointDirectory))
            {
                Directory.CreateDirectory(CheckpointDirectory);
            }

            string checkpointPath = Path.Combine(CheckpointDirectory, $"model_epoch_{epoch}.ckpt");
            await Network.SaveAsync(checkpointPath);
            Logger.LogInformation($"Checkpoint saved at '{checkpointPath}' with Validation Loss: {validationLoss}");
        }

    

        // Helper Methods
        //private void Backward(Tensor<T> gradients)
        //{
        //    var grad = gradients;
        //    for (int i = Network.Layers.Count - 1; i >= 0; i--)
        //    {
        //        grad = Network.Layers[i].Backward(grad);
        //    }
        //    grad.Dispose();
        //}

        private void UpdateWeights()
        {
            foreach (var layer in Network.Layers)
            {
                layer.UpdateWeights(Optimizer);
            }
        }

        private void ClearGradients()
        {
            foreach (var layer in Network.Layers)
            {
                layer.ClearGradients();
            }
        }

        private void ClipGradients()
        {
            foreach (var layer in Network.Layers)
            {
                foreach (var gradient in layer.GetGradients())
                {
                    gradient.ClipInPlace(-GradientClippingThreshold, GradientClippingThreshold);
                }
            }
        }

        public void ShuffleData(ref Tensor<T> data, ref Tensor<T> labels)
        {
            int numSamples = data.Shape[0];
            if (_shuffleIndices == null || _shuffleIndices.Length != numSamples)
            {
                _shuffleIndices = new int[numSamples];
                for (int i = 0; i < numSamples; i++) _shuffleIndices[i] = i;
            }
            var indices = _shuffleIndices;

            // Fisher-Yates shuffle
            for (int i = numSamples - 1; i > 0; i--)
            {
                int j = Random.Shared.Next(i + 1);
                (indices[i], indices[j]) = (indices[j], indices[i]);
            }

            data = data.Gather(indices);
            labels = labels.Gather(indices);
        }

        public async Task LoadCheckpointAsync(string checkpointPath, CancellationToken cancellationToken = default)
        {
            await Network.LoadAsync(checkpointPath, cancellationToken);
            Logger.LogInformation("Checkpoint loaded from '{CheckpointPath}'", checkpointPath);
        }

        //private void SaveCheckpoint(int epoch, T validationLoss)
        //{
        //    if (!Directory.Exists(CheckpointDirectory))
        //    {
        //        Directory.CreateDirectory(CheckpointDirectory);
        //    }
        //    string checkpointPath = Path.Combine(CheckpointDirectory, $"model_epoch_{epoch}.ckpt");
        //    Network.Save(checkpointPath);
        //    Logger.Log($"Checkpoint saved at '{checkpointPath}' with Validation Loss: {validationLoss}");
        //}

        //private void SaveCheckpoint(NeuralNetwork<T> network, int epoch, T validationLoss)
        //{
        //    if (!Directory.Exists(CheckpointDirectory))
        //    {
        //        Directory.CreateDirectory(CheckpointDirectory);
        //    }

        //    string checkpointPath = Path.Combine(CheckpointDirectory, $"model_epoch_{epoch}.ckpt");
        //    network.Save(checkpointPath);
        //    Logger.Log($"Checkpoint saved at '{checkpointPath}' with Validation Loss: {validationLoss}");
        //}

    }
}
