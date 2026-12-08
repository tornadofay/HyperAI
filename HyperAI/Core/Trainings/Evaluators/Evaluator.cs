using HyperAI.Core.NeuralNetworks;
using HyperMath.src.Core.LossFunctions;
using HyperMath.src.Core.Tensor;
using Microsoft.Extensions.Logging;
using Microsoft.Extensions.Logging.Abstractions;
using System.Numerics;
using System.Threading.Tasks.Dataflow;

namespace HyperAI.Core.Trainings.Evaluators
{
    public class Evaluator<T> 
        where T : unmanaged, INumber<T>, IExponentialFunctions<T>, ITrigonometricFunctions<T>, ILogarithmicFunctions<T>, IFloatingPointIeee754<T>, IRootFunctions<T>
    {
        public NeuralNetwork<T> Network { get; private set; }
        public ILogger Logger { get; private set; }
        public int BatchSize { get; set; }

        /// <summary>
        /// Maximum number of batches processed concurrently. Kept at 1 because
        /// batches share the network and loss-function caches.
        /// </summary>
        public int MaxBatchParallelism
        {
            get => 1;
            set
            {
                if (value > 1)
                    Logger.LogWarning("MaxBatchParallelism > 1 is not supported (shared network/loss cache state); using 1.");
            }
        }

        /// <summary>
        /// When enabled, serial evaluation batches use a short-lived
        /// <see cref="TensorArena{T}"/> for forward and loss intermediates.
        /// Parallel batches fall back to ordinary tensor ownership because the
        /// network and loss function keep shared caches.
        /// </summary>
        public bool UseBatchArena { get; set; } = true;

        public Evaluator(NeuralNetwork<T> network, int batchSize = 32, ILogger<Evaluator<T>>? logger = null)
        {
            Network = network;
            Logger = logger ?? NullLogger<Evaluator<T>>.Instance;
            BatchSize = batchSize;
        }

        public async ValueTask<T> EvaluateAsync( Tensor<T> data,  Tensor<T> labels, ILossFunction<T> lossFunction, CancellationToken cancellationToken = default)
        {
            using (Logger.BeginScope("Evaluator"))
            {
                bool wasTraining = Network.IsTraining;
                try
                {
                    Network.SetTraining(false);
                    LogInputDetails(data, labels);

                    int numSamples = data.Shape[0];
                    int totalBatches = (numSamples + BatchSize - 1) / BatchSize;
                    var batchLosses = new T[totalBatches];

                    await ProcessBatchesAsync(
                        data,
                        labels,
                        lossFunction,
                        numSamples,
                        totalBatches,
                        batchLosses,
                        cancellationToken);

                    T averageLoss = CalculateAverageLoss(batchLosses, totalBatches);
                    Logger.LogInformation($"Evaluation Loss: {averageLoss}");
                    return averageLoss;
                }
                catch (OperationCanceledException)
                {
                    Logger.LogWarning("Evaluation was cancelled.");
                    throw;
                }
                catch (Exception ex)
                {
                    Logger.LogError($"An error occurred during evaluation: {ex.Message}");
                    throw;
                }
                finally
                {
                    Network.SetTraining(wasTraining);
                }
            }
        }

        private void LogInputDetails(Tensor<T> data, Tensor<T> labels)
        {
            if (Logger.IsEnabled(LogLevel.Debug))
            {
                Logger.LogDebug("Evaluate started with Input Shape: [{data}], Labels Shape: [{labels}]",
                    data.GetShapeString(), labels.GetShapeString());
            }
            if (Logger.IsEnabled(LogLevel.Trace))
            {
                Logger.LogTrace("Evaluate started with Input Sample: [{data}], Labels Sample: [{labels}]",
                    data.GetSampleData(), labels.GetSampleData());
            }
        }

        private async Task ProcessBatchesAsync(Tensor<T> data, Tensor<T> labels, ILossFunction<T> lossFunction,  int numSamples, int totalBatches,  T[] batchLosses, CancellationToken cancellationToken)
        {
            int maxDegreeOfParallelism = Math.Max(1, MaxBatchParallelism);

            // Arenas are batch-local. Parallel batches share the network and
            // loss-function caches, so only use an arena when batches are serial.
            bool useBatchArena = UseBatchArena && maxDegreeOfParallelism == 1;

            var executionOptions = new ExecutionDataflowBlockOptions
            {
                MaxDegreeOfParallelism = maxDegreeOfParallelism,
                CancellationToken = cancellationToken
            };

            var actionBlock = new ActionBlock<int>(async batchIndex =>
            {
                using (Logger.BeginScope("Batch: {Batch}", batchIndex + 1))
                {
                    await ProcessBatchAsync(
                        data,
                        labels,
                        lossFunction,
                        numSamples,
                        batchIndex,
                        batchLosses,
                        useBatchArena,
                        cancellationToken);
                }
            }, executionOptions);

            for (int i = 0; i < totalBatches; i++)
            {
                await actionBlock.SendAsync(i, cancellationToken);
            }

            actionBlock.Complete();
            await actionBlock.Completion;
        }

        private async Task ProcessBatchAsync(Tensor<T> data, Tensor<T> labels, ILossFunction<T> lossFunction, int numSamples, int batchIndex, T[] batchLosses, bool useBatchArena, CancellationToken cancellationToken)
        {
            using TensorArena<T>? batchArena = useBatchArena ? new TensorArena<T>() : null;
            using IDisposable? arenaScope = batchArena?.BeginScope();

            cancellationToken.ThrowIfCancellationRequested();

            int batchStart = batchIndex * BatchSize;
            int currentBatchSize = Math.Min(BatchSize, numSamples - batchStart);

            var batchData = data.Slice(batchStart, currentBatchSize);
            var batchLabels = labels.Slice(batchStart, currentBatchSize);
            var predictions = await Network.ForwardAsync(batchData, cancellationToken);

            T batchLoss = lossFunction.ComputeLoss(predictions, batchLabels);

            lock (batchLosses)
            {
                batchLosses[batchIndex] = batchLoss;
            }

            LogBatchDetails(batchIndex, batchStart, currentBatchSize, batchData, batchLabels, predictions, batchLoss, batchLosses);
        }

        private void LogBatchDetails(int batchIndex, int batchStart, int currentBatchSize, Tensor<T> batchData, Tensor<T> batchLabels, Tensor<T> predictions, T batchLoss, T[] batchLosses)
        {
            if (Logger.IsEnabled(LogLevel.Debug))
            {
                Logger.LogDebug(
                    "Evaluate completed with Batch Index: [{batchIndex}], " +
                    "Batch Start: [{batchStart}], currentBatchSize: [{currentBatchSize}], " +
                    "Batch Data Shape: [{batchData}], Batch Labels Shape: [{batchLabels}], " +
                    "Predictions Shape: [{predictions}], Batch Loss: [{batchLoss}]",
                    batchIndex, batchStart, currentBatchSize, batchData.GetShapeString(),
                    batchLabels.GetShapeString(), predictions.GetShapeString(),
                    batchLoss);
            }

            if (Logger.IsEnabled(LogLevel.Trace))
            {
                Logger.LogTrace(
                    "Evaluate completed with Batch Data Sample: [{batchData}], " +
                    "Batch Labels Sample: [{batchLabels}], Predictions Sample: [{predictions}]",
                    batchData.GetSampleData(), batchLabels.GetSampleData(),
                    predictions.GetSampleData());
            }
        }

        private T CalculateAverageLoss(T[] batchLosses, int totalBatches)
        {
            T sum = T.Zero;
            for (int i = 0; i < totalBatches; i++) sum += batchLosses[i];
            return sum / T.CreateChecked(totalBatches);
        }

    }
}
