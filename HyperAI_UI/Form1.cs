using HyperAI.Core.Data.Datasets;
using HyperAI.Core.Layers;
using HyperAI.Core.NeuralNetworks;
using HyperAI.Core.NeuralNetworks.Factory;
using HyperAI.Core.Trainings.Evaluators;
using HyperAI.Core.Trainings.Trainers;
using HyperAI.Loggings.StringLogger;
using HyperAI.Visualizations;
using HyperAI_UI.CustomTrainers;
using HyperMath.src.Core.ActivationFunctions;
using HyperMath.src.Core.ActivationFunctions.Factory;
using HyperMath.src.Core.Initializers;
using HyperMath.src.Core.LossFunctions;
using HyperMath.src.Core.LossFunctions.Factory;
using HyperMath.src.Core.Optimizers;
using HyperMath.src.Core.Optimizers.Factory;
using HyperMath.src.Core.Tensor;
using Microsoft.Extensions.DependencyInjection;
using Microsoft.Extensions.Logging;
using System.Collections.Concurrent;
using System.Text;
using static HyperAI_UI.CustomTrainers.SpiralDatasetTrainer;
using System.Threading;

namespace HyperAI_UI
{
    public partial class Form1 : Form
    {
        private CancellationTokenSource _cancellationTokenSource;

        public Form1()
        {
            InitializeComponent();
            btnTrain.Enabled = true;
            btnStop.Enabled = false;
        }

        public static Tensor<float> TensorFromArray(float[,] array)
        {
            int dim0 = array.GetLength(0);
            int dim1 = array.GetLength(1);
            Tensor<float> tensor = new Tensor<float>(dim0, dim1);

            for (int i = 0; i < dim0; i++)
            {
                for (int j = 0; j < dim1; j++)
                {
                    tensor[i, j] = array[i, j];
                }
            }

            return tensor;
        }
        private async void btnGo_Click(object sender, EventArgs e)
        {
            if (rdbXor.Checked)
                await Xor1();
            else if (rdbSpiral.Checked)
                await SpiralDataset();
        }

        private void btnStop_Click(object sender, EventArgs e)
        {
            _cancellationTokenSource?.Cancel();
        }


        ConcurrentQueue<string> logQueue = new ConcurrentQueue<string>();
        public ILoggerFactory CreateLogger()
        {
            // logBuilder = new StringBuilder();

            // Set up dependency injection
            var serviceCollection = new ServiceCollection();

            // Configure logging (consumer controls this)
            serviceCollection.AddLogging(builder =>
            {
                builder.SetMinimumLevel(LogLevel.Debug & LogLevel.Trace); // Default to warnings and above
                builder.AddProvider(new StringLoggerProvider(logQueue)); // Add custom logger provider
                //builder.AddDebug();
                // Add other logging providers as needed
            });

            // Build the service provider
            var serviceProvider = serviceCollection.BuildServiceProvider();

            // Get the logger factory
            var loggerFactory = serviceProvider.GetService<ILoggerFactory>();
            return loggerFactory;
        }

        private string GetLogs()
        {
            return string.Join(Environment.NewLine, logQueue);
        }

        private async Task Xor1(int epochs = 150, int batchSize = 4)
        {
            // Create input tensor
            float[,] inputsArray = new float[,]
            {
                { 0, 0 },
                { 0, 1 },
                { 1, 0 },
                { 1, 1 }
            };

            //  Create target tensor
            float[,] targetsArray = new float[,]
            {
                { 0 },
                { 1 },
                { 1 },
                { 0 }
            };


            var logger = CreateLogger();

            // instead of creating factory file temporery/////////////////////
            var networkLogger = logger.CreateLogger<NeuralNetwork<float>>();
            var layerLogger = logger.CreateLogger<DenseLayer<float>>();
            var trainerLogger = logger.CreateLogger<Trainer<float>>();
            //  var lossLogger = logger.CreateLogger<>
            //////////////////////////////////////////////////////////////////

            // Convert arrays to tensors
            Tensor<float> inputTensor = TensorFromArray(inputsArray);
            Tensor<float> targetTensor = TensorFromArray(targetsArray);

            // Define activation functions
            var sigmoidActivation = ActivationFunctionFactory<float>.Create(ActivationFunctionType.Sigmoid);
            var tanhActivation = ActivationFunctionFactory<float>.Create(ActivationFunctionType.Tanh);

            //  IInitializer<float> weightInitializer = new XavierInitializer<float>();
            //  IInitializer<float> biasInitializer = new ZeroInitializer<float>();

            // Define initializers
            var weightInitializer = new XavierInitializer<float>();
            var biasInitializer = new ZeroInitializer<float>();

            //  Define the loss function and optimizer
            var lossFunction = LossFunctionFactory<float>.CreateLossFunction(LossFunctionType.BinaryCrossEntropyLoss, logger, -1);//new BinaryCrossEntropyLoss<float>(); // Use BinaryCrossEntropyLoss
            var optimizer = OptimizerFactory<float>.CreateOptimizer(OptimizerType.Adam, 0.01f, 0.9f, 0.999f, logger);//new AdamOptimizer<float>(learningRate: 0.01f, 0f, 0f); // Use Adam optimizer


            //var logger = new HyperAI.Loggings.ConsoleLogger<float>();
            var visu = new SimpleVisualizer<float>();
            // Removed unused trainingMetrics variable



            ///
            //  Create the neural network
            var network = new NeuralNetwork<float>(visu, networkLogger);

            //   Add layers
            network.AddLayer(new DenseLayer<float>(
                inputSize: 2,
                outputSize: 4, // Hidden layer size
                activation: tanhActivation,
                weightInitializer: weightInitializer,
                biasInitializer: biasInitializer,
                name: "HiddenLayer",
                logger: layerLogger
            ));
            // network.AddLayer(new DropoutLayer<float>(0.0, "dd"));

            network.AddLayer(new DenseLayer<float>(
                inputSize: 4,
                outputSize: 1, // Output layer size
                activation: sigmoidActivation,
                weightInitializer: weightInitializer,
                biasInitializer: biasInitializer,
                name: "OutputLayer",
                logger: layerLogger
            ));





            var trainer = new Trainer<float>(
                network: network,
                lossFunction: lossFunction,
                optimizer: optimizer,
                logger: trainerLogger,
                epochs: epochs,
                batchSize: batchSize
            );

            // Configure early stopping and checkpointing
            trainer.UseEarlyStopping = false;
            trainer.EarlyStoppingPatience = 10;
            trainer.EnableCheckpointing = false;
            trainer.CheckpointDirectory = "checkpoints";
            trainer.CheckpointInterval = 1;

            //  Set up progress bars(if applicable)
            prgEpochs.Maximum = epochs; // Total batches = 1
            prgBatchs.Maximum = 4 * epochs;

            //  Subscribe to events
            trainer.BatchCompleted += (epoch, batch, loss) =>
            {
                //  Update progress bar or display batch information
                Invoke((MethodInvoker)(() =>
                 {
                     prgBatchs.Value = batch;
                     //  txtResult.AppendText($"Epoch {epoch}, Batch {batch}: Loss = {loss}{Environment.NewLine}");
                 }));
            };

            trainer.EpochCompleted += (epoch, totalEpochs, validationLoss) =>
            {
                //   Update progress bar or display epoch information
                Invoke((MethodInvoker)(() =>
                 {
                     prgEpochs.Value = epoch;
                     txtLivePreview.AppendText($"Epoch {epoch}/{totalEpochs}: Validation Loss = {validationLoss}{Environment.NewLine}");
                 }));
            };

            // Prepare data(since total samples = 4, we can use all as training data)
            var trainingData = inputTensor;
            var trainingLabels = targetTensor;

            //   Train the network
            await trainer.TrainAsync(
                trainingData: trainingData,
                trainingLabels: trainingLabels,
                validationData: trainingData,    // Using training data as validation data due to small size
                validationLabels: trainingLabels,
                cancellationToken: CancellationToken.None
            );

            //   Get predictions
            var predictions = await network.ForwardAsync(inputTensor);

            // Threshold the predictions to get binary outputs
            StringBuilder result = new StringBuilder();
            result.AppendLine("Predictions:");
            for (int i = 0; i < predictions.Shape[0]; i++)
            {
                float predictedValue = predictions[i, 0];
                int predictedClass = predictedValue >= 0.5f ? 1 : 0;
                result.AppendLine($"Input: {inputsArray[i, 0]}, {inputsArray[i, 1]} - Predicted: {predictedClass}, Probability: {predictedValue:F4}");
            }
            result.AppendLine(network.GetNetworkSummary());
            txtResult.AppendText(result.ToString());
            txtlogs.AppendText(GetLogs());
            network.Dispose();
        }


        private async Task SpiralDataset()
        {
            //try
            // {
            btnTrain.Enabled = false;
            btnStop.Enabled = true;

            var loggerFactory = CreateLogger();
            //var cancellationToken = CancellationToken.None;
            _cancellationTokenSource = new CancellationTokenSource();
            var cancellationToken = _cancellationTokenSource.Token;

            var config = new TrainingConfig
            {
                DataSetSize = 1000,
                FeatureAxis = 1,
                LearningRate = 0.01f,
                BatchSize = 3000,
                Epochs = 200,
                EarlyStopping = false,
                EarlyStoppingPatience = 10,
                CheckpointDirectory = "checkpoints",
                CheckpointInterval = 1,
               
            };

            int totalSamples = config.DataSetSize * 3;
            int totalBatches = (totalSamples + config.BatchSize - 1) / config.BatchSize;

            this.Invoke((MethodInvoker)(() =>
            {
                prgEpochs.Maximum = config.Epochs;
                prgBatchs.Maximum = totalBatches;
                txtLivePreview.Clear(); // Clear previous logs
            }));

            // Track both loss and epoch to prevent double logging
            float prevValidLoss = float.MaxValue;
            int lastLoggedEpoch = 0;

            var progress = new Progress<TrainingProgress>(p =>
            {
                this.Invoke((MethodInvoker)(() =>
                {
                    // Update progress bars
                    prgBatchs.Value = Math.Min(p.CurrentBatch, prgBatchs.Maximum);
                    prgEpochs.Value = Math.Min(p.CurrentEpoch, prgEpochs.Maximum);

                    // Only log once per epoch when validation occurs
                    if (p.CurrentEpoch != lastLoggedEpoch && p.ValidationLoss != 0)
                    {
                        lastLoggedEpoch = p.CurrentEpoch;

                        float diff = prevValidLoss != float.MaxValue ?
                            p.ValidationLoss - prevValidLoss : 0;

                        string logMessage = $"Epoch {p.CurrentEpoch}/{p.TotalEpochs}: " +
                                          $"Validation Loss = {p.ValidationLoss:F4}";

                        if (prevValidLoss != float.MaxValue)
                        {
                            logMessage += $" ({(diff >= 0 ? "+" : "-")}{Math.Abs(diff):F4})";
                        }
                        logMessage += Environment.NewLine;

                        txtLivePreview.AppendText(logMessage);
                        prevValidLoss = p.ValidationLoss;
                    }

                    // Reset batch progress at epoch start
                    if (p.CurrentBatch == 0)
                    {
                        prgBatchs.Value = 0;
                    }

                    txtLivePreview.ScrollToCaret();
                }));
            });

            var trainer = new SpiralDatasetTrainer(loggerFactory, progress);
            var (validationLoss, accuracy) = await trainer.TrainAsync(config, cancellationToken);

            // Display final results
            this.Invoke((MethodInvoker)(() =>
            {
                txtResult.Clear(); // Clear previous results
                txtResult.AppendText(
                    $"Training Completed{Environment.NewLine}" +
                    $"Final Validation Loss: {validationLoss:F4}{Environment.NewLine}" +
                    $"Final Accuracy: {accuracy:P2}{Environment.NewLine}");
            }));

            string logs = GetLogs();
            txtlogs.AppendText(logs);

            this.Invoke((MethodInvoker)(() =>
            {
                prgBatchs.Value = 0;
                prgEpochs.Value = 0;

                btnTrain.Enabled = true;
                btnStop.Enabled = false;
            }));

        }
    }
}
