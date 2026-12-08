using System;
using System.Collections.Generic;
using System.Linq;
using System.Text;
using System.Threading.Tasks;

namespace HyperAI_UI
{
    //   var config = new SpiralDataset.SpiralConfig(
    //       samplesPerClass: dataSetSize,
    //       numClasses: 3,
    //       noiseLevel: 0.2f,
    //       turnsMultiplier: 4.0f,
    //       randomSeed: 42);

    //////var loggerFactory = CreateLogger();
    //////var cancellationToken = CancellationToken.None;   
    //////var config = new TrainingConfig
    //////{
    //////    DataSetSize = 100,
    //////    LearningRate = 0.05f,
    //////    // ... other settings
    //////};

    //////float prevValidLoss = 0.0f;
    //////var progress = new Progress<TrainingProgress>(p =>
    //////{
    //////    // Update UI here
    //////    prgBatchs.Value = p.CurrentBatch;
    //////    prgEpochs.Value = p.CurrentEpoch;
    //////    float diff = p.ValidationLoss - prevValidLoss;
    //////    txtLog.AppendText($"Epoch {p.CurrentEpoch}/{p.TotalEpochs}: Validation Loss = {p.ValidationLoss} ({(diff > 0 ? "+" : (diff < 0 ? "-" : "0"))}) ({diff}){Environment.NewLine}");
    //////    prgBatchs.Value = 0; // Reset batch progress bar for the next epoch
    //////    prevValidLoss = p.ValidationLoss;
    //////  //  txtResult.AppendText($"{p.GetEpochSummary()}");
    //////});

    //////var trainer = new SpiralDatasetTrainer(loggerFactory, progress);
    //////var result = await trainer.TrainAsync(config, cancellationToken);

    //   var (trainingData, trainingLabels) = HyperAI.Core.Data.Datasets.SpiralDataset.Generate(config);
    //   var (validationData, validationLabels) = HyperAI.Core.Data.Datasets.SpiralDataset.GenerateTestSet(config);

    //   var totalSamples = trainingData.Shape[0] + validationData.Shape[0];

    //   //// Proceed with splitting
    //   var trainSamples = (int)(totalSamples * 0.8);


    //   // Create logger factory
    //   var loggerFactory = CreateLogger();

    //   var logger = loggerFactory.CreateLogger("SpiralDataset");

    //   var trainerLogger = loggerFactory.CreateLogger<Trainer<float>>();
    //   var evalLogger = loggerFactory.CreateLogger<Evaluator<float>>();

    //   // Create the neural network using NeuralNetworkFactory
    //   var neuralNetworkFactory = new NeuralNetworkFactory<float>(
    //       visualizer: new SimpleVisualizer<float>(),
    //       loggerFactory: loggerFactory
    //   );

    //   neuralNetworkFactory
    //       .AddDenseLayer(
    //           inputSize: 2,
    //           outputSize: 64,
    //           activationFunction: ActivationFunctionType.Relu,
    //           weightInitializer: InitializerType.He,
    //           biasInitializer: InitializerType.Zero,
    //           name: "HiddenLayer1"
    //       )
    //       .AddDropoutLayer(0.2, "DroupOut 1")
    //       .AddDenseLayer(
    //           inputSize: 64,
    //           outputSize: 128,
    //           activationFunction: ActivationFunctionType.Relu,
    //           weightInitializer: InitializerType.He,
    //           biasInitializer: InitializerType.Zero,
    //           name: "HiddenLayer2"
    //       )
    //      .AddDropoutLayer(0.3, "DroupOut 2")
    //       .AddDenseLayer(
    //           inputSize: 128,
    //           outputSize: 64,
    //           activationFunction: ActivationFunctionType.Relu,
    //           weightInitializer: InitializerType.He,
    //           biasInitializer: InitializerType.Zero,
    //           name: "HiddenLayer3"
    //       )
    //       .AddDropoutLayer(0.2, "DroupOut 3")
    //       .AddDenseLayer(
    //           inputSize: 64,
    //           outputSize: 3, // Assuming 3 classes in the spiral dataset
    //           activationFunction: ActivationFunctionType.Softmax,
    //           weightInitializer: InitializerType.He,
    //           biasInitializer: InitializerType.Zero,
    //           name: "OutputLayer"
    //       );

    //   var neuralNetwork = neuralNetworkFactory.Build();

    //   // Create loss function
    //   var lossFunction = LossFunctionFactory<float>.CreateLossFunction(
    //       LossFunctionType.CategoricalCrossEntropyLoss,
    //       loggerFactory,
    //       axis: featureAxis,
    //       posClassWeight: 1,
    //       negClassWeight: 1,
    //       labelSmoothing: 0
    //   );

    //   // Create optimizer
    //   var optimizer = OptimizerFactory<float>.CreateOptimizer(
    //       OptimizerType.Adam,
    //       leaarningRate, 
    //       0.1f, 0.1f, 0.1f,
    //       loggerFactory
    //   );

    //   // Initialize the network
    //   await neuralNetwork.InitializeWeightsAsync();

    //   //var reg = RegularizationFactory<float>.CreateRegularization(HyperMath.src.Core.Regularizations.RegularizationType.L1, 0.2f, loggerFactory);

    //   // Set up trainer
    //   var trainer = new Trainer<float>(
    //       network: neuralNetwork,
    //       lossFunction: lossFunction,
    //       optimizer: optimizer,
    //       logger: trainerLogger,
    //       epochs: epochs,
    //       batchSize: batchSize, null, null, evalLogger

    //   );

    ////   trainer.GradientClippingThreshold =  1.0f; // Or another appropriate value

    //   // Configure early stopping and checkpointing
    //   trainer.UseEarlyStopping = earlyStopping;
    //   trainer.EarlyStoppingPatience = 10;
    //   trainer.EnableCheckpointing = true;
    //   trainer.CheckpointDirectory = "checkpoints";
    //   trainer.CheckpointInterval = 1;

    //   // Subscribe to events
    //   // Assuming prgEpochs and prgBatchs are UI elements like ProgressBar
    //   prgEpochs.Maximum = epochs; // Total number of epochs
    //   int totalBatches = (trainSamples + batchSize - 1) / batchSize;
    //   prgBatchs.Maximum = totalBatches; // Total number of batches per epoch

    //   trainer.BatchCompleted += (epoch, batch, loss) =>
    //   {
    //       this.Invoke((MethodInvoker)(() =>
    //       {
    //           prgBatchs.Value = batch;
    //           // Optionally update other UI elements
    //       }));
    //   };

    //   float prevValidLoss = 0.0f;
    //   trainer.EpochCompleted += (epoch, totalEpochs, validationLoss) =>
    //   {

    //       this.Invoke((MethodInvoker)(() =>
    //       {
    //           prgEpochs.Value = epoch;
    //           float diff = validationLoss - prevValidLoss;
    //           txtLog.AppendText($"Epoch {epoch}/{totalEpochs}: Validation Loss = {validationLoss} ({(diff > 0 ? "+" : (diff < 0 ? "-" : "0"))}) ({diff}){Environment.NewLine}");
    //           prgBatchs.Value = 0; // Reset batch progress bar for the next epoch
    //           prevValidLoss = validationLoss;
    //           txtResult.AppendText($"{trainer.Metrics.GetEpochSummary()}");
    //       }));
    //   };

    //   // Before training, check for NaN or Infinity in data
    //   CheckData(trainingData, "Training Data");
    //   CheckData(trainingLabels, "Training Labels");
    //   CheckData(validationData, "Validation Data");
    //   CheckData(validationLabels, "Validation Labels");

    //   // Start training
    //   await trainer.TrainAsync(
    //       trainingData: trainingData,
    //       trainingLabels: trainingLabels,
    //       validationData: validationData,
    //       validationLabels: validationLabels,
    //       cancellationToken: CancellationToken.None
    //   );



    //   // Evaluate the model on validation data
    //   var evaluator = new Evaluator<float>(neuralNetwork, batchSize: batchSize, evalLogger);
    //   var finalValidationLoss = await evaluator.EvaluateAsync(validationData, validationLabels, lossFunction);

    //   // Compute accuracy
    //   int correct = 0;
    //   var predictions = await neuralNetwork.ForwardAsync(validationData);

    //   for (int i = 0; i < validationData.Shape[0]; i++)
    //   {
    //       // Extract the ith prediction vector
    //       var predictedVector = predictions.Slice(i, 1).Reshape(predictions.Shape[featureAxis]);

    //       // Use ArgMax on the predicted vector
    //       var predictedClass = ArgMax(predictedVector);

    //       // Extract the true class from one-hot encoded targets
    //       var targetVector = validationLabels.Slice(i, 1).Reshape(validationLabels.Shape[featureAxis]);
    //       var trueClass = ArgMax(targetVector);

    //       if (predictedClass == trueClass)
    //       {
    //           correct++;
    //       }
    //   }

    //   float accuracy = (float)correct / validationData.Shape[0];
    //   txtResult.AppendText($"Validation Accuracy: {accuracy * 100:F2}%{Environment.NewLine}");

    //   // Optionally, get logs
    //   string logs = GetLogs();
    //   txtlogs.AppendText(logs);

    //static (Tensor<float> Inputs, Tensor<float> Targets) GenerateSpiralDataset(int samplesPerClass)
    //{
    //    int numClasses = 3;
    //    int dimensions = 2;
    //    int totalSamples = samplesPerClass * numClasses;

    //    var inputs = new Tensor<float>(totalSamples, dimensions);
    //    var targets = new Tensor<float>(totalSamples, numClasses);

    //    Random rand = new Random();

    //    for (int classNumber = 0; classNumber < numClasses; classNumber++)
    //    {
    //        for (int i = 0; i < samplesPerClass; i++)
    //        {
    //            float r = (float)i / samplesPerClass;
    //            float theta = (float)(classNumber * Math.PI + r * 4 * Math.PI + rand.NextDouble() * 0.2);

    //            float x = r * (float)Math.Sin(theta);
    //            float y = r * (float)Math.Cos(theta);

    //            int index = classNumber * samplesPerClass + i;
    //            inputs[index, 0] = x;
    //            inputs[index, 1] = y;

    //            targets[index, classNumber] = 1.0f; // One-hot encoding
    //        }
    //    }

    //    return (inputs, targets);
    //}

    //void CheckData(Tensor<float> data, string dataName)
    //{
    //    for (int i = 0; i < data.TotalSize; i++)
    //    {
    //        if (float.IsNaN(data.Data[i]) || float.IsInfinity(data.Data[i]))
    //        {
    //            throw new InvalidOperationException($"{dataName} contains NaN or Infinity at index {i}");
    //        }
    //    }
    //}

    //static int ArgMax(Tensor<float> tensor)
    //{

    //    int argMax = 0;
    //    float max = tensor[0];
    //    for (int i = 1; i < tensor.TotalSize; i++)
    //    {
    //        if (tensor[i] > max)
    //        {
    //            max = tensor[i];
    //            argMax = i;
    //        }
    //    }
    //    return argMax;
    //}

    //private async Task SpiralDataset()
    //{
    //    var (inputs, targets) = GenerateSpiralDataset(1000);
    //    int totalSamples = inputs.Shape[0];
    //    int trainSamples = (int)(totalSamples * 0.8);
    //    int validationSamples = totalSamples - trainSamples;

    //    var logger = CreateLogger();

    //    // instead of creating factory file temporery or using factory/////////////////////
    //    var networkLogger = logger.CreateLogger<NeuralNetwork<float>>();
    //    var layerLogger = logger.CreateLogger<DenseLayer<float>>();
    //    var trainerLogger = logger.CreateLogger<Trainer<float>>();
    //    var evalLogger = logger.CreateLogger<Evaluator<float>>();
    //    //var optimizerLogger = logger.CreateLogger<SGDOptimizer<float>>();
    //    //var weightInitializerLogger = logger.CreateLogger<HeInitializer<float>>();
    //    //var biasInitializerLogger = logger.CreateLogger<ZeroInitializer<float>>();
    //    //////////////////////////////////////////////////////////////////


    //    // Define activation functions
    //    var reluActivation = ActivationFunctionFactory<float>.Create(ActivationFunctionType.Relu, logger);
    //    var softActivation = ActivationFunctionFactory<float>.Create(ActivationFunctionType.Softmax, logger);

    //    // Define initializers
    //    var weightInitializer = InitializerFactory<float>.Create(InitializerType.He, 0, 0, logger);// new HeInitializer<float>(weightInitializerLogger);
    //    var biasInitializer = InitializerFactory<float>.Create(InitializerType.Zero, 0, 0, logger);//new ZeroInitializer<float>(biasInitializerLogger);

    //    // Training data
    //    var trainingData = inputs.Slice(0, trainSamples);
    //    var trainingLabels = targets.Slice(0, trainSamples);

    //    // Validation data
    //    var validationData = inputs.Slice(trainSamples, validationSamples);
    //    var validationLabels = targets.Slice(trainSamples, validationSamples);



    //    StringBuilder result = new StringBuilder();

    //    var neuralNetwork = new NeuralNetwork<float>(
    //        logger: networkLogger,
    //        visualizer: new SimpleVisualizer<float>()
    //    );

    //    // Add layers to the network
    //    neuralNetwork.AddLayer(new DenseLayer<float>(
    //        inputSize: 2,
    //        outputSize: 64,
    //        activation: reluActivation,
    //        weightInitializer: weightInitializer,
    //        biasInitializer: biasInitializer,
    //        name: "HiddenLayer1",
    //        logger: layerLogger
    //    ));

    //    neuralNetwork.AddLayer(new DenseLayer<float>(
    //        inputSize: 64,
    //        outputSize: 64,
    //        activation: reluActivation,
    //        weightInitializer: weightInitializer,
    //        biasInitializer: biasInitializer,
    //        name: "HiddenLayer2",
    //        logger: layerLogger
    //    ));

    //    neuralNetwork.AddLayer(new DenseLayer<float>(
    //        inputSize: 64,
    //        outputSize: 3, // Assuming 3 classes in the spiral dataset
    //        activation: softActivation,
    //        weightInitializer: weightInitializer,
    //        biasInitializer: biasInitializer,
    //        name: "OutputLayer",
    //        logger: layerLogger
    //    ));



    //    var optimizer = OptimizerFactory<float>.CreateOptimizer(OptimizerType.SGD, 0.01f, logger);// new SGDOptimizer<float>(learningRate: 0.01f, optimizerLogger);
    //    var lossFunction = LossFunctionFactory<float>.CreateLossFunction(LossFunctionType.CrossEntropyLoss, logger); //new CrossEntropyLoss<float>(losslog);
    //    //  var logger = neuralNetwork.Logger; // Use the same logger

    //    // Initialize the network
    //    neuralNetwork.InitializeWeights();


    //    var batchSize = 32;
    //    var epochs = 100;

    //    // Calculate total batches
    //    int totalBatches = (trainSamples + batchSize - 1) / batchSize;

    //    //var t = TrainerF
    //    var trainer = new Trainer<float>(
    //        network: neuralNetwork,
    //        lossFunction: lossFunction,
    //        optimizer: optimizer,
    //        logger: trainerLogger,
    //        epochs: epochs,
    //        batchSize: batchSize//,
    //                            //  regularization: regularization,
    //                            //  learningRateScheduler: learningRateScheduler
    //    );

    //    trainer.GradientClippingThreshold = 1.0f; // Or another appropriate value

    //    // Configure early stopping and checkpointing
    //    trainer.UseEarlyStopping = true;
    //    trainer.EarlyStoppingPatience = 10;
    //    trainer.EnableCheckpointing = true;
    //    trainer.CheckpointDirectory = "checkpoints";
    //    trainer.CheckpointInterval = 1;

    //    // Subscribe to events
    //    // Set maximum to the total number of epochs and batches
    //    prgEpochs.Maximum = epochs;          // Total number of epochs
    //    prgBatchs.Maximum = totalBatches;    // Total number of batches per epoch

    //    // Update progress bars inside event handlers
    //    trainer.BatchCompleted += (epoch, batch, loss) =>
    //    {
    //        this.Invoke((MethodInvoker)(() =>
    //        {
    //            prgBatchs.Value = batch;
    //            // Optionally update other UI elements
    //        }));
    //    };

    //    trainer.EpochCompleted += (epoch, totalEpochs, validationLoss) =>
    //    {
    //        this.Invoke((MethodInvoker)(() =>
    //        {
    //            prgEpochs.Value = epoch;
    //            txtLog.AppendText($"Epoch {epoch}/{totalEpochs}: Validation Loss = {validationLoss}{Environment.NewLine}");
    //            prgBatchs.Value = 0; // Reset batch progress bar for the next epoch
    //            txtResult.AppendText($"{trainer.Metrics.GetSummary()}{Environment.NewLine}");
    //        }));
    //    };

    //    // Before training
    //    CheckData(trainingData, "Training Data");
    //    CheckData(trainingLabels, "Training Labels");
    //    CheckData(validationData, "Validation Data");
    //    CheckData(validationLabels, "Validation Labels");


    //    // Start training
    //    await trainer.TrainAsync(
    //        trainingData: trainingData,
    //        trainingLabels: trainingLabels,
    //        validationData: validationData,
    //        validationLabels: validationLabels,
    //        cancellationToken: CancellationToken.None
    //    );

    //    // Evaluate the model on validation data
    //    var evaluator = new Evaluator<float>(neuralNetwork, batchSize, evalLogger);
    //    var finalValidationLoss = evaluator.Evaluate(validationData, validationLabels, lossFunction);

    //    // Optionally, compute accuracy
    //    int correct = 0;
    //    var predictions = neuralNetwork.Forward(validationData);

    //    for (int i = 0; i < validationData.Shape[0]; i++)
    //    {
    //        // Extract the ith prediction vector
    //        var predictedVector = predictions.Slice(i, 1).Reshape(predictions.Shape[1]);

    //        // Use ArgMax on the predicted vector
    //        var predictedClass = ArgMax(predictedVector);

    //        // Extract the true class from one-hot encoded targets
    //        var targetVector = validationLabels.Slice(i, 1).Reshape(validationLabels.Shape[1]);
    //        var trueClass = ArgMax(targetVector);

    //        if (predictedClass == trueClass)
    //        {
    //            correct++;
    //        }
    //    }

    //    float accuracy = (float)correct / validationData.Shape[0];
    //    txtResult.AppendText($"Validation Accuracy: {accuracy * 100:F2}%{Environment.NewLine}");

    //    //int correct = 0;
    //    //var predictions = neuralNetwork.Forward(validationData);
    //    //for (int i = 0; i < predictions.Shape[0]; i++)
    //    //{
    //    //    float predictedValue = predictions[i, 0];
    //    //    int predictedClass = predictedValue >= 0.5f ? 1 : 0;
    //    //    result.AppendLine($"(validationData[{i}, 0],    validationData[{i}, 1]): Input: {validationData[i, 0]}, {validationData[i, 1]} - Predicted: {predictedClass}, Predicted Value: {predictedValue}, Probability: {predictedValue:F4}");
    //    //}

    //    //for (int i = 0; i < validationData.Shape[0]; i++)
    //    //{
    //    //    // Extract the ith prediction vector (1D tensor of class probabilities)
    //    //    var predictedVector = predictions.Slice(i, 1).Squeeze(axis: 0);

    //    //    // Use ArgMax on the predicted vector
    //    //    var predictedClass = ArgMax(predictedVector);

    //    //    // Extract the true class from one-hot encoded targets
    //    //    var targetVector = validationLabels.Slice(i, 1).Squeeze(axis: 0);
    //    //    var trueClass = ArgMax(targetVector);

    //    //    if (predictedClass == trueClass)
    //    //    {
    //    //        correct++;
    //    //    }
    //    //}



    //    //float accuracy = (float)correct / validationData.Shape[0];
    //    //txtResult.AppendText(result.ToString());
    //    //txtResult.AppendText($"Validation Accuracy: {accuracy * 100:F2}%{Environment.NewLine}");

    //    string logs = GetLogs();
    //    txtlogs.AppendText(logs);
    //}


    //static (Tensor<float> Inputs, Tensor<float> Targets) GenerateSpiralDataset(int samplesPerClass)
    //{
    //    int numClasses = 3; // Changed from 2 to 3
    //    int dimensions = 2;
    //    int totalSamples = samplesPerClass * numClasses;

    //    var inputs = new Tensor<float>(totalSamples, dimensions);
    //    var targets = new Tensor<float>(totalSamples, numClasses);

    //    Random rand = new Random();

    //    for (int classNumber = 0; classNumber < numClasses; classNumber++)
    //    {
    //        for (int i = 0; i < samplesPerClass; i++)
    //        {
    //            float r = (float)i / samplesPerClass;
    //            float theta = (float)(classNumber * Math.PI + r * 4 * Math.PI + rand.NextDouble() * 0.2);

    //            float x = r * (float)Math.Sin(theta);
    //            float y = r * (float)Math.Cos(theta);

    //            int index = classNumber * samplesPerClass + i;
    //            inputs[index, 0] = x;
    //            inputs[index, 1] = y;

    //            targets[index, classNumber] = 1.0f; // One-hot encoding
    //        }
    //    }

    //    return (inputs, targets);
    //}

    //void CheckData(Tensor<float> data, string dataName)
    //{
    //    for (int i = 0; i < data.TotalSize; i++)
    //    {
    //        if (float.IsNaN(data.Data[i]) || float.IsInfinity(data.Data[i]))
    //        {
    //            throw new InvalidOperationException($"{dataName} contains NaN or Infinity at index {i}");
    //        }
    //    }
    //}

    //static int ArgMax(Tensor<float> tensor)
    //{
    //    int argMax = 0;
    //    float max = tensor[0];
    //    for (int i = 1; i < tensor.TotalSize; i++)
    //    {
    //        if (tensor[i] > max)
    //        {
    //            max = tensor[i];
    //            argMax = i;
    //        }
    //    }
    //    return argMax;
    //}


    // Helper method to create logger (assuming this was in your original code)
    //private ILoggerFactory CreateLogger()
    //{
    //    return LoggerFactory.Create(builder =>
    //    {
    //        builder
    //            .SetMinimumLevel(LogLevel.Information);
    //            //.AddConsole()
    //            //.AddDebug();
    //    });
    //}


    //public async Task TrainNetwork()
    //{
    //    // Generate dataset
    //    int totalSamples = 1000;
    //    var (inputs, labels) = GenerateCirclesDataset(totalSamples, noise: 0.1f);

    //    // Split into training and testing datasets (80% training, 20% testing)
    //    int trainSamples = (int)(totalSamples * 0.8);
    //    var trainingData = inputs.Slice(0, trainSamples);
    //    var trainingLabels = labels.Slice(0, trainSamples);
    //    var testData = inputs.Slice(trainSamples, totalSamples - trainSamples);
    //    var testLabels = labels.Slice(trainSamples, totalSamples - trainSamples);

    //    // Define activation functions
    //    var reluActivation = new ReLUActivation<float>();
    //    var sigmoidActivation = new SigmoidActivation<float>();

    //    // Define initializers
    //    IInitializer<float> weightInitializer = new XavierInitializer<float>();
    //    IInitializer<float> biasInitializer = new ZeroInitializer<float>();

    //    var logger = CreateLogger();

    //    // instead of creating factory file temporery/////////////////////
    //    var networkLogger = logger.CreateLogger<NeuralNetwork<float>>();
    //    var layerLogger = logger.CreateLogger<DenseLayer<float>>();
    //    var trainerLogger = logger.CreateLogger<Trainer<float>>();
    //    //////////////////////////////////////////////////////////////////


    //    // Create the neural network
    //    // var logger = new ConsoleLogger<float>();
    //    var visualizer = new SimpleVisualizer<float>();
    //    var network = new NeuralNetwork<float>(visualizer, networkLogger);

    //    // Add layers
    //    network.AddLayer(new DenseLayer<float>(
    //        inputSize: 2,
    //        outputSize: 16,
    //        activation: reluActivation,
    //        weightInitializer: weightInitializer,
    //        biasInitializer: biasInitializer,
    //        name: "HiddenLayer1",
    //        logger: layerLogger
    //    ));

    //    network.AddLayer(new DenseLayer<float>(
    //        inputSize: 16,
    //        outputSize: 16,
    //        activation: reluActivation,
    //        weightInitializer: weightInitializer,
    //        biasInitializer: biasInitializer,
    //        name: "HiddenLayer2",
    //        logger: layerLogger
    //    ));

    //    network.AddLayer(new DenseLayer<float>(
    //        inputSize: 16,
    //        outputSize: 1,
    //        activation: sigmoidActivation,
    //        weightInitializer: weightInitializer,
    //        biasInitializer: biasInitializer,
    //        name: "OutputLayer",
    //        logger: layerLogger
    //    ));

    //    // Define the loss function and optimizer
    //    var lossFunction = new BinaryCrossEntropyLoss<float>();
    //    var optimizer = new AdamOptimizer<float>(learningRate: 0.01f, 0f, 0f);

    //    // Define the trainer
    //    int epochs = 100;
    //    int batchSize = 32;
    //    var trainer = new Trainer<float>(
    //        network: network,
    //        lossFunction: lossFunction,
    //        optimizer: optimizer,
    //        logger: trainerLogger,
    //        epochs: epochs,
    //        batchSize: batchSize
    //    );

    //    trainer.BatchCompleted += (epoch, batch, loss) =>
    //    {
    //        // You can update progress here if needed
    //        // txtResult.AppendText($"Epoch {epoch}, Batch {batch}: Loss = {loss}{Environment.NewLine}");
    //    };

    //    trainer.EpochCompleted += (epoch, totalEpochs, validationLoss) =>
    //    {
    //        txtLivePreview.AppendText($"Epoch {epoch}/{totalEpochs}: Validation Loss = {validationLoss}{Environment.NewLine}");
    //    };

    //    // Train the network
    //    await trainer.TrainAsync(
    //        trainingData: trainingData,
    //        trainingLabels: trainingLabels,
    //        validationData: testData,
    //        validationLabels: testLabels,
    //        cancellationToken: CancellationToken.None
    //    );

    //    // Evaluate the network on the test data
    //    EvaluateNetwork(network, testData, testLabels);

    //    StringBuilder result = new StringBuilder();
    //    result.AppendLine("Predictions:");
    //    result.AppendLine(network.GetNetworkSummary());
    //    // result.AppendLine(network.GetAsciiArtVisualization());
    //    txtResult.AppendText(result.ToString());

    //    // Dispose resources
    //    network.Dispose();
    //}

    //public static (Tensor<float> inputs, Tensor<float> labels) GenerateCirclesDataset(int samples, float noise = 0.1f)
    //{
    //    Random rand = new Random();
    //    float[] inputsArray = new float[samples * 2];
    //    float[] labelsArray = new float[samples];

    //    for (int i = 0; i < samples; i++)
    //    {
    //        // Determine which circle the point belongs to
    //        int label = i % 2;
    //        labelsArray[i] = label;

    //        // Generate angle and radius
    //        float angle = (float)(rand.NextDouble() * Math.PI * 2);
    //        float radius = label == 0 ? (float)(0.5 + noise * rand.NextDouble()) : (float)(1.0 + noise * rand.NextDouble());

    //        // Calculate x and y
    //        inputsArray[i * 2] = (float)(radius * Math.Cos(angle));
    //        inputsArray[i * 2 + 1] = (float)(radius * Math.Sin(angle));
    //    }

    //    // Create tensors from the arrays
    //    Tensor<float> inputs = new Tensor<float>(inputsArray, new int[] { samples, 2 });
    //    Tensor<float> labels = new Tensor<float>(labelsArray, new int[] { samples, 1 });

    //    return (inputs, labels);
    //}

    //public void EvaluateNetwork(NeuralNetwork<float> network, Tensor<float> testData, Tensor<float> testLabels)
    //{
    //    // Get predictions
    //    var predictions = network.ForwardAsync(testData).Result;

    //    // Threshold the predictions
    //    int correct = 0;
    //    for (int i = 0; i < predictions.Shape[0]; i++)
    //    {
    //        float predictedValue = predictions[i, 0];
    //        int predictedClass = predictedValue >= 0.5f ? 1 : 0;
    //        int actualClass = (int)testLabels[i, 0];

    //        if (predictedClass == actualClass)
    //        {
    //            correct++;
    //        }
    //    }

    //    float accuracy = (float)correct / testLabels.Shape[0];
    //    txtResult.AppendText($"Accuracy on test set: {accuracy * 100:F2}%{Environment.NewLine}");
    //}

    //public void ShuffleData(ref Tensor<float> data, ref Tensor<float> labels)
    //{
    //    int numSamples = data.Shape[0];
    //    int[] indices = Enumerable.Range(0, numSamples).ToArray();
    //    Random rand = new Random();

    //    // Shuffle the indices
    //    for (int i = numSamples - 1; i > 0; i--)
    //    {
    //        int j = rand.Next(i + 1);
    //        int temp = indices[i];
    //        indices[i] = indices[j];
    //        indices[j] = temp;
    //    }

    //    // Create new tensors by gathering the shuffled indices
    //    data = data.Gather(indices);
    //    labels = labels.Gather(indices);
    //}
}
