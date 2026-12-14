After GPT was released in 2023, I started a few small projects to learn how neural networks work through trial and error. Later in 2024, I settled on the foundation of this project, then left it untouched.

A couple of days ago, I found it again after it had been abandoned since 2024. I used AI coding agents to help fix bugs, review the code, polish the UI, and add a few more features, then released it for educational purposes.

This project provides a basic foundation for creating neural networks on the fly through UI controls and training them on different datasets. It was designed from the start to be generic and object-oriented. There is still a lot of functionality in the backend that is not exposed in the UI yet.

The project includes default datasets and default network settings. The preset networks are not optimized by design, but they learn. Students can start by tweaking settings such as activation functions, learning rate, loss functions, initializers, and other parameters to improve performance, learn faster, and experiment with optimizations. It’s a fun learning exercise.

If the project picks up interest, I might port it to Rust.

Hani

---
 
 
 
 # HyperAI

HyperAI is an educational neural network framework in C# (.NET), built on top of **HyperMath** (a custom tensor/math library). It includes a **WPF Training Studio** for configuring datasets, building networks, training, and visualizing results.

> Status: experimental / educational project.

![HyperAI Training Studio](docs/images/training-studio.png)

## Projects

- **HyperMath** - tensor library (tensor ops, broadcasting, activations, losses, optimizers, initializers).
- **HyperAI** - neural network core (layers, network, trainer/evaluator, datasets, checkpointing).
- **HyperAI_WPF** - WPF "Training Studio" UI for interactive training and visualization.
- **HyperAI_UI** - WinForms UI (legacy/experimental).
- **HyperTesting / HyperMathUnitTest / HyperBench** - tests and benchmarks.

## Features

### Training Studio (WPF)
- Dataset selection and preview
- Configurable network builder (add/edit/remove/reorder layers)
- Training controls (optimizer, loss, LR, epochs, batch size, early stopping, scheduler, regularization, gradient clipping, checkpointing)
- Live dashboard (loss charts, dataset/prediction view, logs, results, history)
- Run history with saved network weights: reload a past run or continue training it
- Test tab: run the current network on any compatible 2D dataset and inspect actual vs predicted classes, a confusion matrix, and per-class accuracy charts
- Numeric-only inputs with live dataset previews

### Built-in datasets
- XOR, Noisy XOR
- Spiral
- Circles, Moons, Gaussian Blobs
- Concentric Rings, Checkerboard, Pinwheel
- Tiny Stripes (8x8, Conv2D), Tiny Squares (8x8, Conv2D)
- Custom CSV (classification)
- Custom (Drawn): paint a two- or three-class 2D dataset with the mouse and train on it

### Layers
- Dense
- BatchNorm
- Dropout
- Conv2D (basic NCHW CPU implementation)
- Flatten

### Math/Training components (HyperMath/HyperAI)
- Activations: ReLU, Sigmoid, Tanh, Identity, LeakyReLU, etc.
- Losses: Categorical Cross-Entropy, Binary Cross-Entropy, MSE (and others in core)
- Optimizers: SGD, Adam
- Initializers: He, Xavier, etc.
- Regularization: L1/L2
- LR scheduler: Exponential decay
- Checkpoint save/load (basic)

## Requirements

- Windows (WPF app)
- .NET SDK 10.0 (or the SDK version matching the solution)

## Build

```bash
dotnet build HyperAI.sln
```

Run tests:

```bash
dotnet test HyperTesting/HyperTesting.csproj
```

## Run the WPF Training Studio

```bash
dotnet run --project HyperAI_WPF/HyperAI_WPF.csproj
```

Or open `HyperAI.sln` in Visual Studio and run the `HyperAI_WPF` project.

## Notes

- The Conv2D implementation is a simple CPU loop (correctness-first) intended for small educational datasets.
- Image datasets (NCHW) use training metrics/accuracy; 2D scatter preview is available for 2D feature datasets.
- This project is evolving; APIs and UI may change.

## License

MIT License. See [LICENSE](LICENSE).
