using HyperMath.src.Core.Tensor;

namespace HyperAI.Core.Data.Datasets
{
    public static class SpiralDataset
    {

        // Constants for numerical stability
        private const float MinRadius = 1e-6f;
        private const float MaxRadius = 1.0f;
        private const float MinNoise = -0.5f;
        private const float MaxNoise = 0.5f;

        public readonly struct SpiralConfig
        {
            public readonly int SamplesPerClass;
            public readonly int NumClasses;
            public readonly float NoiseLevel;
            public readonly float TurnsMultiplier;
            public readonly int? RandomSeed;

            public SpiralConfig(
                int samplesPerClass = 100,
                int numClasses = 3,
                float noiseLevel = 0f,
                float turnsMultiplier = 4.0f,
                int? randomSeed = null)
            {
                SamplesPerClass = samplesPerClass;
                NumClasses = numClasses;
                NoiseLevel = noiseLevel;
                TurnsMultiplier = turnsMultiplier;
                RandomSeed = randomSeed;
            }

            public SpiralConfig Validate()
            {
                if (SamplesPerClass <= 0)
                    throw new ArgumentException("SamplesPerClass must be positive");
                if (NumClasses <= 1)
                    throw new ArgumentException("NumClasses must be greater than 1");
                if (NoiseLevel < 0)
                    throw new ArgumentException("NoiseLevel must be non-negative");
                if (TurnsMultiplier <= 0)
                    throw new ArgumentException("TurnsMultiplier must be positive");

                // Additional numerical stability checks
                if (float.IsInfinity(TurnsMultiplier) || float.IsNaN(TurnsMultiplier))
                    throw new ArgumentException("TurnsMultiplier must be a finite number");
                if (float.IsInfinity(NoiseLevel) || float.IsNaN(NoiseLevel))
                    throw new ArgumentException("NoiseLevel must be a finite number");

                return this;
            }
            //public SpiralConfig Validate()
            //{
            //    if (SamplesPerClass <= 0)
            //        throw new ArgumentException("SamplesPerClass must be positive");
            //    if (NumClasses <= 1)
            //        throw new ArgumentException("NumClasses must be greater than 1");
            //    if (NoiseLevel < 0)
            //        throw new ArgumentException("NoiseLevel must be non-negative");
            //    if (TurnsMultiplier <= 0)
            //        throw new ArgumentException("TurnsMultiplier must be positive");
            //    return this;
            //}
        }

        public static (Tensor<float> Inputs, Tensor<float> Targets) Generate(SpiralConfig config)
        {
            config.Validate();

            int totalSamples = config.SamplesPerClass * config.NumClasses;

            // Use CreateView for better memory efficiency
            float[] inputData = new float[totalSamples * 2];
            float[] targetData = new float[totalSamples * config.NumClasses];

            var inputs = new Tensor<float>(inputData, new[] { totalSamples, 2 });
            var targets = new Tensor<float>(targetData, new[] { totalSamples, config.NumClasses });

            // Pre-compute constants with numerical stability in mind
            float samplesPerClassF = config.SamplesPerClass;
            float twoPi = MathF.PI * 2f;
            float angleStep = twoPi / Math.Max(2, config.NumClasses); // Prevent division by small numbers

            if (totalSamples >= Tensor<float>.ParallelizationThreshold)
            {
                int seedBase = config.RandomSeed ?? Environment.TickCount;
                Parallel.For(0, config.NumClasses, new ParallelOptions { MaxDegreeOfParallelism = Environment.ProcessorCount },
                    classNumber =>
                    {
                        var random = new Random(unchecked(seedBase + (classNumber * 9973)));
                        GenerateClassSpiral(
                            classNumber,
                            config,
                            inputs,
                            targets,
                            random,
                            samplesPerClassF,
                            twoPi,
                            angleStep * classNumber);
                    });
            }
            else
            {
                var random = config.RandomSeed.HasValue ? new Random(config.RandomSeed.Value) : Random.Shared;
                for (int classNumber = 0; classNumber < config.NumClasses; classNumber++)
                {
                    GenerateClassSpiral(
                        classNumber,
                        config,
                        inputs,
                        targets,
                        random,
                        samplesPerClassF,
                        twoPi,
                        angleStep * classNumber);
                }
            }

            return (inputs, targets);
        }

        private static void GenerateClassSpiral(int classNumber, in SpiralConfig config, Tensor<float> inputs, Tensor<float> targets, Random random, float samplesPerClassF, float twoPi, float baseAngle)
        {
            int baseIndex = classNumber * config.SamplesPerClass;

            // Use stack allocation for better performance with small arrays
            Span<float> sinCache = stackalloc float[config.SamplesPerClass];
            Span<float> cosCache = stackalloc float[config.SamplesPerClass];

            // Pre-compute trigonometric values with numerical stability
            for (int i = 0; i < config.SamplesPerClass; i++)
            {
                // Clamp radius between MinRadius and MaxRadius for stability
                float r = Math.Clamp(i / samplesPerClassF, MinRadius, MaxRadius);

                // Add noise with bounds checking
                float noise = config.NoiseLevel * (float)(
                    Math.Clamp(random.NextDouble() - 0.5, MinNoise, MaxNoise));

                float theta = baseAngle + (r * config.TurnsMultiplier * twoPi) + noise;

                // Handle potential overflow in angle
                theta = theta % twoPi;
                if (theta < 0) theta += twoPi;

                // Use Math.Sin/Cos for better precision with large numbers
                sinCache[i] = (float)Math.Sin(theta);
                cosCache[i] = (float)Math.Cos(theta);


            }

            // Set points and targets using cached values
            for (int i = 0; i < config.SamplesPerClass; i++)
            {
                int index = baseIndex + i;
                float r = Math.Clamp(i / samplesPerClassF, MinRadius, MaxRadius);



                // Ensure values are within tensor bounds
                if (float.IsFinite(r) && float.IsFinite(sinCache[i]) && float.IsFinite(cosCache[i]))
                {
                    inputs[index, 0] = r * sinCache[i];
                    inputs[index, 1] = r * cosCache[i];
                    targets[index, classNumber] = 1.0f;

                }
                else
                {
                    // Handle edge cases with safe values
                    inputs[index, 0] = 0.0f;
                    inputs[index, 1] = 0.0f;
                    targets[index, classNumber] = 1.0f;
                }


            }
        }

        public static (Tensor<float> Inputs, Tensor<float> Targets) GenerateTestSet(in SpiralConfig trainConfig, float testNoiseMultiplier = 0.5f)
        {
            // Clamp noise multiplier for stability
            testNoiseMultiplier = Math.Clamp(testNoiseMultiplier, 0.0f, 1.0f);

            var testConfig = new SpiralConfig(
                samplesPerClass: Math.Max(1, trainConfig.SamplesPerClass / 4),
                numClasses: trainConfig.NumClasses,
                noiseLevel: trainConfig.NoiseLevel * testNoiseMultiplier,
                turnsMultiplier: trainConfig.TurnsMultiplier,
                randomSeed: trainConfig.RandomSeed.HasValue ?
                    trainConfig.RandomSeed.Value + 1 : null
            ).Validate();

            return Generate(testConfig);
        }
    }
}

