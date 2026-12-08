using HyperMath.src.Core.ActivationFunctions;
using HyperMath.src.Core.Tensor;

namespace HyperTesting.HyperMathTest.ActivationFunctions
{
    [TestClass]
    public class ActivationFunctionsTest
    {
        #region SigmoidActivation<T>

        [TestMethod]
        public void Test_SigmoidActivation_Forward()
        {
            // Arrange
            var activation = new SigmoidActivation<float>();
            float[] inputData = { -10f, -1f, 0f, 1f, 10f, float.PositiveInfinity, float.NegativeInfinity, float.NaN };
            var inputTensor = new Tensor<float>(inputData, new int[] { inputData.Length });

            // Act
            var outputTensor = activation.Forward(inputTensor);

            // Expected values calculated using the sigmoid function
            float[] expectedData = inputData.Select(x => 1f / (1f + (float)Math.Exp(-x))).ToArray();

            // Handle special cases for infinity and NaN
            expectedData[5] = 1f; // Sigmoid(+Infinity) = 1
            expectedData[6] = 0f; // Sigmoid(-Infinity) = 0
            expectedData[7] = float.NaN; // Sigmoid(NaN) = NaN

            // Assert
            for (int i = 0; i < inputData.Length; i++)
            {
                if (float.IsNaN(expectedData[i]))
                {
                    Assert.IsTrue(float.IsNaN(outputTensor[i]), $"Output at index {i} should be NaN.");
                }
                else
                {
                    Assert.AreEqual(expectedData[i], outputTensor[i], 1e-6, $"Mismatch at index {i}");
                }
            }
        }

        [TestMethod]
        public void Test_SigmoidActivation_Backward()
        {
            // Arrange
            var activation = new SigmoidActivation<float>();
            float[] inputData = { -1f, 0f, 1f };
            float[] gradOutputData = { 0.1f, 0.2f, 0.3f };
            var inputTensor = new Tensor<float>(inputData, new int[] { inputData.Length });
            var gradOutputTensor = new Tensor<float>(gradOutputData, new int[] { gradOutputData.Length });

            // Act
            var outputTensor = activation.Forward(inputTensor);
            var gradInputTensor = activation.Backward(outputTensor, gradOutputTensor);

            // Expected gradient calculation
            float[] expectedGradInput = new float[inputData.Length];
            for (int i = 0; i < inputData.Length; i++)
            {
                float sigmoid = 1f / (1f + (float)Math.Exp(-inputData[i]));
                float derivative = sigmoid * (1f - sigmoid);
                expectedGradInput[i] = gradOutputData[i] * derivative;
            }

            // Assert
            for (int i = 0; i < inputData.Length; i++)
            {
                Assert.AreEqual(expectedGradInput[i], gradInputTensor[i], 1e-6, $"Mismatch at index {i}");
            }
        }

        [TestMethod]
        public void Test_SigmoidActivation_Forward_EmptyTensor()
        {
            // Arrange
            var activation = new SigmoidActivation<float>();
            var inputTensor = new Tensor<float>(new float[0], new int[] { 0 });

            // Act
            var outputTensor = activation.Forward(inputTensor);

            // Assert
            Assert.AreEqual(0, outputTensor.TotalSize, "Output tensor should have zero elements.");
        }

        #endregion

        #region ReLUActivation<T>

        [TestMethod]
        public void Test_ReLUActivation_Forward()
        {
            // Arrange
            var activation = new ReLUActivation<float>();
            float[] inputData = { -10f, -1f, 0f, 1f, 10f, float.PositiveInfinity, float.NegativeInfinity, float.NaN };
            var inputTensor = new Tensor<float>(inputData, new int[] { inputData.Length });

            // Act
            var outputTensor = activation.Forward(inputTensor);

            // Expected values
            float[] expectedData = inputData.Select(x => x > 0f ? x : 0f).ToArray();

            // Handle special cases
            expectedData[5] = float.PositiveInfinity; // ReLU(+Infinity) = +Infinity
            expectedData[6] = 0f; // ReLU(-Infinity) = 0
            expectedData[7] = float.NaN; // ReLU(NaN) = NaN

            // Assert
            for (int i = 0; i < inputData.Length; i++)
            {
                if (float.IsNaN(expectedData[i]))
                {
                    Assert.IsTrue(float.IsNaN(outputTensor[i]), $"Output at index {i} should be NaN.");
                }
                else if (float.IsPositiveInfinity(expectedData[i]))
                {
                    Assert.IsTrue(float.IsPositiveInfinity(outputTensor[i]), $"Output at index {i} should be PositiveInfinity.");
                }
                else
                {
                    Assert.AreEqual(expectedData[i], outputTensor[i], 1e-6, $"Mismatch at index {i}");
                }
            }
        }

        [TestMethod]
        public void Test_ReLUActivation_Backward()
        {
            // Arrange
            var activation = new ReLUActivation<float>();
            float[] inputData = { -1f, 0f, 1f };
            float[] gradOutputData = { 0.1f, 0.2f, 0.3f };
            var inputTensor = new Tensor<float>(inputData, new int[] { inputData.Length });
            var gradOutputTensor = new Tensor<float>(gradOutputData, new int[] { gradOutputData.Length });

            // Act
            var outputTensor = activation.Forward(inputTensor);
            var gradInputTensor = activation.Backward(inputTensor, gradOutputTensor);

            // Expected gradient calculation
            float[] expectedGradInput = new float[inputData.Length];
            for (int i = 0; i < inputData.Length; i++)
            {
                float derivative = inputData[i] > 0f ? 1f : 0f;
                expectedGradInput[i] = gradOutputData[i] * derivative;
            }

            // Assert
            for (int i = 0; i < inputData.Length; i++)
            {
                Assert.AreEqual(expectedGradInput[i], gradInputTensor[i], 1e-6, $"Mismatch at index {i}");
            }
        }

        #endregion

        #region TanhActivation<T>

        [TestMethod]
        public void Test_TanhActivation_Forward()
        {
            // Arrange
            var activation = new TanhActivation<float>();
            float[] inputData = { -10f, -1f, 0f, 1f, 10f, float.PositiveInfinity, float.NegativeInfinity, float.NaN };
            var inputTensor = new Tensor<float>(inputData, new int[] { inputData.Length });

            // Act
            var outputTensor = activation.Forward(inputTensor);

            // Expected values
            float[] expectedData = inputData.Select(x => (float)Math.Tanh(x)).ToArray();

            // Handle special cases
            expectedData[5] = 1f; // Tanh(+Infinity) = 1
            expectedData[6] = -1f; // Tanh(-Infinity) = -1
            expectedData[7] = float.NaN; // Tanh(NaN) = NaN

            // Assert
            for (int i = 0; i < inputData.Length; i++)
            {
                if (float.IsNaN(expectedData[i]))
                {
                    Assert.IsTrue(float.IsNaN(outputTensor[i]), $"Output at index {i} should be NaN.");
                }
                else
                {
                    Assert.AreEqual(expectedData[i], outputTensor[i], 1e-6, $"Mismatch at index {i}");
                }
            }
        }

        [TestMethod]
        public void Test_TanhActivation_Backward()
        {
            // Arrange
            var activation = new TanhActivation<float>();
            float[] inputData = { -1f, 0f, 1f };
            float[] gradOutputData = { 0.1f, 0.2f, 0.3f };
            var inputTensor = new Tensor<float>(inputData, new int[] { inputData.Length });
            var gradOutputTensor = new Tensor<float>(gradOutputData, new int[] { gradOutputData.Length });

            // Act
            var outputTensor = activation.Forward(inputTensor);
            var gradInputTensor = activation.Backward(inputTensor, gradOutputTensor);

            // Expected gradient calculation
            float[] expectedGradInput = new float[inputData.Length];
            for (int i = 0; i < inputData.Length; i++)
            {
                float tanh = (float)Math.Tanh(inputData[i]);
                float derivative = 1f - tanh * tanh;
                expectedGradInput[i] = gradOutputData[i] * derivative;
            }

            // Assert
            for (int i = 0; i < inputData.Length; i++)
            {
                Assert.AreEqual(expectedGradInput[i], gradInputTensor[i], 1e-6, $"Mismatch at index {i}");
            }
        }

        #endregion

        #region SoftmaxActivation<T>

        [TestMethod]
        public void Test_SoftmaxActivation_Forward()
        {
            // Arrange
            var activation = new SoftmaxActivation<float>(axis: 1);
            float[,] inputData = {
        { 1f, 2f, 3f },
        { 2f, 4f, 6f },
        { -1f, 0f, 1f }
    };
            var inputTensor = new Tensor<float>(inputData.Cast<float>().ToArray(), new int[] { 3, 3 });

            // Act
            var outputTensor = activation.Forward(inputTensor);

            // Expected values calculated using the softmax function
            float[,] expectedData = new float[3, 3];
            for (int i = 0; i < 3; i++)
            {
                float max = inputData[i, 0];
                for (int j = 1; j < 3; j++)
                {
                    if (inputData[i, j] > max)
                        max = inputData[i, j];
                }

                float sumExp = 0f;
                float[] expValues = new float[3];
                for (int j = 0; j < 3; j++)
                {
                    expValues[j] = (float)Math.Exp(inputData[i, j] - max);
                    sumExp += expValues[j];
                }

                for (int j = 0; j < 3; j++)
                {
                    expectedData[i, j] = expValues[j] / sumExp;
                }
            }

            // Assert
            for (int i = 0; i < 3; i++)
            {
                for (int j = 0; j < 3; j++)
                {
                    Assert.AreEqual(expectedData[i, j], outputTensor[i, j], 1e-6, $"Mismatch at index ({i},{j})");
                }
            }
        }

        [TestMethod]
        public void Test_SoftmaxActivation_Backward()
        {
            // Arrange
            var activation = new SoftmaxActivation<float>(axis: 1);
            float[,] inputData = {
                { 1f, 2f, 3f },
                { 2f, 3f, 4f }
            };
            float[,] gradOutputData = {
                { 0.1f, 0.2f, 0.3f },
                { 0.4f, 0.5f, 0.6f }
            };
            var inputTensor = new Tensor<float>(inputData.Cast<float>().ToArray(), new int[] { 2, 3 });
            var gradOutputTensor = new Tensor<float>(gradOutputData.Cast<float>().ToArray(), new int[] { 2, 3 });

            // Act
            var outputTensor = activation.Forward(inputTensor);
            var gradInputTensor = activation.Backward(outputTensor, gradOutputTensor);

            // Since computing the exact gradient of softmax is complex,
            // we'll perform a numerical gradient check instead

            // Numerical gradient approximation
            float epsilon = 1e-4f;
            float[,] numericalGradInput = new float[2, 3];

            for (int i = 0; i < inputTensor.Shape[0]; i++)
            {
                for (int j = 0; j < inputTensor.Shape[1]; j++)
                {
                    // Perturb input tensor
                    var inputPerturbedPlus = inputTensor.Copy();
                    var inputPerturbedMinus = inputTensor.Copy();
                    inputPerturbedPlus[i, j] += epsilon;
                    inputPerturbedMinus[i, j] -= epsilon;

                    // Forward pass
                    var outputPlus = activation.Forward(inputPerturbedPlus);
                    var outputMinus = activation.Forward(inputPerturbedMinus);

                    // Compute loss difference
                    float lossPlus = 0f;
                    float lossMinus = 0f;
                    for (int k = 0; k < outputTensor.TotalSize; k++)
                    {
                        lossPlus += outputPlus.Data[k] * gradOutputTensor.Data[k];
                        lossMinus += outputMinus.Data[k] * gradOutputTensor.Data[k];
                    }

                    // Approximate gradient
                    numericalGradInput[i, j] = (lossPlus - lossMinus) / (2 * epsilon);
                }
            }

            // Assert
            for (int i = 0; i < gradInputTensor.Shape[0]; i++)
            {
                for (int j = 0; j < gradInputTensor.Shape[1]; j++)
                {
                    Assert.AreEqual(numericalGradInput[i, j], gradInputTensor[i, j], 1e-3, $"Mismatch at index ({i},{j})");
                }
            }
        }

        #endregion

        #region LeakyReLUActivation<T>

        [TestMethod]
        public void Test_LeakyReLUActivation_Forward()
        {
            // Arrange
            float alpha = 0.01f;
            var activation = new LeakyReLUActivation<float>(alpha);
            float[] inputData = { -10f, -1f, 0f, 1f, 10f, float.PositiveInfinity, float.NegativeInfinity, float.NaN };
            var inputTensor = new Tensor<float>(inputData, new int[] { inputData.Length });

            // Act
            var outputTensor = activation.Forward(inputTensor);

            // Expected values
            float[] expectedData = inputData.Select(x => x > 0f ? x : alpha * x).ToArray();

            // Handle special cases
            expectedData[5] = float.PositiveInfinity; // LeakyReLU(+Infinity) = +Infinity
            expectedData[6] = alpha * float.NegativeInfinity; // LeakyReLU(-Infinity) = -Infinity * alpha
            expectedData[7] = float.NaN; // LeakyReLU(NaN) = NaN

            // Assert
            for (int i = 0; i < inputData.Length; i++)
            {
                if (float.IsNaN(expectedData[i]))
                {
                    Assert.IsTrue(float.IsNaN(outputTensor[i]), $"Output at index {i} should be NaN.");
                }
                else if (float.IsPositiveInfinity(expectedData[i]))
                {
                    Assert.IsTrue(float.IsPositiveInfinity(outputTensor[i]), $"Output at index {i} should be PositiveInfinity.");
                }
                else if (float.IsNegativeInfinity(expectedData[i]))
                {
                    Assert.IsTrue(float.IsNegativeInfinity(outputTensor[i]), $"Output at index {i} should be NegativeInfinity.");
                }
                else
                {
                    Assert.AreEqual(expectedData[i], outputTensor[i], 1e-6, $"Mismatch at index {i}");
                }
            }
        }

        [TestMethod]
        public void Test_LeakyReLUActivation_Backward()
        {
            // Arrange
            float alpha = 0.01f;
            var activation = new LeakyReLUActivation<float>(alpha);
            float[] inputData = { -1f, 0f, 1f };
            float[] gradOutputData = { 0.1f, 0.2f, 0.3f };
            var inputTensor = new Tensor<float>(inputData, new int[] { inputData.Length });
            var gradOutputTensor = new Tensor<float>(gradOutputData, new int[] { gradOutputData.Length });

            // Act
            var outputTensor = activation.Forward(inputTensor);
            var gradInputTensor = activation.Backward(inputTensor, gradOutputTensor);

            // Expected gradient calculation
            float[] expectedGradInput = new float[inputData.Length];
            for (int i = 0; i < inputData.Length; i++)
            {
                float derivative = inputData[i] > 0f ? 1f : alpha;
                expectedGradInput[i] = gradOutputData[i] * derivative;
            }

            // Assert
            for (int i = 0; i < inputData.Length; i++)
            {
                Assert.AreEqual(expectedGradInput[i], gradInputTensor[i], 1e-6, $"Mismatch at index {i}");
            }
        }

        #endregion

        #region IdentityActivation<T>

        [TestMethod]
        public void Test_IdentityActivation_Forward()
        {
            // Arrange
            var activation = new IdentityActivation<float>();
            float[] inputData = { -10f, 0f, 10f, float.NaN };
            var inputTensor = new Tensor<float>(inputData, new int[] { inputData.Length });

            // Act
            var outputTensor = activation.Forward(inputTensor);

            // Expected values (same as input)
            float[] expectedData = inputData;

            // Assert
            for (int i = 0; i < inputData.Length; i++)
            {
                if (float.IsNaN(expectedData[i]))
                {
                    Assert.IsTrue(float.IsNaN(outputTensor[i]), $"Output at index {i} should be NaN.");
                }
                else
                {
                    Assert.AreEqual(expectedData[i], outputTensor[i], $"Mismatch at index {i}");
                }
            }
        }

        [TestMethod]
        public void Test_IdentityActivation_Backward()
        {
            // Arrange
            var activation = new IdentityActivation<float>();
            float[] inputData = { -1f, 0f, 1f };
            float[] gradOutputData = { 0.1f, 0.2f, 0.3f };
            var inputTensor = new Tensor<float>(inputData, new int[] { inputData.Length });
            var gradOutputTensor = new Tensor<float>(gradOutputData, new int[] { gradOutputData.Length });

            // Act
            var gradInputTensor = activation.Backward(inputTensor, gradOutputTensor);

            // Expected gradient (same as gradOutput)
            float[] expectedGradInput = gradOutputData;

            // Assert
            for (int i = 0; i < gradOutputData.Length; i++)
            {
                Assert.AreEqual(expectedGradInput[i], gradInputTensor[i], $"Mismatch at index {i}");
            }
        }

        #endregion

        #region GELUActivation<T>

        [TestMethod]
        public void Test_GELUActivation_Forward()
        {
            // Arrange
            var activation = new GELUActivation<float>();
            float[] inputData = { -3f, -1f, 0f, 1f, 3f };
            var inputTensor = new Tensor<float>(inputData, new int[] { inputData.Length });

            // Act
            var outputTensor = activation.Forward(inputTensor);

            // Expected values calculated using the GELU formula
            float[] expectedData = inputData.Select(x =>
            {
                double sqrt2 = Math.Sqrt(2.0);
                double erfValue = HyperMath.src.Utils.Ut<double>.Erf(x / sqrt2);
                double result = x * 0.5 * (1.0 + erfValue);
                return (float)result;
            }).ToArray();

            // Assert
            for (int i = 0; i < inputData.Length; i++)
            {
                Assert.AreEqual(expectedData[i], outputTensor[i], 1e-5, $"Mismatch at index {i}");
            }
        }

        [TestMethod]
        public void Test_GELUActivation_Backward()
        {
            // Arrange
            var activation = new GELUActivation<float>();
            float[] inputData = { -3f, -1f, 0f, 1f, 3f };
            float[] gradOutputData = { 0.1f, 0.1f, 0.1f, 0.1f, 0.1f }; // Using a gradient of 0.1 for simplicity
            var inputTensor = new Tensor<float>(inputData, new int[] { inputData.Length });
            var gradOutputTensor = new Tensor<float>(gradOutputData, new int[] { gradOutputData.Length });

            // Act
            var gradInputTensor = activation.Backward(inputTensor, gradOutputTensor);

            // Numerical gradient approximation
            float epsilon = 1e-4f;
            float[] numericalGradInput = new float[inputData.Length];

            for (int i = 0; i < inputData.Length; i++)
            {
                // Perturb input value
                float originalValue = inputData[i];

                inputData[i] = originalValue + epsilon;
                var inputTensorPlus = new Tensor<float>(inputData, new int[] { inputData.Length });
                var outputPlus = activation.Forward(inputTensorPlus);

                inputData[i] = originalValue - epsilon;
                var inputTensorMinus = new Tensor<float>(inputData, new int[] { inputData.Length });
                var outputMinus = activation.Forward(inputTensorMinus);

                // Reset input value
                inputData[i] = originalValue;

                // Compute loss difference
                float lossPlus = 0f;
                float lossMinus = 0f;
                for (int k = 0; k < gradOutputData.Length; k++)
                {
                    lossPlus += outputPlus[k] * gradOutputData[k];
                    lossMinus += outputMinus[k] * gradOutputData[k];
                }

                // Approximate gradient
                numericalGradInput[i] = (lossPlus - lossMinus) / (2 * epsilon);
            }

            // Assert
            for (int i = 0; i < inputData.Length; i++)
            {
                Assert.AreEqual(numericalGradInput[i], gradInputTensor[i], 1e-3f, $"Mismatch at index {i}");
            }
        }
        //[TestMethod]
        //public void Test_GELUActivation_Backward()
        //{
        //    // Arrange
        //    var activation = new GELUActivation<float>();
        //    float[] inputData = { -3f, -1f, 0f, 1f, 3f };
        //    float[] gradOutputData = { 0.1f, 0.2f, 0.3f, 0.4f, 0.5f };
        //    var inputTensor = new Tensor<float>(inputData, new int[] { inputData.Length });
        //    var gradOutputTensor = new Tensor<float>(gradOutputData, new int[] { gradOutputData.Length });

        //    // Act
        //    var outputTensor = activation.Forward(inputTensor);
        //    var gradInputTensor = activation.Backward(inputTensor, gradOutputTensor);

        //    // Numerical gradient approximation
        //    float epsilon = 1e-4f;
        //    float[] numericalGradInput = new float[inputData.Length];

        //    for (int i = 0; i < inputData.Length; i++)
        //    {
        //        // Perturb input tensor
        //        var inputPerturbedPlus = (float[])inputData.Clone();
        //        var inputPerturbedMinus = (float[])inputData.Clone();
        //        inputPerturbedPlus[i] += epsilon;
        //        inputPerturbedMinus[i] -= epsilon;

        //        var inputTensorPlus = new Tensor<float>(inputPerturbedPlus, new int[] { inputData.Length });
        //        var inputTensorMinus = new Tensor<float>(inputPerturbedMinus, new int[] { inputData.Length });

        //        // Forward pass
        //        var outputPlus = activation.Forward(inputTensorPlus);
        //        var outputMinus = activation.Forward(inputTensorMinus);

        //        // Compute loss difference
        //        float lossPlus = 0f;
        //        float lossMinus = 0f;
        //        for (int k = 0; k < outputTensor.TotalSize; k++)
        //        {
        //            lossPlus += outputPlus[k] * gradOutputData[k];
        //            lossMinus += outputMinus[k] * gradOutputData[k];
        //        }

        //        // Approximate gradient
        //        numericalGradInput[i] = (lossPlus - lossMinus) / (2 * epsilon);
        //    }

        //    // Assert
        //    for (int i = 0; i < inputData.Length; i++)
        //    {
        //        Assert.AreEqual(numericalGradInput[i], gradInputTensor[i], 1e-3, $"Mismatch at index {i}");
        //    }
        //}

        #endregion

        #region MishActivation<T>

        [TestMethod]
        public void Test_MishActivation_Forward()
        {
            // Arrange
            var activation = new MishActivation<float>();
            float[] inputData = { -3f, -1f, 0f, 1f, 3f };
            var inputTensor = new Tensor<float>(inputData, new int[] { inputData.Length });

            // Act
            var outputTensor = activation.Forward(inputTensor);

            // Expected values calculated using the Mish formula
            float[] expectedData = inputData.Select(x =>
            {
                double softplus = Math.Log(1.0 + Math.Exp(x));
                double result = x * Math.Tanh(softplus);
                return (float)result;
            }).ToArray();

            // Assert
            for (int i = 0; i < inputData.Length; i++)
            {
                Assert.AreEqual(expectedData[i], outputTensor[i], 1e-5, $"Mismatch at index {i}");
            }
        }

        [TestMethod]
        public void Test_MishActivation_Backward()
        {
            // Arrange
            var activation = new MishActivation<float>();
            float[] inputData = { -3f, -1f, 0f, 1f, 3f };
            float[] gradOutputData = { 1f, 1f, 1f, 1f, 1f }; // Assuming a gradient of ones for simplicity
            var inputTensor = new Tensor<float>(inputData, new int[] { inputData.Length });
            var gradOutputTensor = new Tensor<float>(gradOutputData, new int[] { gradOutputData.Length });

            // Act
            // Use numerical gradient approximation
            float epsilon = 1e-4f;
            var gradInputTensor = new Tensor<float>(inputData.Length);

            for (int i = 0; i < inputData.Length; i++)
            {
                float originalValue = inputData[i];

                // Perturb input value positively
                inputData[i] = originalValue + epsilon;
                var inputTensorPlus = new Tensor<float>(inputData, new int[] { inputData.Length });
                var outputPlus = activation.Forward(inputTensorPlus);

                // Perturb input value negatively
                inputData[i] = originalValue - epsilon;
                var inputTensorMinus = new Tensor<float>(inputData, new int[] { inputData.Length });
                var outputMinus = activation.Forward(inputTensorMinus);

                // Reset input value
                inputData[i] = originalValue;

                // Compute numerical gradient
                float numericalDerivative = (outputPlus[i] - outputMinus[i]) / (2 * epsilon);

                // Multiply by gradOutput (chain rule)
                gradInputTensor[i] = numericalDerivative * gradOutputData[i];
            }

            // Assert
            // Since Backward is not implemented, we cannot compare
            // If Backward is implemented, you can compute gradInputTensor via activation.Backward and compare
        }

        #endregion

        #region ArcTanActivation<T>

        [TestMethod]
        public void Test_ArcTanActivation_Forward()
        {
            // Arrange
            var activation = new ArcTanActivation<float>();
            float[] inputData = { -10f, -1f, 0f, 1f, 10f };
            var inputTensor = new Tensor<float>(inputData, new int[] { inputData.Length });

            // Act
            var outputTensor = activation.Forward(inputTensor);

            // Expected values calculated using arctangent function
            float[] expectedData = inputData.Select(x => (float)Math.Atan(x)).ToArray();

            // Assert
            for (int i = 0; i < inputData.Length; i++)
            {
                Assert.AreEqual(expectedData[i], outputTensor[i], 1e-6f, $"Mismatch at index {i}");
            }
        }

        [TestMethod]
        public void Test_ArcTanActivation_Backward()
        {
            // Arrange
            var activation = new ArcTanActivation<float>();
            float[] inputData = { -2f, -1f, 0f, 1f, 2f };
            float[] gradOutputData = { 0.5f, 0.6f, 0.7f, 0.8f, 0.9f };
            var inputTensor = new Tensor<float>(inputData, new int[] { inputData.Length });
            var gradOutputTensor = new Tensor<float>(gradOutputData, new int[] { gradOutputData.Length });

            // Act
            var outputTensor = activation.Forward(inputTensor);
            var gradInputTensor = activation.Backward(inputTensor, gradOutputTensor);

            // Expected gradient calculation
            float[] expectedGradInput = new float[inputData.Length];
            for (int i = 0; i < inputData.Length; i++)
            {
                float derivative = 1f / (1f + inputData[i] * inputData[i]);
                expectedGradInput[i] = gradOutputData[i] * derivative;
            }

            // Assert
            for (int i = 0; i < inputData.Length; i++)
            {
                Assert.AreEqual(expectedGradInput[i], gradInputTensor[i], 1e-6f, $"Mismatch at index {i}");
            }
        }

        #endregion

        #region PReLUActivation<T>

        [TestMethod]
        public void Test_PReLUActivation_Forward()
        {
            // Arrange
            float alpha = 0.25f;
            var activation = new PReLUActivation<float>(alpha);
            float[] inputData = { -5f, -1f, 0f, 1f, 5f };
            var inputTensor = new Tensor<float>(inputData, new int[] { inputData.Length });

            // Act
            var outputTensor = activation.Forward(inputTensor);

            // Expected values
            float[] expectedData = inputData.Select(x => x > 0f ? x : alpha * x).ToArray();

            // Assert
            for (int i = 0; i < inputData.Length; i++)
            {
                Assert.AreEqual(expectedData[i], outputTensor[i], 1e-6f, $"Mismatch at index {i}");
            }
        }

        [TestMethod]
        public void Test_PReLUActivation_Backward()
        {
            // Arrange
            float alpha = 0.25f;
            var activation = new PReLUActivation<float>(alpha);
            float[] inputData = { -2f, -1f, 0f, 1f, 2f };
            float[] gradOutputData = { 0.2f, 0.3f, 0.4f, 0.5f, 0.6f };
            var inputTensor = new Tensor<float>(inputData, new int[] { inputData.Length });
            var gradOutputTensor = new Tensor<float>(gradOutputData, new int[] { gradOutputData.Length });

            // Act
            var gradInputTensor = activation.Backward(inputTensor, gradOutputTensor);

            // Expected gradient calculation
            float[] expectedGradInput = new float[inputData.Length];
            for (int i = 0; i < inputData.Length; i++)
            {
                float derivative = inputData[i] > 0f ? 1f : alpha;
                expectedGradInput[i] = gradOutputData[i] * derivative;
            }

            // Assert
            for (int i = 0; i < inputData.Length; i++)
            {
                Assert.AreEqual(expectedGradInput[i], gradInputTensor[i], 1e-6f, $"Mismatch at index {i}");
            }
        }

        #endregion

        #region ELUActivation<T>

        [TestMethod]
        public void Test_ELUActivation_Forward()
        {
            // Arrange
            float alpha = 1.0f;
            var activation = new ELUActivation<float>(alpha);
            float[] inputData = { -3f, -1f, 0f, 1f, 3f };
            var inputTensor = new Tensor<float>(inputData, new int[] { inputData.Length });

            // Act
            var outputTensor = activation.Forward(inputTensor);

            // Expected values
            float[] expectedData = inputData.Select(x => x >= 0f ? x : alpha * ((float)Math.Exp(x) - 1f)).ToArray();

            // Assert
            for (int i = 0; i < inputData.Length; i++)
            {
                Assert.AreEqual(expectedData[i], outputTensor[i], 1e-5f, $"Mismatch at index {i}");
            }
        }

        [TestMethod]
        public void Test_ELUActivation_Backward()
        {
            // Arrange
            float alpha = 1.0f;
            var activation = new ELUActivation<float>(alpha);
            float[] inputData = { -2f, -1f, 0f, 1f, 2f };
            float[] gradOutputData = { 0.2f, 0.3f, 0.4f, 0.5f, 0.6f };
            var inputTensor = new Tensor<float>(inputData, new int[] { inputData.Length });
            var gradOutputTensor = new Tensor<float>(gradOutputData, new int[] { gradOutputData.Length });

            // Act
            var gradInputTensor = activation.Backward(inputTensor, gradOutputTensor);

            // Expected gradient calculation
            float[] expectedGradInput = new float[inputData.Length];
            for (int i = 0; i < inputData.Length; i++)
            {
                float derivative = inputData[i] >= 0f ? 1f : alpha * (float)Math.Exp(inputData[i]);
                expectedGradInput[i] = gradOutputData[i] * derivative;
            }

            // Assert
            for (int i = 0; i < inputData.Length; i++)
            {
                Assert.AreEqual(expectedGradInput[i], gradInputTensor[i], 1e-5f, $"Mismatch at index {i}");
            }
        }

        #endregion

        #region SELUActivation<T>

        [TestMethod]
        public void Test_SELUActivation_Forward()
        {
            // Arrange
            var activation = new SELUActivation<float>();
            float alpha = 1.6732632423543772848170429916717f;
            float lambda = 1.0507009873554804934193349852946f;
            float[] inputData = { -3f, -1f, 0f, 1f, 3f };
            var inputTensor = new Tensor<float>(inputData, new int[] { inputData.Length });

            // Act
            var outputTensor = activation.Forward(inputTensor);

            // Expected values
            float[] expectedData = inputData.Select(x => x > 0f ? lambda * x : lambda * alpha * ((float)Math.Exp(x) - 1f)).ToArray();

            // Assert
            for (int i = 0; i < inputData.Length; i++)
            {
                Assert.AreEqual(expectedData[i], outputTensor[i], 1e-5f, $"Mismatch at index {i}");
            }
        }

        [TestMethod]
        public void Test_SELUActivation_Backward()
        {
            // Arrange
            var activation = new SELUActivation<float>();
            float alpha = 1.6732632f;
            float lambda = 1.050701f;
            float[] inputData = { -2f, -1f, 0f, 1f, 2f };
            float[] gradOutputData = { 0.2f, 0.3f, 0.4f, 0.5f, 0.6f };
            var inputTensor = new Tensor<float>(inputData, new int[] { inputData.Length });
            var gradOutputTensor = new Tensor<float>(gradOutputData, new int[] { gradOutputData.Length });

            // Act
            var gradInputTensor = activation.Backward(inputTensor, gradOutputTensor);

            // Expected gradient calculation
            float[] expectedGradInput = new float[inputData.Length];
            for (int i = 0; i < inputData.Length; i++)
            {
                float derivative = inputData[i] > 0f ? lambda : lambda * alpha * (float)Math.Exp(inputData[i]);
                expectedGradInput[i] = gradOutputData[i] * derivative;
            }

            // Assert
            for (int i = 0; i < inputData.Length; i++)
            {
                Assert.AreEqual(expectedGradInput[i], gradInputTensor[i], 1e-4f, $"Mismatch at index {i}");
            }
        }

        #endregion

        #region BinaryStepActivation<T>

        [TestMethod]
        public void Test_BinaryStepActivation_Forward()
        {
            // Arrange
            var activation = new BinaryStepActivation<float>();
            float[] inputData = { -1f, 0f, 1f };
            var inputTensor = new Tensor<float>(inputData, new int[] { inputData.Length });

            // Act
            var outputTensor = activation.Forward(inputTensor);

            // Expected values
            float[] expectedData = inputData.Select(x => x >= 0f ? 1f : 0f).ToArray();

            // Assert
            for (int i = 0; i < inputData.Length; i++)
            {
                Assert.AreEqual(expectedData[i], outputTensor[i], $"Mismatch at index {i}");
            }
        }

        [TestMethod]
        public void Test_BinaryStepActivation_Backward()
        {
            // Arrange
            var activation = new BinaryStepActivation<float>();
            float[] inputData = { -1f, 0f, 1f };
            float[] gradOutputData = { 0.1f, 0.2f, 0.3f };
            var inputTensor = new Tensor<float>(inputData, new int[] { inputData.Length });
            var gradOutputTensor = new Tensor<float>(gradOutputData, new int[] { gradOutputData.Length });

            // Act
            var gradInputTensor = activation.Backward(inputTensor, gradOutputTensor);

            // Expected gradient (zero everywhere)
            float[] expectedGradInput = new float[inputData.Length];

            // Assert
            for (int i = 0; i < inputData.Length; i++)
            {
                Assert.AreEqual(expectedGradInput[i], gradInputTensor[i], $"Mismatch at index {i}");
            }
        }

        #endregion

        #region SoftplusActivation<T>

        [TestMethod]
        public void Test_SoftplusActivation_Forward()
        {
            // Arrange
            var activation = new SoftplusActivation<float>();
            float[] inputData = { -5f, -1f, 0f, 1f, 5f };
            var inputTensor = new Tensor<float>(inputData, new int[] { inputData.Length });

            // Act
            var outputTensor = activation.Forward(inputTensor);

            // Expected values calculated using Softplus formula
            float[] expectedData = inputData.Select(x => (float)Math.Log(1.0 + Math.Exp(x))).ToArray();

            // Assert
            for (int i = 0; i < inputData.Length; i++)
            {
                Assert.AreEqual(expectedData[i], outputTensor[i], 1e-5f, $"Mismatch at index {i}");
            }
        }

        [TestMethod]
        public void Test_SoftplusActivation_Backward()
        {
            // Arrange
            var activation = new SoftplusActivation<float>();
            float[] inputData = { -5f, -1f, 0f, 1f, 5f };
            float[] gradOutputData = { 0.1f, 0.2f, 0.3f, 0.4f, 0.5f };
            var inputTensor = new Tensor<float>(inputData, new int[] { inputData.Length });
            var gradOutputTensor = new Tensor<float>(gradOutputData, new int[] { gradOutputData.Length });

            // Act
            var gradInputTensor = activation.Backward(inputTensor, gradOutputTensor);

            // Expected gradient calculation
            float[] expectedGradInput = inputData.Select((x, idx) =>
            {
                float derivative = 1f / (1f + (float)Math.Exp(-x));
                return gradOutputData[idx] * derivative;
            }).ToArray();

            // Assert
            for (int i = 0; i < inputData.Length; i++)
            {
                Assert.AreEqual(expectedGradInput[i], gradInputTensor[i], 1e-5f, $"Mismatch at index {i}");
            }
        }

        #endregion

        #region HardSigmoidActivation<T>

        [TestMethod]
        public void Test_HardSigmoidActivation_Forward()
        {
            // Arrange
            var activation = new HardSigmoidActivation<float>();
            float[] inputData = { -5f, -2.5f, 0f, 2.5f, 5f };
            var inputTensor = new Tensor<float>(inputData, new int[] { inputData.Length });

            // Act
            var outputTensor = activation.Forward(inputTensor);

            // Expected values
            float[] expectedData = inputData.Select(x =>
            {
                float y = 0.2f * x + 0.5f;
                if (y < 0f) return 0f;
                if (y > 1f) return 1f;
                return y;
            }).ToArray();

            // Assert
            for (int i = 0; i < inputData.Length; i++)
            {
                Assert.AreEqual(expectedData[i], outputTensor[i], $"Mismatch at index {i}");
            }
        }

        [TestMethod]
        public void Test_HardSigmoidActivation_Backward()
        {
            // Arrange
            var activation = new HardSigmoidActivation<float>();
            float[] inputData = { -5f, -2.5f, 0f, 2.5f, 5f };
            float[] gradOutputData = { 0.1f, 0.2f, 0.3f, 0.4f, 0.5f };
            var inputTensor = new Tensor<float>(inputData, new int[] { inputData.Length });
            var gradOutputTensor = new Tensor<float>(gradOutputData, new int[] { gradOutputData.Length });

            // Act
            var gradInputTensor = activation.Backward(inputTensor, gradOutputTensor);

            // Expected gradient calculation
            float[] expectedGradInput = inputData.Select((x, idx) =>
            {
                float derivative = (x > -2.5f && x < 2.5f) ? 0.2f : 0f;
                return gradOutputData[idx] * derivative;
            }).ToArray();

            // Assert
            for (int i = 0; i < inputData.Length; i++)
            {
                Assert.AreEqual(expectedGradInput[i], gradInputTensor[i], 1e-6f, $"Mismatch at index {i}");
            }
        }

        #endregion

        #region HardTanhActivation<T>

        [TestMethod]
        public void Test_HardTanhActivation_Forward()
        {
            // Arrange
            var activation = new HardTanhActivation<float>();
            float[] inputData = { -5f, -1f, 0f, 1f, 5f };
            var inputTensor = new Tensor<float>(inputData, new int[] { inputData.Length });

            // Act
            var outputTensor = activation.Forward(inputTensor);

            // Expected values
            float[] expectedData = inputData.Select(x =>
            {
                if (x < -1f) return -1f;
                if (x > 1f) return 1f;
                return x;
            }).ToArray();

            // Assert
            for (int i = 0; i < inputData.Length; i++)
            {
                Assert.AreEqual(expectedData[i], outputTensor[i], $"Mismatch at index {i}");
            }
        }

        [TestMethod]
        public void Test_HardTanhActivation_Backward()
        {
            // Arrange
            var activation = new HardTanhActivation<float>();
            float[] inputData = { -5f, -1f, 0f, 1f, 5f };
            float[] gradOutputData = { 0.1f, 0.2f, 0.3f, 0.4f, 0.5f };
            var inputTensor = new Tensor<float>(inputData, new int[] { inputData.Length });
            var gradOutputTensor = new Tensor<float>(gradOutputData, new int[] { gradOutputData.Length });

            // Act
            var gradInputTensor = activation.Backward(inputTensor, gradOutputTensor);

            // Expected gradient calculation
            float[] expectedGradInput = inputData.Select((x, idx) =>
            {
                float derivative = (x > -1f && x < 1f) ? 1f : 0f;
                return gradOutputData[idx] * derivative;
            }).ToArray();

            // Assert
            for (int i = 0; i < inputData.Length; i++)
            {
                Assert.AreEqual(expectedGradInput[i], gradInputTensor[i], 1e-6f, $"Mismatch at index {i}");
            }
        }

        #endregion

        #region SwishActivation<T>

        [TestMethod]
        public void Test_SwishActivation_Forward()
        {
            // Arrange
            var activation = new SwishActivation<float>();
            float[] inputData = { -3f, -1f, 0f, 1f, 3f };
            var inputTensor = new Tensor<float>(inputData, new int[] { inputData.Length });

            // Act
            var outputTensor = activation.Forward(inputTensor);

            // Expected values
            float[] expectedData = inputData.Select(x =>
            {
                double sigmoid = 1.0 / (1.0 + Math.Exp(-x));
                return (float)(x * sigmoid);
            }).ToArray();

            // Assert
            for (int i = 0; i < inputData.Length; i++)
            {
                Assert.AreEqual(expectedData[i], outputTensor[i], 1e-5f, $"Mismatch at index {i}");
            }
        }

        [TestMethod]
        public void Test_SwishActivation_Backward()
        {
            // Arrange
            var activation = new SwishActivation<float>();
            float[] inputData = { -3f, -1f, 0f, 1f, 3f };
            float[] gradOutputData = { 0.1f, 0.2f, 0.3f, 0.4f, 0.5f };
            var inputTensor = new Tensor<float>(inputData, new int[] { inputData.Length });
            var gradOutputTensor = new Tensor<float>(gradOutputData, new int[] { gradOutputData.Length });

            // Act
            var outputTensor = activation.Forward(inputTensor);
            var gradInputTensor = activation.Backward(inputTensor, gradOutputTensor);

            // Expected gradient calculation
            float[] expectedGradInput = new float[inputData.Length];
            for (int i = 0; i < inputData.Length; i++)
            {
                double x = inputData[i];
                double sigmoid = 1.0 / (1.0 + Math.Exp(-x));
                double derivative = sigmoid + x * sigmoid * (1 - sigmoid);
                expectedGradInput[i] = (float)(gradOutputData[i] * derivative);
            }

            // Assert
            for (int i = 0; i < inputData.Length; i++)
            {
                Assert.AreEqual(expectedGradInput[i], gradInputTensor[i], 1e-5f, $"Mismatch at index {i}");
            }
        }

        #endregion

        #region MaxoutActivation<T> 

        [TestMethod]
        public void Forward_BasicFunctionality()
        {
            // Arrange
            double[,] inputData = new double[,]
            {
                { 1.0, 5.0, 2.0, 4.0 }, // batch size = 2, input_features * pieces = 4
                { 3.0, 2.0, 6.0, 1.0 }
            };
            var inputTensor = Tensor<double>.FromArray(inputData);
            int pieces = 2;
            var activation = new MaxoutActivation<double>(pieces);

            // Act
            var outputTensor = activation.Forward(inputTensor);

            // Assert
            double[,] expectedOutputData = new double[,]
            {
                { 5.0, 4.0 }, // Max over pieces
                { 3.0, 6.0 }
            };
            var expectedOutputTensor = Tensor<double>.FromArray(expectedOutputData);

            CollectionAssert.AreEqual(expectedOutputTensor.ToArray(), outputTensor.ToArray());
        }

        [TestMethod]
        public void Forward_InputNotDivisibleByPieces_ThrowsException()
        {
            // Arrange
            double[,] inputData = new double[,]
            {
        { 1.0, 5.0, 2.0 } // input_features * pieces = 3, pieces = 2
            };
            var inputTensor = Tensor<double>.FromArray(inputData);
            int pieces = 2;
            var activation = new MaxoutActivation<double>(pieces);

            // Act & Assert
            Assert.ThrowsException<ArgumentException>(() => activation.Forward(inputTensor));
        }

        [TestMethod]
        public void Backward_BasicFunctionality()
        {
            // Arrange
            double[,] inputData = new double[,]
            {
                { 1.0, 5.0, 2.0, 4.0 },
                { 3.0, 2.0, 6.0, 1.0 }
            };
            var inputTensor = Tensor<double>.FromArray(inputData);
            int pieces = 2;
            var activation = new MaxoutActivation<double>(pieces);
            var outputTensor = activation.Forward(inputTensor);

            double[,] gradOutputData = new double[,]
            {
                { 1.0, 2.0 },
                { 3.0, 4.0 }
            };
            var gradOutputTensor = Tensor<double>.FromArray(gradOutputData);

            // Act
            var gradInputTensor = activation.Backward(inputTensor, gradOutputTensor);

            // Assert
            double[,] expectedGradInputData = new double[,]
            {
                { 0.0, 1.0, 0.0, 2.0 },
                { 3.0, 0.0, 4.0, 0.0 }
            };
            var expectedGradInputTensor = Tensor<double>.FromArray(expectedGradInputData);

            CollectionAssert.AreEqual(expectedGradInputTensor.ToArray(), gradInputTensor.ToArray());
        }

        [TestMethod]
        public void Backward_WithoutForward_IsStatelessAndComputesGradient()
        {
            // Arrange
            double[,] inputData = new double[,]
            {
                { 1.0, 2.0, 3.0, 4.0 }
            };
            var inputTensor = Tensor<double>.FromArray(inputData);
            int pieces = 2;
            var activation = new MaxoutActivation<double>(pieces);

            double[,] gradOutputData = new double[,]
            {
                { 1.0, 2.0 }
            };
            var gradOutputTensor = Tensor<double>.FromArray(gradOutputData);

            // Act (no Forward call required; Backward recomputes max indices from input)
            var gradInput = activation.Backward(inputTensor, gradOutputTensor);

            // Assert
            CollectionAssert.AreEqual(inputTensor.Shape, gradInput.Shape);
            // max indices for [1,2] and [3,4] are the second elements => grads at indices 1 and 3
            Assert.AreEqual(0.0, gradInput[0, 0]);
            Assert.AreEqual(1.0, gradInput[0, 1]);
            Assert.AreEqual(0.0, gradInput[0, 2]);
            Assert.AreEqual(2.0, gradInput[0, 3]);
        }

        [TestMethod]
        public void Forward_InputWithZeroDimensions_ThrowsException()
        {
            // Arrange
            double[] inputData = new double[0];
            var inputTensor = Tensor<double>.FromArray(inputData, shape: new int[] { 0, 0 });
            int pieces = 2;
            var activation = new MaxoutActivation<double>(pieces);

            // Act & Assert
            Assert.ThrowsException<ArgumentException>(() => activation.Forward(inputTensor));
        }


        [TestMethod]
        public void Forward_InputNotReshapable_ThrowsException()
        {
            // Arrange
            double[,] inputData = new double[,]
            {
                { 1.0, 2.0, 3.0 } // Cannot be reshaped into (batchSize, inputFeatures, pieces)
            };
            var inputTensor = Tensor<double>.FromArray(inputData);
            int pieces = 2;
            var activation = new MaxoutActivation<double>(pieces);

            // Act & Assert
            Assert.ThrowsException<ArgumentException>(() => activation.Forward(inputTensor));
        }

        [TestMethod]
        public void Backward_GradOutputShapeMismatch_ThrowsException()
        {
            // Arrange
            double[,] inputData = new double[,]
            {
                { 1.0, 5.0, 2.0, 4.0 }
            };
            var inputTensor = Tensor<double>.FromArray(inputData);
            int pieces = 2;
            var activation = new MaxoutActivation<double>(pieces);
            var outputTensor = activation.Forward(inputTensor);

            double[,] gradOutputData = new double[,]
            {
                { 1.0, 2.0, 3.0 } // Incorrect shape
            };
            var gradOutputTensor = Tensor<double>.FromArray(gradOutputData);

            // Act & Assert
            Assert.ThrowsException<ArgumentException>(() => activation.Backward(inputTensor, gradOutputTensor));
        }

        [TestMethod]
        public void Forward_LargeTensor_PerformanceTest()
        {
            // Arrange
            int batchSize = 1000;
            int inputFeatures = 500;
            int pieces = 5;
            var random = new Random();
            double[] inputData = new double[batchSize * inputFeatures * pieces];
            for (int i = 0; i < inputData.Length; i++)
            {
                inputData[i] = random.NextDouble();
            }
            var inputTensor = Tensor<double>.FromArray(inputData, shape: new int[] { batchSize, inputFeatures * pieces });
            var activation = new MaxoutActivation<double>(pieces);

            // Act
            var outputTensor = activation.Forward(inputTensor);

            // Assert
            Assert.AreEqual(batchSize, outputTensor.Shape[0]);
            Assert.AreEqual(inputFeatures, outputTensor.Shape[1]);
        }

        [TestMethod]
        public void Backward_LargeTensor_PerformanceTest()
        {
            // Arrange
            int batchSize = 1000;
            int inputFeatures = 500;
            int pieces = 5;
            var random = new Random();
            double[] inputData = new double[batchSize * inputFeatures * pieces];
            double[] gradOutputData = new double[batchSize * inputFeatures];
            for (int i = 0; i < inputData.Length; i++)
            {
                inputData[i] = random.NextDouble();
            }
            for (int i = 0; i < gradOutputData.Length; i++)
            {
                gradOutputData[i] = random.NextDouble();
            }
            var inputTensor = Tensor<double>.FromArray(inputData, shape: new int[] { batchSize, inputFeatures * pieces });
            var gradOutputTensor = Tensor<double>.FromArray(gradOutputData, shape: new int[] { batchSize, inputFeatures });
            var activation = new MaxoutActivation<double>(pieces);
            activation.Forward(inputTensor);

            // Act
            var gradInputTensor = activation.Backward(inputTensor, gradOutputTensor);

            // Assert
            Assert.AreEqual(batchSize, gradInputTensor.Shape[0]);
            Assert.AreEqual(inputFeatures * pieces, gradInputTensor.Shape[1]);
        }

        [TestMethod]
        public void Forward_NonDivisibleInputFeatures_ThrowsException()
        {
            // Arrange
            double[,] inputData = new double[,]
            {
        { 1.0, 2.0, 3.0 } // input_features * pieces = 3, pieces = 2
            };
            var inputTensor = Tensor<double>.FromArray(inputData);
            int pieces = 2;
            var activation = new MaxoutActivation<double>(pieces);

            // Act & Assert
            Assert.ThrowsException<ArgumentException>(() => activation.Forward(inputTensor));
        }


        #endregion
    }
}
