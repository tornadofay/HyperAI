using HyperMath.src.Core.Tensor;

namespace HyperTesting.HyperMathTest.Tensor
{
    [TestClass]
    public class TensorBroadcastingTest
    {
        [TestMethod]
        public void Test_BroadcastTo_LargerShape()
        {
            // Arrange
            float[] data = { 1.0f, 2.0f };
            int[] originalShape = { 2 };
            Tensor<float> tensor = new Tensor<float>(data, originalShape);

            int[] targetShape = { 3, 2 };

            // Act
            Tensor<float> broadcastedTensor = tensor.BroadcastTo(targetShape);

            // Assert
            CollectionAssert.AreEqual(targetShape, broadcastedTensor.Shape);

            float[,] expectedData = {
                { 1.0f, 2.0f },
                { 1.0f, 2.0f },
                { 1.0f, 2.0f }
            };

            for (int i = 0; i < targetShape[0]; i++)
            {
                for (int j = 0; j < targetShape[1]; j++)
                {
                    Assert.AreEqual(expectedData[i, j], broadcastedTensor[i, j], 1e-6);
                }
            }
        }

        [TestMethod]
        public void Test_BroadcastTo_ExpandDimensions()
        {
            // Arrange
            float[] data = { 7.0f };
            int[] originalShape = { 1 };
            Tensor<float> tensor = new Tensor<float>(data, originalShape);

            int[] targetShape = { 4, 5 };

            // Act
            Tensor<float> broadcastedTensor = tensor.BroadcastTo(targetShape);

            // Assert
            CollectionAssert.AreEqual(targetShape, broadcastedTensor.Shape);

            for (int i = 0; i < targetShape[0]; i++)
            {
                for (int j = 0; j < targetShape[1]; j++)
                {
                    Assert.AreEqual(7.0f, broadcastedTensor[i, j], 1e-6);
                }
            }
        }

        [TestMethod]
        public void Test_BroadcastTo_InvalidBroadcast()
        {
            // Arrange
            float[] data = { 1.0f, 2.0f };
            int[] originalShape = { 2 };
            Tensor<float> tensor = new Tensor<float>(data, originalShape);

            int[] targetShape = { 3, 3 }; // Incompatible shape

            // Act & Assert
            Assert.ThrowsException<Tensor<float>.BroadcastException>(() =>
            {
                tensor.BroadcastTo(targetShape);
            });
        }

        [TestMethod]
        public void Test_BroadcastTo_SameShape()
        {
            // Arrange
            float[] data = { 3.0f, 4.0f };
            int[] shape = { 2 };
            Tensor<float> tensor = new Tensor<float>(data, shape);

            // Act
            Tensor<float> broadcastedTensor = tensor.BroadcastTo(shape);

            // Assert
            CollectionAssert.AreEqual(shape, broadcastedTensor.Shape);

            for (int i = 0; i < shape[0]; i++)
            {
                Assert.AreEqual(tensor[i], broadcastedTensor[i], 1e-6);
            }
        }

        [TestMethod]
        public void Test_BroadcastTo_HigherRankTensor()
        {
            // Arrange
            float[] data = new float[2 * 1];
            data[0] = 5.0f;
            data[1] = 10.0f;
            int[] originalShape = { 2, 1 };
            Tensor<float> tensor = new Tensor<float>(data, originalShape);

            int[] targetShape = { 2, 3 };

            // Act
            Tensor<float> broadcastedTensor = tensor.BroadcastTo(targetShape);

            // Assert
            CollectionAssert.AreEqual(targetShape, broadcastedTensor.Shape);

            float[,] expectedData = {
                { 5.0f, 5.0f, 5.0f },
                { 10.0f, 10.0f, 10.0f }
            };

            for (int i = 0; i < targetShape[0]; i++)
            {
                for (int j = 0; j < targetShape[1]; j++)
                {
                    Assert.AreEqual(expectedData[i, j], broadcastedTensor[i, j], 1e-6);
                }
            }
        }

        [TestMethod]
        public void Test_BroadcastTo_WithScalar()
        {
            // Arrange
            float[] data = { 42.0f };
            int[] originalShape = { 1 };
            Tensor<float> tensor = new Tensor<float>(data, originalShape);

            int[] targetShape = { 2, 2, 2 };

            // Act
            Tensor<float> broadcastedTensor = tensor.BroadcastTo(targetShape);

            // Assert
            CollectionAssert.AreEqual(targetShape, broadcastedTensor.Shape);

            foreach (var value in broadcastedTensor)
            {
                Assert.AreEqual(42.0f, value, 1e-6);
            }
        }

        [TestMethod]
        public void Test_BroadcastCache()
        {
            // Arrange
            float[] dataA = { 1.0f, 2.0f };
            float[] dataB = { 3.0f };
            Tensor<float> tensorA = new Tensor<float>(dataA, new int[] { 2 });
            Tensor<float> tensorB = new Tensor<float>(dataB, new int[] { 1 });

            // Act
            // First operation should add to cache
            Tensor<float> result1 = tensorA.Add(tensorB);

            // Second operation should use cached broadcast info
            Tensor<float> result2 = tensorA.Add(tensorB);

            // Assert
            float[] expected = { 4.0f, 5.0f };
            for (int i = 0; i < expected.Length; i++)
            {
                Assert.AreEqual(expected[i], result1[i], 1e-6);
                Assert.AreEqual(expected[i], result2[i], 1e-6);
            }
        }

        //[TestMethod]
        public void Test_BroadcastStrides_Indirectly()
        {
            // Arrange
            float[] data = { 1.0f, 2.0f };
            int[] originalShape = { 2 };
            Tensor<float> tensor = new Tensor<float>(data, originalShape);

            int[] targetShape = { 2, 2 };

            // Act
            Tensor<float> broadcastedTensor = tensor.BroadcastTo(targetShape);

            // Perform an operation that depends on strides
            // For instance, flatten the tensor and verify the order of elements
            float[] expectedFlattenedData = { 1.0f, 2.0f, 1.0f, 2.0f };
            float[] actualFlattenedData = broadcastedTensor.ToArray(); // Assuming ToArray() method exists

            // Assert
            CollectionAssert.AreEqual(expectedFlattenedData, actualFlattenedData, $"Flattened data does not match expected values.");
        }

        [TestMethod]
        public void Test_BroadcastTo_NullShape()
        {
            // Arrange
            float[] data = { 1.0f };
            int[] originalShape = { 1 };
            Tensor<float> tensor = new Tensor<float>(data, originalShape);

            // Act & Assert
            Assert.ThrowsException<ArgumentNullException>(() =>
            {
                tensor.BroadcastTo(null);
            });
        }
    }
}
