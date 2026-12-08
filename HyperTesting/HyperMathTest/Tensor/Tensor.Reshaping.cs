using HyperMath.src.Core.Tensor;
using System;
using System.Collections.Generic;
using System.Linq;
using System.Text;
using System.Threading.Tasks;

namespace HyperTesting.HyperMathTest.Tensor
{
    [TestClass]
    public class TensorReshapingTest
    {
        [TestMethod]
        public void Test_Reshape()
        {
            // Arrange
            float[] data = new float[6] { 1, 2, 3, 4, 5, 6 };
            Tensor<float> tensor = new Tensor<float>(data, new int[] { 2, 3 });

            // Act
            Tensor<float> reshapedTensor = tensor.Reshape(3, 2);

            // Assert
            CollectionAssert.AreEqual(new int[] { 3, 2 }, reshapedTensor.Shape);
            CollectionAssert.AreEqual(tensor.Data, reshapedTensor.Data);

            // Verify the elements are in the correct order
            float[,] expectedData = { { 1, 2 }, { 3, 4 }, { 5, 6 } };
            for (int i = 0; i < 3; i++)
            {
                for (int j = 0; j < 2; j++)
                {
                    Assert.AreEqual(expectedData[i, j], reshapedTensor[i, j]);
                }
            }
        }

        [TestMethod]
        public void Test_Reshape_WithNegativeOne()
        {
            // Arrange
            float[] data = new float[8];
            Tensor<float> tensor = new Tensor<float>(data, new int[] { 2, 4 });

            // Act
            Tensor<float> reshapedTensor = tensor.Reshape(-1, 2);

            // Assert
            CollectionAssert.AreEqual(new int[] { 4, 2 }, reshapedTensor.Shape);
        }

        [TestMethod]
        [ExpectedException(typeof(ArgumentException))]
        public void Test_Reshape_InvalidTotalSize()
        {
            // Arrange
            float[] data = new float[6];
            Tensor<float> tensor = new Tensor<float>(data, new int[] { 2, 3 });

            // Act
            tensor.Reshape(4, 2); // Total size 8 does not match original total size 6

            // Assert is handled by ExpectedException
        }

        [TestMethod]
        public void Test_Transpose()
        {
            // Arrange
            float[] data = new float[6] { 1, 2, 3, 4, 5, 6 };
            Tensor<float> tensor = new Tensor<float>(data, new int[] { 2, 3 });

            // Act
            Tensor<float> transposedTensor = tensor.Transpose(0, 1);

            // Assert
            CollectionAssert.AreEqual(new int[] { 3, 2 }, transposedTensor.Shape);

            // Verify elements
            float[,] expectedData = { { 1, 4 }, { 2, 5 }, { 3, 6 } };
            for (int i = 0; i < transposedTensor.Shape[0]; i++)
            {
                for (int j = 0; j < transposedTensor.Shape[1]; j++)
                {
                    Assert.AreEqual(expectedData[i, j], transposedTensor[i, j]);
                }
            }
        }

        [TestMethod]
        public void Test_ExpandDims()
        {
            // Arrange
            float[] data = new float[6];
            Tensor<float> tensor = new Tensor<float>(data, new int[] { 2, 3 });

            // Act
            Tensor<float> expandedTensor = tensor.ExpandDims(1);

            // Assert
            CollectionAssert.AreEqual(new int[] { 2, 1, 3 }, expandedTensor.Shape);
            CollectionAssert.AreEqual(tensor.Data, expandedTensor.Data);
        }

        [TestMethod]
        public void TestSqueeze()
        {
            var data = Enumerable.Range(0, 6).Select(i => (float)i).ToArray();
            var tensor = new Tensor<float>(
                data,
                new int[] { 1, 2, 3 },
                new int[] { 6, 3, 1 },
                totalSize: 6,
                isRowMajor: true,
                disposed: false,
                offset: 0);

            var squeezed = tensor.Squeeze(axis: 0);

            // Assert rank
            Assert.AreEqual(2, squeezed.Rank);

            // Use CollectionAssert.AreEqual for arrays
            CollectionAssert.AreEqual(new int[] { 2, 3 }, squeezed.Shape);

            // Offset should remain the same
            Assert.AreEqual(0, squeezed.Offset);

            // Assert strides
            CollectionAssert.AreEqual(new int[] { 3, 1 }, squeezed.Strides);

            // Check that accessing elements gives the correct results
            Assert.AreEqual(tensor[0, 1, 2], squeezed[1, 2]);
        }

        [TestMethod]
        public void Test_Squeeze_AllAxes()
        {
            // Arrange
            float[] data = { 42 };
            Tensor<float> tensor = new Tensor<float>(data, new int[] { 1, 1, 1 });

            // Act
            Tensor<float> squeezedTensor = tensor.Squeeze();

            // Assert
            CollectionAssert.AreEqual(new int[0], squeezedTensor.Shape);
            Assert.AreEqual(42, squeezedTensor.ScalarValue);
        }

        [TestMethod]
        public void Test_Squeeze_SpecificAxis()
        {
            // Arrange
            float[] data = new float[6];
            Tensor<float> tensor = new Tensor<float>(data, new int[] { 1, 2, 3 });

            // Act
            Tensor<float> squeezedTensor = tensor.Squeeze(0);

            // Assert
            CollectionAssert.AreEqual(new int[] { 2, 3 }, squeezedTensor.Shape);
        }

        [TestMethod]
        [ExpectedException(typeof(InvalidOperationException))]
        public void Test_Squeeze_NonSingletonDimension()
        {
            // Arrange
            float[] data = new float[6];
            Tensor<float> tensor = new Tensor<float>(data, new int[] { 2, 3 });

            // Act
            tensor.Squeeze(0); // Cannot squeeze dimension of size 2

            // Assert is handled by ExpectedException
        }

        [TestMethod]
        public void Test_Permute()
        {
            // Arrange
            float[] data = new float[24];
            for (int i = 0; i < 24; i++) data[i] = i + 1;
            Tensor<float> tensor = new Tensor<float>(data, new int[] { 2, 3, 4 });

            // Act
            Tensor<float> permutedTensor = tensor.Permute(2, 0, 1);

            // Assert
            CollectionAssert.AreEqual(new int[] { 4, 2, 3 }, permutedTensor.Shape);

            // Verify elements
            for (int i = 0; i < permutedTensor.Shape[0]; i++)
            {
                for (int j = 0; j < permutedTensor.Shape[1]; j++)
                {
                    for (int k = 0; k < permutedTensor.Shape[2]; k++)
                    {
                        Assert.AreEqual(tensor[j, k, i], permutedTensor[i, j, k]);
                    }
                }
            }
        }

        [TestMethod]
        public void Test_Flatten()
        {
            // Arrange
            float[] data = new float[6];
            for (int i = 0; i < 6; i++) data[i] = i + 1;
            Tensor<float> tensor = new Tensor<float>(data, new int[] { 2, 3 });

            // Act
            Tensor<float> flattenedTensor = tensor.Flatten();

            // Assert
            CollectionAssert.AreEqual(new int[] { 6 }, flattenedTensor.Shape);
            CollectionAssert.AreEqual(data, flattenedTensor.Data);
        }

        [TestMethod]
        public void Test_Transpose_NonContiguous()
        {
            // Arrange
            // Create a tensor with non-standard strides
            float[] data = new float[6];
            for (int i = 0; i < 6; i++) data[i] = i + 1;
            int[] shape = { 2, 3 };
            int[] strides = { 3, 1 }; // Row-major strides

            Tensor<float> tensor = new Tensor<float>(data, shape, strides);

            // Act
            Tensor<float> transposedTensor = tensor.Transpose(0, 1);

            // Assert
            CollectionAssert.AreEqual(new int[] { 3, 2 }, transposedTensor.Shape);

            // Verify elements
            float[,] expectedData = { { 1, 4 }, { 2, 5 }, { 3, 6 } };
            for (int i = 0; i < transposedTensor.Shape[0]; i++)
            {
                for (int j = 0; j < transposedTensor.Shape[1]; j++)
                {
                    Assert.AreEqual(expectedData[i, j], transposedTensor[i, j]);
                }
            }
        }
    }
}
