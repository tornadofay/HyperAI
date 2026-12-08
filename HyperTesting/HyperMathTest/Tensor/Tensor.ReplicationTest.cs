using HyperMath.src.Core.Tensor;
using System;
using System.Collections.Generic;
using System.Linq;
using System.Text;
using System.Threading.Tasks;

namespace HyperTesting.HyperMathTest.Tensor
{
    [TestClass]
    public class TensorReplicationTest
    {
        [TestMethod]
        public void Test_Repeat()
        {
            // Arrange
            float[] data = { 1.0f, 2.0f };
            int[] shape = { 2 };
            Tensor<float> tensor = new Tensor<float>(data, shape);

            // Act
            Tensor<float> repeatedTensor = tensor.Repeat(3, axis: 0);

            // Assert
            int[] expectedShape = { 6 }; // 2 * 3
            CollectionAssert.AreEqual(expectedShape, repeatedTensor.Shape);

            float[] expectedData = { 1.0f, 2.0f, 1.0f, 2.0f, 1.0f, 2.0f };
            CollectionAssert.AreEqual(expectedData, repeatedTensor.ToArray());
        }

        [TestMethod]
        public void Test_Repeat_Multidimensional()
        {
            // Arrange
            float[] data = { 1, 2, 3, 4, 5, 6 };
            int[] shape = { 2, 3 };
            Tensor<float> tensor = new Tensor<float>(data, shape);

            // Act
            Tensor<float> repeatedTensor = tensor.Repeat(2, axis: 1);

            // Assert
            int[] expectedShape = { 2, 6 }; // Repeat along axis 1
            CollectionAssert.AreEqual(expectedShape, repeatedTensor.Shape);

            float[,] expectedData = {
                { 1, 2, 3, 1, 2, 3 },
                { 4, 5, 6, 4, 5, 6 }
            };

            for (int i = 0; i < expectedShape[0]; i++)
            {
                for (int j = 0; j < expectedShape[1]; j++)
                {
                    Assert.AreEqual(expectedData[i, j], repeatedTensor[i, j]);
                }
            }
        }

        [TestMethod]
        public void Test_Repeat_NegativeAxis()
        {
            // Arrange
            float[] data = { 1.0f, 2.0f, 3.0f };
            int[] shape = { 3 };
            Tensor<float> tensor = new Tensor<float>(data, shape);

            // Act
            Tensor<float> repeatedTensor = tensor.Repeat(2, axis: -1); // axis -1 refers to the last axis

            // Assert
            int[] expectedShape = { 6 };
            CollectionAssert.AreEqual(expectedShape, repeatedTensor.Shape);

            float[] expectedData = { 1.0f, 2.0f, 3.0f, 1.0f, 2.0f, 3.0f };
            CollectionAssert.AreEqual(expectedData, repeatedTensor.ToArray());
        }

        [TestMethod]
        [ExpectedException(typeof(ArgumentOutOfRangeException))]
        public void Test_Repeat_InvalidAxis()
        {
            // Arrange
            float[] data = { 1.0f, 2.0f, 3.0f };
            int[] shape = { 3 };
            Tensor<float> tensor = new Tensor<float>(data, shape);

            // Act
            tensor.Repeat(2, axis: 2); // Invalid axis (out of bounds)

            // Assert is handled by ExpectedException
        }

        [TestMethod]
        [ExpectedException(typeof(ArgumentException))]
        public void Test_Repeat_InvalidRepeats()
        {
            // Arrange
            float[] data = { 1.0f, 2.0f };
            int[] shape = { 2 };
            Tensor<float> tensor = new Tensor<float>(data, shape);

            // Act
            tensor.Repeat(0, axis: 0); // Invalid repeats (must be > 0)

            // Assert is handled by ExpectedException
        }

        [TestMethod]
        public void Test_Copy()
        {
            // Arrange
            float[] data = Enumerable.Range(1, 6).Select(i => (float)i).ToArray();
            int[] shape = { 2, 3 };
            Tensor<float> tensor = new Tensor<float>(data, shape);

            // Act
            Tensor<float> copiedTensor = tensor.Copy();

            // Assert
            Assert.IsFalse(ReferenceEquals(tensor, copiedTensor));
            Assert.IsFalse(ReferenceEquals(tensor.Data, copiedTensor.Data));
            CollectionAssert.AreEqual(tensor.Shape, copiedTensor.Shape);
            CollectionAssert.AreEqual(tensor.Strides, copiedTensor.Strides);
            CollectionAssert.AreEqual(tensor.ToArray(), copiedTensor.ToArray());
        }

        [TestMethod]
        public void Test_Clone()
        {
            // Arrange
            float[] data = Enumerable.Range(1, 6).Select(i => (float)i).ToArray();
            int[] shape = { 2, 3 };
            Tensor<float> tensor = new Tensor<float>(data, shape);

            // Act
            Tensor<float> clonedTensor = (Tensor<float>)tensor.Clone();

            // Assert
            Assert.IsFalse(ReferenceEquals(tensor, clonedTensor));
            Assert.IsFalse(ReferenceEquals(tensor.Data, clonedTensor.Data));
            CollectionAssert.AreEqual(tensor.Shape, clonedTensor.Shape);
            CollectionAssert.AreEqual(tensor.Strides, clonedTensor.Strides);
            CollectionAssert.AreEqual(tensor.ToArray(), clonedTensor.ToArray());
        }

        [TestMethod]
        public void Test_Equals_True()
        {
            // Arrange
            float[] data1 = { 1f, 2f, 3f };
            float[] data2 = { 1f, 2f, 3f };
            int[] shape = { 3 };
            Tensor<float> tensor1 = new Tensor<float>(data1, shape);
            Tensor<float> tensor2 = new Tensor<float>(data2, shape);

            // Act
            bool areEqual = tensor1.Equals(tensor2);

            // Assert
            Assert.IsTrue(areEqual);
        }

        [TestMethod]
        public void Test_Equals_False_DifferentData()
        {
            // Arrange
            float[] data1 = { 1f, 2f, 3f };
            float[] data2 = { 1f, 2f, 4f };
            int[] shape = { 3 };
            Tensor<float> tensor1 = new Tensor<float>(data1, shape);
            Tensor<float> tensor2 = new Tensor<float>(data2, shape);

            // Act
            bool areEqual = tensor1.Equals(tensor2);

            // Assert
            Assert.IsFalse(areEqual);
        }

        [TestMethod]
        public void Test_Equals_False_DifferentShape()
        {
            // Arrange
            float[] data = { 1f, 2f, 3f };
            Tensor<float> tensor1 = new Tensor<float>(data, new int[] { 3 });
            Tensor<float> tensor2 = new Tensor<float>(data, new int[] { 1, 3 });

            // Act
            bool areEqual = tensor1.Equals(tensor2);

            // Assert
            Assert.IsFalse(areEqual);
        }

        [TestMethod]
        public void Test_Equals_SameReference()
        {
            // Arrange
            float[] data = { 1f, 2f, 3f };
            int[] shape = { 3 };
            Tensor<float> tensor = new Tensor<float>(data, shape);

            // Act
            bool areEqual = tensor.Equals(tensor);

            // Assert
            Assert.IsTrue(areEqual);
        }

        [TestMethod]
        public void Test_Equals_Null()
        {
            // Arrange
            float[] data = { 1f, 2f, 3f };
            int[] shape = { 3 };
            Tensor<float> tensor = new Tensor<float>(data, shape);

            // Act
            bool areEqual = tensor.Equals(null);

            // Assert
            Assert.IsFalse(areEqual);
        }

        [TestMethod]
        [ExpectedException(typeof(ArgumentException))]
        public void Test_Repeat_NegativeRepeats()
        {
            // Arrange
            float[] data = { 1.0f, 2.0f };
            int[] shape = { 2 };
            Tensor<float> tensor = new Tensor<float>(data, shape);

            // Act
            tensor.Repeat(-1, axis: 0); // Invalid repeats (must be > 0)

            // Assert is handled by ExpectedException
        }
    }
}
