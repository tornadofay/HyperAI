using HyperMath.src.Core.Tensor;
using System;
using System.Collections.Generic;
using System.Linq;
using System.Text;
using System.Threading.Tasks;

namespace HyperTesting.HyperMathTest.Tensor
{
    [TestClass]
    public class TensorInitializationTest
    {

        [TestMethod]
        public void Test_TensorConstructor_WithDimensions()
        {
            // Arrange
            int[] dimensions = { 2, 3 };

            // Act
            Tensor<float> tensor = new Tensor<float>(dimensions);

            // Assert
            CollectionAssert.AreEqual(dimensions, tensor.Shape);
            Assert.AreEqual(2 * 3, tensor.TotalSize);
            Assert.IsNotNull(tensor.Data);
            Assert.IsTrue(tensor.Data.Length >= tensor.TotalSize); // Adjusted assertion
            Assert.IsTrue(tensor.Data.Take(tensor.TotalSize).All(value => value == 0.0f));
        }

        [TestMethod]
        public void Test_TensorConstructor_WithDataShapeAndStrides()
        {
            // Arrange
            float[] data = Enumerable.Range(1, 6).Select(i => (float)i).ToArray();
            int[] shape = { 2, 3 };
            int[] strides = { 3, 1 }; // Row-major strides

            // Act
            Tensor<float> tensor = new Tensor<float>(data, shape, strides);

            // Assert
            CollectionAssert.AreEqual(shape, tensor.Shape);
            CollectionAssert.AreEqual(strides, tensor.Strides);
            CollectionAssert.AreEqual(data, tensor.Data);
        }

        [TestMethod]
        [ExpectedException(typeof(ArgumentException))]
        public void Test_TensorConstructor_InvalidDimensions()
        {
            // Arrange
            int[] dimensions = { };

            // Act
            Tensor<float> tensor = new Tensor<float>(dimensions);

            // Assert is handled by ExpectedException
        }

        [TestMethod]
        public void Test_TensorConstructor_ScalarValue()
        {
            // Arrange
            float scalarValue = 42.0f;

            // Act
            Tensor<float> tensor = new Tensor<float>(scalarValue);

            // Assert
            Assert.AreEqual(0, tensor.Shape.Length);
            Assert.AreEqual(1, tensor.TotalSize);
            Assert.AreEqual(scalarValue, tensor.Data[0]);
        }

        [TestMethod]
        public void Test_CreateColumnMajor()
        {
            // Arrange
            int[] dimensions = { 2, 3 };

            // Act
            Tensor<float> tensor = Tensor<float>.CreateColumnMajor(dimensions);

            // Assert
            CollectionAssert.AreEqual(dimensions, tensor.Shape);
            Assert.IsFalse(tensor.IsRowMajor);
        }

        [TestMethod]
        public void Test_TensorConstructor_WithZeroDimensions()
        {
            // Arrange
            int[] dimensions = { 2, 0, 3 };

            // Act
            Tensor<float> tensor = new Tensor<float>(dimensions);

            // Assert
            CollectionAssert.AreEqual(dimensions, tensor.Shape);
            Assert.AreEqual(0, tensor.TotalSize);
            Assert.IsNotNull(tensor.Data);
            Assert.AreEqual(0, tensor.Data.Length);
        }

        [TestMethod]
        public void Test_TensorConstructor_WithNegativeDimensions()
        {
            // Arrange
            int[] dimensions = { 2, -3 };

            // Act & Assert
            Assert.ThrowsException<ArgumentException>(() =>
            {
                Tensor<float> tensor = new Tensor<float>(dimensions);
            });
        }

        [TestMethod]
        public void Test_TensorConstructor_WithDataArrayAndDimensions()
        {
            // Arrange
            float[] data = Enumerable.Range(1, 6).Select(i => (float)i).ToArray();
            int[] dimensions = { 2, 3 };

            // Act
            Tensor<float> tensor = new Tensor<float>(data, dimensions);

            // Assert
            CollectionAssert.AreEqual(dimensions, tensor.Shape);
            Assert.AreEqual(2 * 3, tensor.TotalSize);
            CollectionAssert.AreEqual(data, tensor.Data);
        }

        [TestMethod]
        public void Test_Fill()
        {
            // Arrange
            Tensor<float> tensor = new Tensor<float>(3, 3);
            float fillValue = 5.0f;

            // Act
            tensor.Fill(fillValue);

            // Assert
            foreach (var value in tensor)
            {
                Assert.AreEqual(fillValue, value);
            }
        }

        [TestMethod]
        public void Test_Fill_LargeTensor()
        {
            // Arrange
            int size = 1000000; // Large tensor
            Tensor<float> tensor = new Tensor<float>(size);
            float fillValue = 3.14f;

            // Act
            tensor.Fill(fillValue);

            // Assert
            foreach (var value in tensor)
            {
                Assert.AreEqual(fillValue, value);
            }
        }

        [TestMethod]
        public void Test_ZerosLike()
        {
            // Arrange
            Tensor<float> originalTensor = new Tensor<float>(2, 3);
            originalTensor.Fill(7.0f); // Fill original tensor with non-zero values

            // Act
            Tensor<float> zerosTensor = Tensor<float>.ZerosLike(originalTensor);

            // Assert
            CollectionAssert.AreEqual(originalTensor.Shape, zerosTensor.Shape);
            CollectionAssert.AreEqual(originalTensor.Strides, zerosTensor.Strides);
            foreach (var value in zerosTensor)
            {
                Assert.AreEqual(0.0f, value);
            }
        }

        [TestMethod]
        public void Test_ZerosLike_ScalarTensor()
        {
            // Arrange
            Tensor<float> scalarTensor = new Tensor<float>(9.81f);

            // Act
            Tensor<float> zerosTensor = Tensor<float>.ZerosLike(scalarTensor);

            // Assert
            Assert.AreEqual(0, zerosTensor.Shape.Length);
            Assert.AreEqual(1, zerosTensor.TotalSize);
            Assert.AreEqual(0.0f, zerosTensor.Data[0]);
        }

        [TestMethod]
        public void Test_Fill_AfterArenaDispose()
        {
            // Arrange
            var arena = new TensorArena<float>();
            Tensor<float> tensor;
            using (arena.BeginScope())
            {
                tensor = new Tensor<float>(2, 2);
            }

            arena.Dispose();
            float fillValue = 1.0f;

            // Act & Assert
            Assert.ThrowsException<ObjectDisposedException>(() =>
            {
                tensor.Fill(fillValue);
            });
        }
    }
}
