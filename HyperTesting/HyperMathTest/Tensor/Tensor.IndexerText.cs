using HyperMath.src.Core.Tensor;
using System;
using System.Collections.Generic;
using System.Linq;
using System.Text;
using System.Threading.Tasks;

namespace HyperTesting.HyperMathTest.Tensor
{
    [TestClass]
    public class TensorIndexerTest
    {
        [TestMethod]
        public void CalculateFlatIndex_RowMajor_Contiguous()
        {
            var tensor = Tensor<float>.FromArray(new float[] { 1, 2, 3, 4 }, new int[] { 2, 2 }); // Shape: [2,2]
            Assert.AreEqual(0, tensor.CalculateFlatIndex(new int[] { 0, 0 }));
            Assert.AreEqual(1, tensor.CalculateFlatIndex(new int[] { 0, 1 }));
            Assert.AreEqual(2, tensor.CalculateFlatIndex(new int[] { 1, 0 }));
            Assert.AreEqual(3, tensor.CalculateFlatIndex(new int[] { 1, 1 }));
        }

        [TestMethod]
        public void CalculateFlatIndex_ColumnMajor_Contiguous()
        {
            var tensor = new Tensor<float>(false, 2, 2);
            tensor[0, 0] = 1;
            tensor[0, 1] = 2;
            tensor[1, 0] = 3;
            tensor[1, 1] = 4;

            Assert.AreEqual(0, tensor.CalculateFlatIndex(new int[] { 0, 0 }));
            Assert.AreEqual(2, tensor.CalculateFlatIndex(new int[] { 0, 1 }));
            Assert.AreEqual(1, tensor.CalculateFlatIndex(new int[] { 1, 0 }));
            Assert.AreEqual(3, tensor.CalculateFlatIndex(new int[] { 1, 1 }));
        }

        [TestMethod]
        public void CalculateFlatIndex_NonContiguous_Sliced()
        {
            var data = new float[4] { 1, 2, 3, 4 };
            var tensor = new Tensor<float>(data, new int[] { 2, 2 }, new int[] { 2, 1 }, 4, true, false, 0);

            // Assuming strides [2,1], accessing [0,0] => index 0, [0,1] => index 1
            // [1,0] => index 2, [1,1] => index 3
            Assert.AreEqual(0, tensor.CalculateFlatIndex(new int[] { 0, 0 }));
            Assert.AreEqual(1, tensor.CalculateFlatIndex(new int[] { 0, 1 }));
            Assert.AreEqual(2, tensor.CalculateFlatIndex(new int[] { 1, 0 }));
            Assert.AreEqual(3, tensor.CalculateFlatIndex(new int[] { 1, 1 }));
        }


        [TestMethod]
        public void TestIndexer_GetAndSet()
        {
            // Arrange
            int[] shape = { 2, 2 };
            float[] data = { 1.0f, 2.0f, 3.0f, 4.0f };
            // Use the constructor that accepts data array and dimensions
            Tensor<float> tensor = new Tensor<float>(data, shape);

            // Act
            float value00 = tensor[0, 0];
            float value01 = tensor[0, 1];
            float value10 = tensor[1, 0];
            float value11 = tensor[1, 1];

            // Set new values
            tensor[0, 0] = 5.0f;
            tensor[1, 1] = 6.0f;

            // Assert
            Assert.AreEqual(1.0f, value00);
            Assert.AreEqual(2.0f, value01);
            Assert.AreEqual(3.0f, value10);
            Assert.AreEqual(4.0f, value11);
            Assert.AreEqual(5.0f, tensor[0, 0]);
            Assert.AreEqual(6.0f, tensor[1, 1]);
        }

        [TestMethod]
        public void TestScalarValue_GetAndSet()
        {
            // Arrange
            // Create a scalar tensor
            float scalar = 42.0f;
            Tensor<float> tensor = new Tensor<float>(scalar);

            // Act
            float scalarValue = tensor.ScalarValue;

            // Set new scalar value
            tensor.ScalarValue = 99.0f;

            // Assert
            Assert.AreEqual(42.0f, scalarValue);
            Assert.AreEqual(99.0f, tensor.ScalarValue);
        }

        [TestMethod]
        [ExpectedException(typeof(InvalidOperationException))]
        public void TestScalarValue_InvalidAccessOnNonScalarTensor()
        {
            // Arrange
            int[] shape = { 2 };
            float[] data = { 1.0f, 2.0f };
            Tensor<float> tensor = new Tensor<float>(data, shape);

            // Act
            var value = tensor.ScalarValue;

            // Assert is handled by ExpectedException
        }

        [TestMethod]
        public void TestCalculateFlatIndex_RowMajor()
        {
            // Arrange
            int[] shape = { 3, 3 };
            float[] data = new float[9];
            Tensor<float> tensor = new Tensor<float>(data, shape);

            // Act
            int flatIndex = tensor.CalculateFlatIndex(new int[] { 1, 2 });

            // Assert
            Assert.AreEqual(5, flatIndex);
        }

        [TestMethod]
        public void TestCalculateFlatIndex_ColumnMajor()
        {
            // Arrange
            int[] shape = { 3, 3 };
            float[] data = new float[9];
            // Use the constructor specifying isRowMajor as false
            Tensor<float> tensor = new Tensor<float>(false, data, shape);

            // Act
            int flatIndex = tensor.CalculateFlatIndex(new int[] { 1, 2 });

            // Assert
            Assert.AreEqual(7, flatIndex);
        }

        [TestMethod]
        [ExpectedException(typeof(ArgumentOutOfRangeException))]
        public void TestIndexer_IndexOutOfBounds()
        {
            // Arrange
            int[] shape = { 2, 2 };
            float[] data = { 1.0f, 2.0f, 3.0f, 4.0f };
            Tensor<float> tensor = new Tensor<float>(data, shape);

            // Act
            var value = tensor[2, 0]; // Index out of bounds

            // Assert is handled by ExpectedException
        }

        [TestMethod]
        [ExpectedException(typeof(ObjectDisposedException))]
        public void TestDisposedTensorAccess()
        {
            // Arrange
            var arena = new TensorArena<float>();
            Tensor<float> tensor;
            using (arena.BeginScope())
            {
                tensor = new Tensor<float>(2, 2);
            }

            arena.Dispose();

            // Act
            var value = tensor[0, 0];

            // Assert is handled by ExpectedException
        }

        #region Max Indices

        [TestMethod]
        public void MaxWithIndices_SimpleCase()
        {
            // Arrange
            double[,] data = new double[,]
            {
                { 1.0, 4.0, 2.0 },
                { 5.0, 3.0, 6.0 }
            };
            var tensor = Tensor<double>.FromArray(data);

            // Act
            var (maxValues, maxIndices) = tensor.MaxWithIndices(axis: 1);

            // Assert
            CollectionAssert.AreEqual(new double[] { 4.0, 6.0 }, maxValues.ToArray());
            CollectionAssert.AreEqual(new double[] { 1.0, 2.0 }, maxIndices.ToArray());
        }

        [TestMethod]
        public void MaxWithIndices_NegativeAxis()
        {
            // Arrange
            double[,] data = new double[,]
            {
                { 3.0, 1.0 },
                { 2.0, 4.0 }
            };
            var tensor = Tensor<double>.FromArray(data);

            // Act
            var (maxValues, maxIndices) = tensor.MaxWithIndices(axis: -1);

            // Assert
            CollectionAssert.AreEqual(new double[] { 3.0, 4.0 }, maxValues.ToArray());
            CollectionAssert.AreEqual(new double[] { 0.0, 1.0 }, maxIndices.ToArray());
        }

        [TestMethod]
        public void MaxWithIndices_AllEqualElements()
        {
            // Arrange
            double[,] data = new double[,]
            {
                { 2.0, 2.0 },
                { 2.0, 2.0 }
            };
            var tensor = Tensor<double>.FromArray(data);

            // Act
            var (maxValues, maxIndices) = tensor.MaxWithIndices(axis: 0);

            // Assert
            CollectionAssert.AreEqual(new double[] { 2.0, 2.0 }, maxValues.ToArray());
            CollectionAssert.AreEqual(new double[] { 0.0, 0.0 }, maxIndices.ToArray());
        }

        [TestMethod]
        public void MaxWithIndices_SingleElementTensor()
        {
            // Arrange
            double[] data = new double[] { 42.0 };
            var tensor = Tensor<double>.FromArray(data);

            // Act
            var (maxValues, maxIndices) = tensor.MaxWithIndices(axis: 0);

            // Assert
            CollectionAssert.AreEqual(new double[] { 42.0 }, maxValues.ToArray());
            CollectionAssert.AreEqual(new double[] { 0.0 }, maxIndices.ToArray());
        }

        [TestMethod]
        public void MaxWithIndices_EmptyTensor()
        {
            // Arrange
            double[] data = new double[0];
            var tensor = Tensor<double>.FromArray(data, shape: new int[] { 0 });

            // Act & Assert
            Assert.ThrowsException<InvalidOperationException>(() => tensor.MaxWithIndices(axis: 0));
        }

        [TestMethod]
        public void MaxWithIndices_InvalidAxis()
        {
            // Arrange
            double[,] data = new double[,]
            {
                { 1.0, 2.0 },
                { 3.0, 4.0 }
            };
            var tensor = Tensor<double>.FromArray(data);

            // Act & Assert
            Assert.ThrowsException<ArgumentOutOfRangeException>(() => tensor.MaxWithIndices(axis: 2));
        }

        [TestMethod]
        public void MaxWithIndices_NegativeValues()
        {
            // Arrange
            double[,] data = new double[,]
            {
                { -1.0, -4.0, -2.0 },
                { -5.0, -3.0, -6.0 }
            };
            var tensor = Tensor<double>.FromArray(data);

            // Act
            var (maxValues, maxIndices) = tensor.MaxWithIndices(axis: 1);

            // Assert
            CollectionAssert.AreEqual(new double[] { -1.0, -3.0 }, maxValues.ToArray());
            CollectionAssert.AreEqual(new double[] { 0.0, 1.0 }, maxIndices.ToArray());
        }

        [TestMethod]
        public void MaxWithIndices_MultiDimensionalTensor()
        {
            // Arrange
            double[,,] data = new double[,,]
            {
                {
                    { 1.0, 5.0 },
                    { 3.0, 2.0 }
                },
                {
                    { 4.0, 8.0 },
                    { 6.0, 7.0 }
                }
            };
            var tensor = Tensor<double>.FromArray(data);

            // Act
            var (maxValues, maxIndices) = tensor.MaxWithIndices(axis: 2);

            // Assert
            double[,] expectedMaxValues = new double[,]
            {
                { 5.0, 3.0 },
                { 8.0, 7.0 }
            };
            double[,] expectedMaxIndices = new double[,]
            {
                { 1.0, 0.0 },
                { 1.0, 1.0 }
            };
            CollectionAssert.AreEqual(expectedMaxValues.Cast<double>().ToArray(), maxValues.ToArray());
            CollectionAssert.AreEqual(expectedMaxIndices.Cast<double>().ToArray(), maxIndices.ToArray());
        }

        #endregion

    }
}

