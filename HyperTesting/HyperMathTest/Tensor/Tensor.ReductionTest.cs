using HyperMath.src.Core.Tensor;
using System;
using System.Collections.Generic;
using System.Linq;
using System.Text;
using System.Threading.Tasks;

namespace HyperTesting.HyperMathTest.Tensor
{
    [TestClass]
    public class TensorReductionTest
    {

        [TestMethod]
        public void Test_Sum()
        {
            // Arrange
            float[] data = { 1.0f, 2.0f, 3.0f, 4.0f };
            int[] shape = { 4 };
            Tensor<float> tensor = new Tensor<float>(data, shape);

            // Act
            float sum = tensor.Sum();

            // Assert
            Assert.AreEqual(10.0f, sum);
        }

        [TestMethod]
        public void Test_Mean()
        {
            // Arrange
            float[] data = { 2.0f, 4.0f, 6.0f, 8.0f };
            int[] shape = { 4 };
            Tensor<float> tensor = new Tensor<float>(data, shape);

            // Act
            float mean = tensor.Mean();

            // Assert
            Assert.AreEqual(5.0f, mean);
        }

        [TestMethod]
        public void Test_Max()
        {
            // Arrange
            float[] data = { -1.0f, -2.0f, -3.0f, -4.0f };
            int[] shape = { 4 };
            Tensor<float> tensor = new Tensor<float>(data, shape);

            // Act
            float max = tensor.Max();

            // Assert
            Assert.AreEqual(-1.0f, max);
        }

        [TestMethod]
        public void Test_Min()
        {
            // Arrange
            float[] data = { 1.0f, -2.0f, 3.0f, -4.0f };
            int[] shape = { 4 };
            Tensor<float> tensor = new Tensor<float>(data, shape);

            // Act
            float min = tensor.Min();

            // Assert
            Assert.AreEqual(-4.0f, min);
        }

        [TestMethod]
        public void Test_Sum_Axis()
        {
            // Arrange
            float[] data = { 1, 2, 3, 4, 5, 6 }; // Shape [2,3]
            int[] shape = { 2, 3 };
            Tensor<float> tensor = new Tensor<float>(data, shape);

            // Act
            // Sum along axis 0
            Tensor<float> sumAxis0 = tensor.Sum(0);

            // Assert
            int[] expectedShape = { 3 }; // Shape after reducing axis 0
            Assert.IsTrue(sumAxis0.Shape.SequenceEqual(expectedShape));
            float[] expectedData = { 5, 7, 9 }; // [1+4, 2+5, 3+6]
            for (int i = 0; i < expectedData.Length; i++)
            {
                Assert.AreEqual(expectedData[i], sumAxis0[i]);
            }

            // Sum along axis 1
            Tensor<float> sumAxis1 = tensor.Sum(1);

            // Assert
            expectedShape = new int[] { 2 }; // Shape after reducing axis 1
            Assert.IsTrue(sumAxis1.Shape.SequenceEqual(expectedShape));
            expectedData = new float[] { 6, 15 }; // [1+2+3, 4+5+6]
            for (int i = 0; i < expectedData.Length; i++)
            {
                Assert.AreEqual(expectedData[i], sumAxis1[i]);
            }
        }

        [TestMethod]
        public void Test_Mean_Axis()
        {
            // Arrange
            float[] data = { 1, 2, 3, 4, 5, 6 }; // Shape [2,3]
            int[] shape = { 2, 3 };
            Tensor<float> tensor = new Tensor<float>(data, shape);

            // Act
            Tensor<float> meanAxis0 = tensor.Mean(0);

            // Assert
            int[] expectedShape = { 3 };
            Assert.IsTrue(meanAxis0.Shape.SequenceEqual(expectedShape));
            float[] expectedData = { 2.5f, 3.5f, 4.5f }; // [(1+4)/2, (2+5)/2, (3+6)/2]
            for (int i = 0; i < expectedData.Length; i++)
            {
                Assert.AreEqual(expectedData[i], meanAxis0[i]);
            }

            Tensor<float> meanAxis1 = tensor.Mean(1);

            // Assert
            expectedShape = new int[] { 2 };
            Assert.IsTrue(meanAxis1.Shape.SequenceEqual(expectedShape));
            expectedData = new float[] { 2.0f, 5.0f }; // [(1+2+3)/3, (4+5+6)/3]
            for (int i = 0; i < expectedData.Length; i++)
            {
                Assert.AreEqual(expectedData[i], meanAxis1[i]);
            }
        }

        [TestMethod]
        public void Test_Max_Axis()
        {
            // Arrange
            float[] data = { 1, 5, 3, 4, 2, 6 }; // Shape [2,3]
            int[] shape = { 2, 3 };
            Tensor<float> tensor = new Tensor<float>(data, shape);

            // Act
            Tensor<float> maxAxis0 = tensor.Max(0);

            // Assert
            int[] expectedShape = { 3 };
            Assert.IsTrue(maxAxis0.Shape.SequenceEqual(expectedShape));
            float[] expectedData = { 4, 5, 6 }; // Max of columns
            for (int i = 0; i < expectedData.Length; i++)
            {
                Assert.AreEqual(expectedData[i], maxAxis0[i]);
            }

            Tensor<float> maxAxis1 = tensor.Max(1);

            // Assert
            expectedShape = new int[] { 2 };
            Assert.IsTrue(maxAxis1.Shape.SequenceEqual(expectedShape));
            expectedData = new float[] { 5, 6 }; // Max of rows
            for (int i = 0; i < expectedData.Length; i++)
            {
                Assert.AreEqual(expectedData[i], maxAxis1[i]);
            }
        }

        [TestMethod]
        public void Test_Min_Axis()
        {
            // Arrange
            float[] data = { 1, 5, -3, 4, 2, -6 }; // Shape [2,3]
            int[] shape = { 2, 3 };
            Tensor<float> tensor = new Tensor<float>(data, shape);

            // Act
            Tensor<float> minAxis0 = tensor.Min(0);

            // Assert
            int[] expectedShape = { 3 };
            Assert.IsTrue(minAxis0.Shape.SequenceEqual(expectedShape));
            float[] expectedData = { 1, 2, -6 }; // Min of columns
            for (int i = 0; i < expectedData.Length; i++)
            {
                Assert.AreEqual(expectedData[i], minAxis0[i]);
            }

            Tensor<float> minAxis1 = tensor.Min(1);

            // Assert
            expectedShape = new int[] { 2 };
            Assert.IsTrue(minAxis1.Shape.SequenceEqual(expectedShape));
            expectedData = new float[] { -3, -6 }; // Min of rows
            for (int i = 0; i < expectedData.Length; i++)
            {
                Assert.AreEqual(expectedData[i], minAxis1[i]);
            }
        }

        [TestMethod]
        public void Test_Slice()
        {
            // Arrange
            float[] data = Enumerable.Range(1, 12).Select(x => (float)x).ToArray();
            int[] shape = { 3, 4 };
            Tensor<float> tensor = new Tensor<float>(data, shape);

            // Act
            // Slice rows 1 to 3 (excluding 3), all columns
            Tensor<float> slice = tensor.Slice(new (int? Start, int? End, int? Step)[]
            {
                (1, 3, null), // Rows 1 to 2
                (null, null, null) // All columns
            });

            // Assert
            int[] expectedShape = { 2, 4 };
            Assert.IsTrue(slice.Shape.SequenceEqual(expectedShape));

            float[,] expectedData = {
                {5,6,7,8},
                {9,10,11,12}
            };

            for (int i = 0; i < expectedShape[0]; i++)
            {
                for (int j = 0; j < expectedShape[1]; j++)
                {
                    Assert.AreEqual(expectedData[i, j], slice[i, j]);
                }
            }
        }

        [TestMethod]
        public void Test_ClipInPlace()
        {
            // Arrange
            float[] data = { -5.0f, 0.5f, 2.0f, 10.0f };
            int[] shape = { 4 };
            Tensor<float> tensor = new Tensor<float>(data, shape);

            // Act
            tensor.ClipInPlace(0.0f, 5.0f);

            // Assert
            float[] expectedData = { 0.0f, 0.5f, 2.0f, 5.0f };
            for (int i = 0; i < data.Length; i++)
            {
                Assert.AreEqual(expectedData[i], tensor[i]);
            }
        }

        [TestMethod]
        public void Test_Clip()
        {
            // Arrange
            float[] data = { -5.0f, 0.5f, 2.0f, 10.0f };
            int[] shape = { 4 };
            Tensor<float> tensor = new Tensor<float>(data, shape);

            // Act
            Tensor<float> clippedTensor = tensor.Clip(0.0f, 5.0f);

            // Assert
            // Original tensor should remain unchanged
            float[] originalData = { -5.0f, 0.5f, 2.0f, 10.0f };
            for (int i = 0; i < data.Length; i++)
            {
                Assert.AreEqual(originalData[i], tensor[i]);
            }

            // Clipped tensor should have clipped values
            float[] expectedData = { 0.0f, 0.5f, 2.0f, 5.0f };
            for (int i = 0; i < data.Length; i++)
            {
                Assert.AreEqual(expectedData[i], clippedTensor[i]);
            }
        }

        [TestMethod]
        public void Test_Gather()
        {
            // Arrange
            float[] data = { 10.0f, 20.0f, 30.0f, 40.0f };
            int[] shape = { 4 };
            Tensor<float> tensor = new Tensor<float>(data, shape);

            // Act
            Tensor<float> gathered = tensor.Gather(new int[] { 3, 1 });

            // Assert
            int[] expectedShape = { 2 };
            Assert.IsTrue(gathered.Shape.SequenceEqual(expectedShape));
            float[] expectedData = { 40.0f, 20.0f };
            for (int i = 0; i < expectedData.Length; i++)
            {
                Assert.AreEqual(expectedData[i], gathered[i]);
            }
        }

        [TestMethod]
        [ExpectedException(typeof(InvalidOperationException))]
        public void Test_Max_EmptyTensor()
        {
            // Arrange
            float[] data = { };
            int[] shape = { 0 };
            Tensor<float> tensor = new Tensor<float>(data, shape);

            // Act
            float max = tensor.Max();

            // Assert is handled by ExpectedException
        }

        [TestMethod]
        [ExpectedException(typeof(ArgumentOutOfRangeException))]
        public void Test_Gather_IndexOutOfBounds()
        {
            // Arrange
            float[] data = { 10.0f, 20.0f, 30.0f, 40.0f };
            int[] shape = { 4 };
            Tensor<float> tensor = new Tensor<float>(data, shape);

            // Act
            Tensor<float> gathered = tensor.Gather(new int[] { 4 }); // Index 4 is out of bounds

            // Assert is handled by ExpectedException
        }

        [TestMethod]
        [ExpectedException(typeof(InvalidOperationException))]
        public void Test_Gather_ScalarTensor()
        {
            // Arrange
            Tensor<float> scalarTensor = new Tensor<float>(42.0f);

            // Act
            scalarTensor.Gather(new int[] { 0 });

            // Assert is handled by ExpectedException
        }

        [TestMethod]
        [ExpectedException(typeof(InvalidOperationException))]
        public void Test_Max_EmptyData()
        {
            // Arrange
            float[] data = { }; // Empty data array
            int[] shape = { 0 }; // Adjust if zero-sized dimensions are allowed
                                 // Alternatively, use a shape that results in totalSize = 0
            Tensor<float> tensor = new Tensor<float>(data, shape);

            // Act
            float max = tensor.Max();

            // Assert is handled by ExpectedException
        }

        //#region Helper Methods

        ///// <summary>
        ///// Creates a Tensor<float> with the specified data and shape.
        ///// </summary>
        //private Tensor<float> CreateTensor(float[] data, params int[] shape)
        //{
        //    return new Tensor<float>(data, shape);
        //}

        ///// <summary>
        ///// Creates a Tensor<double> with the specified data and shape.
        ///// </summary>
        //private Tensor<double> CreateTensor(double[] data, params int[] shape)
        //{
        //    return new Tensor<double>(data, shape);
        //}

        //#endregion

        //#region Sum Tests

        //[TestMethod]
        //public void Sum_AllElements_Test()
        //{
        //    // Arrange
        //    float[] data = { 1, 2, 3, 4, 5 };
        //    using var tensor = CreateTensor(data, 5);

        //    // Act
        //    float result = tensor.Sum();

        //    // Assert
        //    Assert.AreEqual(15f, result, "Sum of elements 1+2+3+4+5 should be 15.");
        //}

        //[TestMethod]
        //public void Sum_LargeTensor_Test()
        //{
        //    // Arrange
        //    int size = 1000000;
        //    float[] data = Enumerable.Repeat(1f, size).ToArray();
        //    using var tensor = CreateTensor(data, size);

        //    // Act
        //    float result = tensor.Sum();

        //    // Assert
        //    Assert.AreEqual(size, result, $"Sum of {size} elements each equal to 1 should be {size}.");
        //}

        //[TestMethod]
        //[ExpectedException(typeof(ObjectDisposedException))]
        //public void Sum_DisposedTensor_Test()
        //{
        //    // Arrange
        //    float[] data = { 1, 2, 3 };
        //    Tensor<float> tensor = CreateTensor(data, 3);
        //    tensor.Dispose();

        //    // Act
        //    tensor.Sum();

        //    // Assert is handled by ExpectedException
        //}

        //#endregion

        //#region Mean Tests

        //[TestMethod]
        //public void Mean_AllElements_Test()
        //{
        //    // Arrange
        //    float[] data = { 2, 4, 6, 8 };
        //    using var tensor = CreateTensor(data, 4);

        //    // Act
        //    float result = tensor.Mean();

        //    // Assert
        //    Assert.AreEqual(5f, result, "Mean of elements 2,4,6,8 should be 5.");
        //}

        //[TestMethod]
        //public void Mean_LargeTensor_Test()
        //{
        //    // Arrange
        //    int size = 1000000;
        //    float[] data = Enumerable.Repeat(2f, size).ToArray();
        //    using var tensor = CreateTensor(data, size);

        //    // Act
        //    float result = tensor.Mean();

        //    // Assert
        //    Assert.AreEqual(2f, result, $"Mean of {size} elements each equal to 2 should be 2.");
        //}

        //[TestMethod]
        //[ExpectedException(typeof(ObjectDisposedException))]
        //public void Mean_DisposedTensor_Test()
        //{
        //    // Arrange
        //    float[] data = { 2, 4, 6 };
        //    Tensor<float> tensor = CreateTensor(data, 3);
        //    tensor.Dispose();

        //    // Act
        //    tensor.Mean();

        //    // Assert is handled by ExpectedException
        //}

        //#endregion

        //#region Max Tests

        //[TestMethod]
        //public void Max_AllPositiveElements_Test()
        //{
        //    // Arrange
        //    float[] data = { 1, 3, 5, 7, 9 };
        //    using var tensor = CreateTensor(data, 5);

        //    // Act
        //    float result = tensor.Max();

        //    // Assert
        //    Assert.AreEqual(9f, result, "Max of elements 1,3,5,7,9 should be 9.");
        //}

        //[TestMethod]
        //public void Max_WithNegativeElements_Test()
        //{
        //    // Arrange
        //    float[] data = { -10, -5, -3, -1 };
        //    using var tensor = CreateTensor(data, 4);

        //    // Act
        //    float result = tensor.Max();

        //    // Assert
        //    Assert.AreEqual(-1f, result, "Max of elements -10,-5,-3,-1 should be -1.");
        //}

        //[TestMethod]
        //public void Max_SingleElement_Test()
        //{
        //    // Arrange
        //    float[] data = { 42 };
        //    using var tensor = CreateTensor(data, 1);

        //    // Act
        //    float result = tensor.Max();

        //    // Assert
        //    Assert.AreEqual(42f, result, "Max of a single element tensor should be the element itself.");
        //}

        //[TestMethod]
        //[ExpectedException(typeof(InvalidOperationException))]
        //public void Max_EmptyTensor_Test()
        //{
        //    // Arrange
        //    using var tensor = new Tensor<float>(new float[0], new int[] { 0 });

        //    // Act
        //    tensor.Max();

        //    // Assert is handled by ExpectedException
        //}

        //[TestMethod]
        //[ExpectedException(typeof(ObjectDisposedException))]
        //public void Max_DisposedTensor_Test()
        //{
        //    // Arrange
        //    float[] data = { 1, 2, 3 };
        //    Tensor<float> tensor = CreateTensor(data, 3);
        //    tensor.Dispose();

        //    // Act
        //    tensor.Max();

        //    // Assert is handled by ExpectedException
        //}

        //#endregion

        //#region Min Tests

        //[TestMethod]
        //public void Min_AllPositiveElements_Test()
        //{
        //    // Arrange
        //    float[] data = { 2, 4, 6, 8 };
        //    using var tensor = CreateTensor(data, 4);

        //    // Act
        //    float result = tensor.Min();

        //    // Assert
        //    Assert.AreEqual(2f, result, "Min of elements 2,4,6,8 should be 2.");
        //}

        //[TestMethod]
        //public void Min_WithNegativeElements_Test()
        //{
        //    // Arrange
        //    float[] data = { -1, -3, -5, -7, -9 };
        //    using var tensor = CreateTensor(data, 5);

        //    // Act
        //    float result = tensor.Min();

        //    // Assert
        //    Assert.AreEqual(-9f, result, "Min of elements -1,-3,-5,-7,-9 should be -9.");
        //}

        //[TestMethod]
        //public void Min_SingleElement_Test()
        //{
        //    // Arrange
        //    float[] data = { -42 };
        //    using var tensor = CreateTensor(data, 1);

        //    // Act
        //    float result = tensor.Min();

        //    // Assert
        //    Assert.AreEqual(-42f, result, "Min of a single element tensor should be the element itself.");
        //}

        //[TestMethod]
        //[ExpectedException(typeof(InvalidOperationException))]
        //public void Min_EmptyTensor_Test()
        //{
        //    // Arrange
        //    using var tensor = new Tensor<float>(new float[0], new int[] { 0 });

        //    // Act
        //    tensor.Min();

        //    // Assert is handled by ExpectedException
        //}

        //[TestMethod]
        //[ExpectedException(typeof(ObjectDisposedException))]
        //public void Min_DisposedTensor_Test()
        //{
        //    // Arrange
        //    float[] data = { -1, -2, -3 };
        //    Tensor<float> tensor = CreateTensor(data, 3);
        //    tensor.Dispose();

        //    // Act
        //    tensor.Min();

        //    // Assert is handled by ExpectedException
        //}

        //#endregion

        //#region Sum(axis) Tests

        //[TestMethod]
        //public void Sum_Axis0_Test()
        //{
        //    // Arrange
        //    // Tensor shape: (2, 3)
        //    // Data:
        //    // [1, 2, 3]
        //    // [4, 5, 6]
        //    float[] data = { 1, 2, 3, 4, 5, 6 };
        //    using var tensor = CreateTensor(data, 2, 3);

        //    // Act
        //    // Sum along axis 0 (rows), resulting shape should be (3)
        //    var result = tensor.Sum(0);

        //    // Assert
        //    float[] expected = { 5, 7, 9 }; // [1+4, 2+5, 3+6]
        //    CollectionAssert.AreEqual(expected, result.ToArray(), "Sum along axis 0 should be [5, 7, 9].");
        //}

        //[TestMethod]
        //public void Sum_Axis1_Test()
        //{
        //    // Arrange
        //    // Tensor shape: (2, 3)
        //    // Data:
        //    // [1, 2, 3]
        //    // [4, 5, 6]
        //    float[] data = { 1, 2, 3, 4, 5, 6 };
        //    using var tensor = CreateTensor(data, 2, 3);

        //    // Act
        //    // Sum along axis 1 (columns), resulting shape should be (2)
        //    var result = tensor.Sum(1);

        //    // Assert
        //    float[] expected = { 6, 15 }; // [1+2+3, 4+5+6]
        //    CollectionAssert.AreEqual(expected, result.ToArray(), "Sum along axis 1 should be [6, 15].");
        //}

        //[TestMethod]
        //[ExpectedException(typeof(ArgumentOutOfRangeException))]
        //public void Sum_InvalidAxis_Test()
        //{
        //    // Arrange
        //    using var tensor = CreateTensor(new float[] { 1, 2, 3 }, 3);

        //    // Act
        //    var result = tensor.Sum(3); // Invalid axis

        //    // Assert is handled by ExpectedException
        //}

        //[TestMethod]
        //[ExpectedException(typeof(ObjectDisposedException))]
        //public void Sum_Axis_DisposedTensor_Test()
        //{
        //    // Arrange
        //    using var tensor = CreateTensor(new float[] { 1, 2, 3 }, 3);
        //    tensor.Dispose();

        //    // Act
        //    var result = tensor.Sum(0);

        //    // Assert is handled by ExpectedException
        //}

        //#endregion

        //#region Mean(axis) Tests

        //[TestMethod]
        //public void Mean_Axis0_Test()
        //{
        //    // Arrange
        //    // Tensor shape: (2, 2)
        //    // Data:
        //    // [2, 4]
        //    // [6, 8]
        //    float[] data = { 2, 4, 6, 8 };
        //    using var tensor = CreateTensor(data, 2, 2);

        //    // Act
        //    // Mean along axis 0, resulting shape should be (2)
        //    var result = tensor.Mean(0);

        //    // Assert
        //    float[] expected = { 4, 6 }; // [ (2+6)/2, (4+8)/2 ]
        //    CollectionAssert.AreEqual(expected, result.ToArray(), "Mean along axis 0 should be [4, 6].");
        //}

        //[TestMethod]
        //public void Mean_Axis1_Test()
        //{
        //    // Arrange
        //    // Tensor shape: (2, 2)
        //    // Data:
        //    // [2, 4]
        //    // [6, 8]
        //    float[] data = { 2, 4, 6, 8 };
        //    using var tensor = CreateTensor(data, 2, 2);

        //    // Act
        //    // Mean along axis 1, resulting shape should be (2)
        //    var result = tensor.Mean(1);

        //    // Assert
        //    float[] expected = { 3, 7 }; // [ (2+4)/2, (6+8)/2 ]
        //    CollectionAssert.AreEqual(expected, result.ToArray(), "Mean along axis 1 should be [3, 7].");
        //}

        //[TestMethod]
        //[ExpectedException(typeof(ArgumentOutOfRangeException))]
        //public void Mean_InvalidAxis_Test()
        //{
        //    // Arrange
        //    using var tensor = CreateTensor(new float[] { 1, 2, 3 }, 3);

        //    // Act
        //    var result = tensor.Mean(-1); // Invalid axis

        //    // Assert is handled by ExpectedException
        //}

        //[TestMethod]
        //[ExpectedException(typeof(ObjectDisposedException))]
        //public void Mean_Axis_DisposedTensor_Test()
        //{
        //    // Arrange
        //    using var tensor = CreateTensor(new float[] { 1, 2, 3 }, 3);
        //    tensor.Dispose();

        //    // Act
        //    var result = tensor.Mean(0);

        //    // Assert is handled by ExpectedException
        //}

        //#endregion

        //#region Max(axis) Tests

        //[TestMethod]
        //public void Max_Axis0_Test()
        //{
        //    // Arrange
        //    // Tensor shape: (2, 3)
        //    // Data:
        //    // [1, 5, 3]
        //    // [4, 2, 6]
        //    float[] data = { 1, 5, 3, 4, 2, 6 };
        //    using var tensor = CreateTensor(data, 2, 3);

        //    // Act
        //    // Max along axis 0, resulting shape should be (3)
        //    var result = tensor.Max(0);

        //    // Assert
        //    float[] expected = { 4, 5, 6 }; // [max(1,4), max(5,2), max(3,6)]
        //    CollectionAssert.AreEqual(expected, result.ToArray(), "Max along axis 0 should be [4, 5, 6].");
        //}

        //[TestMethod]
        //public void Max_Axis1_Test()
        //{
        //    // Arrange
        //    // Tensor shape: (2, 3)
        //    // Data:
        //    // [1, 5, 3]
        //    // [4, 2, 6]
        //    float[] data = { 1, 5, 3, 4, 2, 6 };
        //    using var tensor = CreateTensor(data, 2, 3);

        //    // Act
        //    // Max along axis 1, resulting shape should be (2)
        //    var result = tensor.Max(1);

        //    // Assert
        //    float[] expected = { 5, 6 }; // [max(1,5,3), max(4,2,6)]
        //    CollectionAssert.AreEqual(expected, result.ToArray(), "Max along axis 1 should be [5, 6].");
        //}

        //[TestMethod]
        //[ExpectedException(typeof(ArgumentOutOfRangeException))]
        //public void Max_Axis_InvalidAxis_Test()
        //{
        //    // Arrange
        //    using var tensor = CreateTensor(new float[] { 1, 2, 3 }, 3);

        //    // Act
        //    var result = tensor.Max(3); // Invalid axis

        //    // Assert is handled by ExpectedException
        //}

        //[TestMethod]
        //[ExpectedException(typeof(ObjectDisposedException))]
        //public void Max_Axis_DisposedTensor_Test()
        //{
        //    // Arrange
        //    using var tensor = CreateTensor(new float[] { 1, 5, 3, 4, 2, 6 }, 2, 3);
        //    tensor.Dispose();

        //    // Act
        //    var result = tensor.Max(0);

        //    // Assert is handled by ExpectedException
        //}

        //#endregion

        //#region Min(axis) Tests

        //[TestMethod]
        //public void Min_Axis0_Test()
        //{
        //    // Arrange
        //    // Tensor shape: (2, 3)
        //    // Data:
        //    // [7, 5, 9]
        //    // [4, 8, 2]
        //    float[] data = { 7, 5, 9, 4, 8, 2 };
        //    using var tensor = CreateTensor(data, 2, 3);

        //    // Act
        //    // Min along axis 0, resulting shape should be (3)
        //    var result = tensor.Min(0);

        //    // Assert
        //    float[] expected = { 4, 5, 2 }; // [min(7,4), min(5,8), min(9,2)]
        //    CollectionAssert.AreEqual(expected, result.ToArray(), "Min along axis 0 should be [4, 5, 2].");
        //}

        //[TestMethod]
        //public void Min_Axis1_Test()
        //{
        //    // Arrange
        //    // Tensor shape: (2, 3)
        //    // Data:
        //    // [7, 5, 9]
        //    // [4, 8, 2]
        //    float[] data = { 7, 5, 9, 4, 8, 2 };
        //    using var tensor = CreateTensor(data, 2, 3);

        //    // Act
        //    // Min along axis 1, resulting shape should be (2)
        //    var result = tensor.Min(1);

        //    // Assert
        //    float[] expected = { 5, 2 }; // [min(7,5,9), min(4,8,2)]
        //    CollectionAssert.AreEqual(expected, result.ToArray(), "Min along axis 1 should be [5, 2].");
        //}

        //[TestMethod]
        //[ExpectedException(typeof(ArgumentOutOfRangeException))]
        //public void Min_Axis_InvalidAxis_Test()
        //{
        //    // Arrange
        //    using var tensor = CreateTensor(new float[] { 1, 2, 3 }, 3);

        //    // Act
        //    var result = tensor.Min(-1); // Invalid axis

        //    // Assert is handled by ExpectedException
        //}

        //[TestMethod]
        //[ExpectedException(typeof(ObjectDisposedException))]
        //public void Min_Axis_DisposedTensor_Test()
        //{
        //    // Arrange
        //    using var tensor = CreateTensor(new float[] { 7, 5, 9, 4, 8, 2 }, 2, 3);
        //    tensor.Dispose();

        //    // Act
        //    var result = tensor.Min(0);

        //    // Assert is handled by ExpectedException
        //}

        //#endregion

        //#region Slice Tests

        //[TestMethod]
        //public void Slice_SingleAxis_Test()
        //{
        //    // Arrange
        //    // Tensor shape: (3, 4)
        //    // Data:
        //    // [
        //    //   [1, 2, 3, 4],
        //    //   [5, 6, 7, 8],
        //    //   [9, 10, 11, 12]
        //    // ]
        //    float[] data = { 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12 };
        //    using var tensor = CreateTensor(data, 3, 4);

        //    // Act
        //    // Slice: select rows starting at 1 with length 2, resulting shape should be (2, 4)
        //    var result = tensor.Slice(1, 2);

        //    // Assert
        //    float[] expected = { 5, 6, 7, 8, 9, 10, 11, 12 };
        //    CollectionAssert.AreEqual(expected, result.ToArray(), "Sliced tensor should contain rows 1 and 2.");
        //}

        //[TestMethod]
        //public void Slice_MultipleAxes_Test()
        //{
        //    // Arrange
        //    // Tensor shape: (2, 3, 4)
        //    // Data layout: Flattened in row-major
        //    float[] data = new float[24];
        //    for (int i = 0; i < 24; i++) data[i] = i + 1; // [1, 2, ..., 24]
        //    using var tensor = CreateTensor(data, 2, 3, 4);

        //    // Act
        //    // Slice: from axis 0, select batch 1
        //    // Result shape should be (3, 4)
        //    var slices = new (int? Start, int? End, int? Step)[3]
        //    {
        //        (1, 2, null), // Select batch 1
        //        (null, null, null), // All rows
        //        (null, null, null)  // All columns
        //    };
        //    var result = tensor.Slice(slices);

        //    // Assert
        //    float[] expected = { 13, 14, 15, 16, 17, 18, 19, 20, 21, 22, 23, 24 };
        //    CollectionAssert.AreEqual(expected, result.ToArray(), "Sliced tensor should contain the second batch.");
        //}

        //[TestMethod]
        //[ExpectedException(typeof(ArgumentException))]
        //public void Slice_InvalidNumberOfSlices_Test()
        //{
        //    // Arrange
        //    using var tensor = CreateTensor(new float[] { 1, 2, 3, 4 }, 2, 2);

        //    // Act
        //    // Provide slices for only 1 axis when tensor has 2 axes
        //    var slices = new (int? Start, int? End, int? Step)[1]
        //    {
        //        (0, 1, null)
        //    };
        //    var result = tensor.Slice(slices);

        //    // Assert is handled by ExpectedException
        //}

        //[TestMethod]
        //[ExpectedException(typeof(ObjectDisposedException))]
        //public void Slice_DisposedTensor_Test()
        //{
        //    // Arrange
        //    using var tensor = CreateTensor(new float[] { 1, 2, 3, 4 }, 2, 2);
        //    tensor.Dispose();

        //    // Act
        //    var slices = new (int? Start, int? End, int? Step)[2]
        //    {
        //        (0, 1, null),
        //        (0, 2, null)
        //    };
        //    var result = tensor.Slice(slices);

        //    // Assert is handled by ExpectedException
        //}

        //#endregion

        //#region ClipInPlace Tests

        //[TestMethod]
        //public void ClipInPlace_WithinRange_Test()
        //{
        //    // Arrange
        //    float[] data = { 1, 2, 3, 4, 5 };
        //    using var tensor = CreateTensor(data, 5);
        //    float min = 2f;
        //    float max = 4f;

        //    // Act
        //    tensor.ClipInPlace(min, max);

        //    // Assert
        //    float[] expected = { 2, 2, 3, 4, 4 };
        //    CollectionAssert.AreEqual(expected, tensor.ToArray(), "Elements should be clipped to [2,4].");
        //}

        //[TestMethod]
        //public void ClipInPlace_OutOfRange_Test()
        //{
        //    // Arrange
        //    float[] data = { -5, 0, 5, 10, 15 };
        //    using var tensor = CreateTensor(data, 5);
        //    float min = 0f;
        //    float max = 10f;

        //    // Act
        //    tensor.ClipInPlace(min, max);

        //    // Assert
        //    float[] expected = { 0, 0, 5, 10, 10 };
        //    CollectionAssert.AreEqual(expected, tensor.ToArray(), "Elements should be clipped to [0,10].");
        //}

        //[TestMethod]
        //public void ClipInPlace_NoClippingNeeded_Test()
        //{
        //    // Arrange
        //    float[] data = { 2, 3, 4 };
        //    using var tensor = CreateTensor(data, 3);
        //    float min = 1f;
        //    float max = 5f;

        //    // Act
        //    tensor.ClipInPlace(min, max);

        //    // Assert
        //    float[] expected = { 2, 3, 4 };
        //    CollectionAssert.AreEqual(expected, tensor.ToArray(), "No clipping should be applied as all elements are within range.");
        //}

        //[TestMethod]
        //[ExpectedException(typeof(ObjectDisposedException))]
        //public void ClipInPlace_DisposedTensor_Test()
        //{
        //    // Arrange
        //    float[] data = { 1, 2, 3 };
        //    Tensor<float> tensor = CreateTensor(data, 3);
        //    tensor.Dispose();

        //    // Act
        //    tensor.ClipInPlace(0f, 2f);

        //    // Assert is handled by ExpectedException
        //}

        //#endregion

        //#region Clip Tests

        //[TestMethod]
        //public void Clip_WithinRange_Test()
        //{
        //    // Arrange
        //    float[] data = { 1, 2, 3, 4, 5 };
        //    using var tensor = CreateTensor(data, 5);
        //    float min = 2f;
        //    float max = 4f;

        //    // Act
        //    var result = tensor.Clip(min, max);

        //    // Assert
        //    float[] expected = { 2, 2, 3, 4, 4 };
        //    CollectionAssert.AreEqual(expected, result.ToArray(), "Clipped tensor should have elements within [2,4].");
        //    // Ensure original tensor remains unchanged
        //    CollectionAssert.AreEqual(data, tensor.ToArray(), "Original tensor should remain unchanged after Clip.");
        //}

        //[TestMethod]
        //public void Clip_OutOfRange_Test()
        //{
        //    // Arrange
        //    float[] data = { -10, 0, 10, 20, 30 };
        //    using var tensor = CreateTensor(data, 5);
        //    float min = 0f;
        //    float max = 20f;

        //    // Act
        //    var result = tensor.Clip(min, max);

        //    // Assert
        //    float[] expected = { 0, 0, 10, 20, 20 };
        //    CollectionAssert.AreEqual(expected, result.ToArray(), "Clipped tensor should have elements within [0,20].");
        //    // Ensure original tensor remains unchanged
        //    CollectionAssert.AreEqual(data, tensor.ToArray(), "Original tensor should remain unchanged after Clip.");
        //}

        //[TestMethod]
        //public void Clip_NoClippingNeeded_Test()
        //{
        //    // Arrange
        //    float[] data = { 2, 3, 4 };
        //    using var tensor = CreateTensor(data, 3);
        //    float min = 1f;
        //    float max = 5f;

        //    // Act
        //    var result = tensor.Clip(min, max);

        //    // Assert
        //    float[] expected = { 2, 3, 4 };
        //    CollectionAssert.AreEqual(expected, result.ToArray(), "Clipped tensor should be identical as no clipping is needed.");
        //    // Ensure original tensor remains unchanged
        //    CollectionAssert.AreEqual(data, tensor.ToArray(), "Original tensor should remain unchanged after Clip.");
        //}

        //[TestMethod]
        //[ExpectedException(typeof(ObjectDisposedException))]
        //public void Clip_DisposedTensor_Test()
        //{
        //    // Arrange
        //    float[] data = { 1, 2, 3 };
        //    Tensor<float> tensor = CreateTensor(data, 3);
        //    tensor.Dispose();

        //    // Act
        //    var result = tensor.Clip(0f, 2f);

        //    // Assert is handled by ExpectedException
        //}

        //#endregion

        //#region Gather Tests

        //[TestMethod]
        //public void Gather_SingleAxis_Test()
        //{
        //    // Arrange
        //    // Tensor shape: (4,)
        //    // Data: [10, 20, 30, 40]
        //    float[] data = { 10, 20, 30, 40 };
        //    using var tensor = CreateTensor(data, 4);

        //    // Act
        //    // Gather elements at indices [0, 2]
        //    var result = tensor.Gather(new int[] { 0, 2 });

        //    // Assert
        //    float[] expected = { 10, 30 };
        //    CollectionAssert.AreEqual(expected, result.ToArray(), "Gather should retrieve elements at indices 0 and 2.");
        //}

        //[TestMethod]
        //public void Gather_MultipleIndices_Test()
        //{
        //    // Arrange
        //    // Tensor shape: (3, 3)
        //    // Data:
        //    // [1, 2, 3]
        //    // [4, 5, 6]
        //    // [7, 8, 9]
        //    float[] data = { 1, 2, 3, 4, 5, 6, 7, 8, 9 };
        //    using var tensor = CreateTensor(data, 3, 3);

        //    // Act
        //    // Gather rows at indices [0, 2], resulting shape should be (2,3)
        //    var result = tensor.Gather(new int[] { 0, 2 });

        //    // Assert
        //    float[] expected = { 1, 2, 3, 7, 8, 9 };
        //    CollectionAssert.AreEqual(expected, result.ToArray(), "Gather should retrieve the first and third rows.");
        //}

        //[TestMethod]
        //public void Gather_InvalidIndices_Test()
        //{
        //    // Arrange
        //    // Tensor shape: (3,)
        //    // Data: [1, 2, 3]
        //    float[] data = { 1, 2, 3 };
        //    using var tensor = CreateTensor(data, 3);

        //    // Act & Assert
        //    // Attempt to gather elements at indices [0, 3] which is out of bounds
        //    var exception = Assert.ThrowsException<ArgumentOutOfRangeException>(() =>
        //    {
        //        var temp = tensor.Gather(new int[] { 0, 3 });
        //    }, "Gathering with out-of-bounds indices should throw ArgumentOutOfRangeException.");

        //    // Optional: Verify the exception message contains the correct index
        //    StringAssert.Contains(exception.Message, "Index 3 is out of bounds");
        //}

        ////public void Gather_InvalidIndices_Test()
        ////{
        ////    // Arrange
        ////    // Tensor shape: (3,)
        ////    // Data: [1, 2, 3]
        ////    float[] data = { 1, 2, 3 };
        ////    using var tensor = CreateTensor(data, 3);

        ////    // Act
        ////    // Attempt to gather with an out-of-bounds index
        ////    var result = tensor.Gather(new int[] { 0, 3 }); // Index 3 is invalid

        ////    // Assert is handled by Assert methods below
        ////    // Since Gather does not have explicit error handling in the provided code,
        ////    // it might result in unexpected behavior or errors during Array.Copy.
        ////    // Thus, wrap in a try-catch to assert that an exception is thrown.
        ////    Assert.ThrowsException<ArgumentOutOfRangeException>(() =>
        ////    {
        ////        var temp = tensor.Gather(new int[] { 0, 3 });
        ////    }, "Gathering with out-of-bounds indices should throw ArgumentOutOfRangeException.");
        ////}

        //[TestMethod]
        //[ExpectedException(typeof(InvalidOperationException))]
        //public void Gather_ScalarTensor_Test()
        //{
        //    // Arrange
        //    // Scalar tensor
        //    using var tensor = new Tensor<float>(42f);

        //    // Act
        //    var result = tensor.Gather(new int[] { 0 }); // Invalid operation on scalar tensor

        //    // Assert is handled by ExpectedException
        //}

        //[TestMethod]
        //[ExpectedException(typeof(ObjectDisposedException))]
        //public void Gather_DisposedTensor_Test()
        //{
        //    // Arrange
        //    float[] data = { 1, 2, 3 };
        //    Tensor<float> tensor = CreateTensor(data, 3);
        //    tensor.Dispose();

        //    // Act
        //    var result = tensor.Gather(new int[] { 0, 1 });

        //    // Assert is handled by ExpectedException
        //}

        [TestMethod]
        public void Max_Min_OnSlicedView_RespectOffset()
        {
            var tensor = new Tensor<float>(new float[] { 1, 2, 3, 4, 5, 6 }, new int[] { 2, 3 });
            var secondRow = tensor.Slice((Start: 1, End: 2, Step: (int?)null), (Start: 0, End: 3, Step: (int?)null));

            Assert.AreEqual(6.0f, secondRow.Max());
            Assert.AreEqual(4.0f, secondRow.Min());
        }

        [TestMethod]
        public void Clip_OnSlicedView_RespectsOffsetAndValues()
        {
            var tensor = new Tensor<float>(new float[] { 1, 2, 3, 4, 5, 6 }, new int[] { 2, 3 });
            var secondRow = tensor.Slice((Start: 1, End: 2, Step: (int?)null), (Start: 0, End: 3, Step: (int?)null));

            var clipped = secondRow.Clip(4.5f, 5.5f);

            Assert.AreEqual(4.5f, clipped[0, 0]);
            Assert.AreEqual(5.0f, clipped[0, 1]);
            Assert.AreEqual(5.5f, clipped[0, 2]);
        }

        [TestMethod]
        public void Clamp_OnSlicedView_RespectsOffsetAndValues()
        {
            var tensor = new Tensor<float>(new float[] { 1, 2, 3, 4, 5, 6 }, new int[] { 2, 3 });
            var secondRow = tensor.Slice((Start: 1, End: 2, Step: (int?)null), (Start: 0, End: 3, Step: (int?)null));

            var clamped = secondRow.Clamp(4.5f, 5.5f);

            Assert.AreEqual(4.5f, clamped[0, 0]);
            Assert.AreEqual(5.0f, clamped[0, 1]);
            Assert.AreEqual(5.5f, clamped[0, 2]);
        }

        //#endregion
    }
}


