using HyperMath.src.Core.Tensor;
using System;
using System.Collections.Generic;
using System.Linq;
using System.Text;
using System.Threading.Tasks;

namespace HyperTesting.HyperMathTest.Tensor
{
    [TestClass]
    public class TensorArithemticTest
    {
        [TestMethod]
        public void Test_ElementWise_Add()
        {
            // Arrange
            float[] dataA = { 1.0f, 2.0f, 3.0f };
            float[] dataB = { 4.0f, 5.0f, 6.0f };
            Tensor<float> tensorA = new Tensor<float>(dataA, new int[] { 3 });
            Tensor<float> tensorB = new Tensor<float>(dataB, new int[] { 3 });

            // Act
            Tensor<float> result = tensorA.Add(tensorB);

            // Assert
            float[] expected = { 5.0f, 7.0f, 9.0f };
            for (int i = 0; i < expected.Length; i++)
            {
                Assert.AreEqual(expected[i], result[i]);
            }
        }

        [TestMethod]
        public void Test_ElementWise_Subtract()
        {
            // Arrange
            float[] dataA = { 5.0f, 7.0f, 9.0f };
            float[] dataB = { 4.0f, 5.0f, 6.0f };
            Tensor<float> tensorA = new Tensor<float>(dataA, new int[] { 3 });
            Tensor<float> tensorB = new Tensor<float>(dataB, new int[] { 3 });

            // Act
            Tensor<float> result = tensorA.Subtract(tensorB);

            // Assert
            float[] expected = { 1.0f, 2.0f, 3.0f };
            for (int i = 0; i < expected.Length; i++)
            {
                Assert.AreEqual(expected[i], result[i]);
            }
        }

        [TestMethod]
        public void Test_ElementWise_Multiply()
        {
            // Arrange
            float[] dataA = { 1.0f, 2.0f, 3.0f };
            float[] dataB = { 4.0f, 5.0f, 6.0f };
            Tensor<float> tensorA = new Tensor<float>(dataA, new int[] { 3 });
            Tensor<float> tensorB = new Tensor<float>(dataB, new int[] { 3 });

            // Act
            Tensor<float> result = tensorA.Multiply(tensorB);

            // Assert
            float[] expected = { 4.0f, 10.0f, 18.0f };
            for (int i = 0; i < expected.Length; i++)
            {
                Assert.AreEqual(expected[i], result[i], 1e-6);
            }
        }

        [TestMethod]
        public void Test_ElementWise_Divide()
        {
            // Arrange
            float[] dataA = { 4.0f, 10.0f, 18.0f };
            float[] dataB = { 2.0f, 2.0f, 3.0f };
            Tensor<float> tensorA = new Tensor<float>(dataA, new int[] { 3 });
            Tensor<float> tensorB = new Tensor<float>(dataB, new int[] { 3 });

            // Act
            Tensor<float> result = tensorA.Divide(tensorB);

            // Assert
            float[] expected = { 2.0f, 5.0f, 6.0f };
            for (int i = 0; i < expected.Length; i++)
            {
                Assert.AreEqual(expected[i], result[i], 1e-6);
            }
        }

        [TestMethod]
        public void Test_ElementWise_Broadcasting()
        {
            // Arrange
            float[] dataA = { 1.0f, 2.0f, 3.0f };
            float[] dataB = { 2.0f };
            Tensor<float> tensorA = new Tensor<float>(dataA, new int[] { 3 });
            Tensor<float> tensorB = new Tensor<float>(dataB, new int[] { 1 });

            // Act
            Tensor<float> result = tensorA.Multiply(tensorB);

            // Assert
            float[] expected = { 2.0f, 4.0f, 6.0f };
            for (int i = 0; i < expected.Length; i++)
            {
                Assert.AreEqual(expected[i], result[i], 1e-6);
            }
        }

        [TestMethod]
        public void Test_Scalar_AddScalar()
        {
            // Arrange
            float[] data = { 1.0f, 2.0f, 3.0f };
            Tensor<float> tensor = new Tensor<float>(data, new int[] { 3 });
            float scalar = 5.0f;

            // Act
            Tensor<float> result = tensor.AddScalar(scalar);

            // Assert
            float[] expected = { 6.0f, 7.0f, 8.0f };
            for (int i = 0; i < expected.Length; i++)
            {
                Assert.AreEqual(expected[i], result[i], 1e-6);
            }
        }

        [TestMethod]
        public void Test_Scalar_SubtractScalar()
        {
            // Arrange
            float[] data = { 6.0f, 7.0f, 8.0f };
            Tensor<float> tensor = new Tensor<float>(data, new int[] { 3 });
            float scalar = 5.0f;

            // Act
            Tensor<float> result = tensor.SubtractScalar(scalar);

            // Assert
            float[] expected = { 1.0f, 2.0f, 3.0f };
            for (int i = 0; i < expected.Length; i++)
            {
                Assert.AreEqual(expected[i], result[i], 1e-6);
            }
        }

        [TestMethod]
        public void Test_Scalar_MultiplyScalar()
        {
            // Arrange
            float[] data = { 1.0f, 2.0f, 3.0f };
            Tensor<float> tensor = new Tensor<float>(data, new int[] { 3 });
            float scalar = 2.0f;

            // Act
            Tensor<float> result = tensor.MultiplyScalar(scalar);

            // Assert
            float[] expected = { 2.0f, 4.0f, 6.0f };
            for (int i = 0; i < expected.Length; i++)
            {
                Assert.AreEqual(expected[i], result[i], 1e-6);
            }
        }

        [TestMethod]
        public void Test_Scalar_DivideScalar()
        {
            // Arrange
            float[] data = { 4.0f, 8.0f, 12.0f };
            Tensor<float> tensor = new Tensor<float>(data, new int[] { 3 });
            float scalar = 2.0f;

            // Act
            Tensor<float> result = tensor.DivideScalar(scalar);

            // Assert
            float[] expected = { 2.0f, 4.0f, 6.0f };
            for (int i = 0; i < expected.Length; i++)
            {
                Assert.AreEqual(expected[i], result[i], 1e-6);
            }
        }

        [TestMethod]
        public void Test_InPlace_AddInPlace()
        {
            // Arrange
            float[] dataA = { 1.0f, 2.0f, 3.0f };
            float[] dataB = { 4.0f, 5.0f, 6.0f };
            Tensor<float> tensorA = new Tensor<float>(dataA, new int[] { 3 });
            Tensor<float> tensorB = new Tensor<float>(dataB, new int[] { 3 });

            // Act
            tensorA.AddInPlace(tensorB);

            // Assert
            float[] expected = { 5.0f, 7.0f, 9.0f };
            for (int i = 0; i < expected.Length; i++)
            {
                Assert.AreEqual(expected[i], tensorA[i], 1e-6);
            }
        }

        [TestMethod]
        public void Test_InPlace_SubtractInPlace()
        {
            // Arrange
            float[] dataA = { 5.0f, 7.0f, 9.0f };
            float[] dataB = { 1.0f, 2.0f, 3.0f };
            Tensor<float> tensorA = new Tensor<float>(dataA, new int[] { 3 });
            Tensor<float> tensorB = new Tensor<float>(dataB, new int[] { 3 });

            // Act
            tensorA.SubtractInPlace(tensorB);

            // Assert
            float[] expected = { 4.0f, 5.0f, 6.0f };
            for (int i = 0; i < expected.Length; i++)
            {
                Assert.AreEqual(expected[i], tensorA[i], 1e-6);
            }
        }

        [TestMethod]
        public void Test_InPlace_MultiplyInPlace()
        {
            // Arrange
            float[] dataA = { 2.0f, 3.0f, 4.0f };
            float[] dataB = { 5.0f, 6.0f, 7.0f };
            Tensor<float> tensorA = new Tensor<float>(dataA, new int[] { 3 });
            Tensor<float> tensorB = new Tensor<float>(dataB, new int[] { 3 });

            // Act
            tensorA.MultiplyInPlace(tensorB);

            // Assert
            float[] expected = { 10.0f, 18.0f, 28.0f };
            for (int i = 0; i < expected.Length; i++)
            {
                Assert.AreEqual(expected[i], tensorA[i], 1e-6);
            }
        }

        [TestMethod]
        public void Test_InPlace_DivideInPlace()
        {
            // Arrange
            float[] dataA = { 10.0f, 18.0f, 28.0f };
            float[] dataB = { 2.0f, 2.0f, 4.0f };
            Tensor<float> tensorA = new Tensor<float>(dataA, new int[] { 3 });
            Tensor<float> tensorB = new Tensor<float>(dataB, new int[] { 3 });

            // Act
            tensorA.DivideInPlace(tensorB);

            // Assert
            float[] expected = { 5.0f, 9.0f, 7.0f };
            for (int i = 0; i < expected.Length; i++)
            {
                Assert.AreEqual(expected[i], tensorA[i], 1e-6);
            }
        }

        [TestMethod]
        public void Test_Negate()
        {
            // Arrange
            float[] data = { 1.0f, -2.0f, 3.0f };
            Tensor<float> tensor = new Tensor<float>(data, new int[] { 3 });

            // Act
            Tensor<float> result = tensor.Negate();

            // Assert
            float[] expected = { -1.0f, 2.0f, -3.0f };
            for (int i = 0; i < expected.Length; i++)
            {
                Assert.AreEqual(expected[i], result[i], 1e-6);
            }
        }

        [TestMethod]
        public void Test_Reciprocal()
        {
            // Arrange
            float[] data = { 1.0f, 2.0f, 4.0f };
            Tensor<float> tensor = new Tensor<float>(data, new int[] { 3 });

            // Act
            Tensor<float> result = tensor.Reciprocal();

            // Assert
            float[] expected = { 1.0f, 0.5f, 0.25f };
            for (int i = 0; i < expected.Length; i++)
            {
                Assert.AreEqual(expected[i], result[i], 1e-6);
            }
        }

        [TestMethod]
        public void Test_Log()
        {
            // Arrange
            float[] data = { 1.0f, (float)Math.E, (float)Math.E * (float)Math.E };
            Tensor<float> tensor = new Tensor<float>(data, new int[] { 3 });

            // Act
            Tensor<float> result = tensor.Log();

            // Assert
            float[] expected = { 0.0f, 1.0f, 2.0f };
            for (int i = 0; i < expected.Length; i++)
            {
                Assert.AreEqual(expected[i], result[i], 1e-5);
            }
        }

        [TestMethod]
        public void Test_OneSubtract()
        {
            // Arrange
            float[] data = { 0.0f, 0.5f, 1.0f };
            Tensor<float> tensor = new Tensor<float>(data, new int[] { 3 });

            // Act
            Tensor<float> result = tensor.OneSubtract();

            // Assert
            float[] expected = { 1.0f, 0.5f, 0.0f };
            for (int i = 0; i < expected.Length; i++)
            {
                Assert.AreEqual(expected[i], result[i], 1e-6);
            }
        }

        [TestMethod]
        public void Test_MatMulSimple()
        {
            // Arrange
            float[] dataA = { 1, 2, 3, 4 }; // 2x2 matrix
            float[] dataB = { 5, 6, 7, 8 }; // 2x2 matrix
            Tensor<float> tensorA = new Tensor<float>(dataA, new int[] { 2, 2 });
            Tensor<float> tensorB = new Tensor<float>(dataB, new int[] { 2, 2 });

            // Act
            Tensor<float> result = tensorA.MatMulSimple(tensorB);

            // Assert
            float[] expected = { 19, 22, 43, 50 };
            for (int i = 0; i < expected.Length; i++)
            {
                Assert.AreEqual(expected[i], result.Data[i], 1e-6);
            }
        }

        [TestMethod]
        public void Test_MatMul_Vector()
        {
            // Arrange
            float[] dataA = { 1, 2, 3 }; // Vector of size 3
            float[] dataB = { 4, 5, 6 }; // Vector of size 3
            Tensor<float> tensorA = new Tensor<float>(dataA, new int[] { 3 });
            Tensor<float> tensorB = new Tensor<float>(dataB, new int[] { 3 });

            // Act
            Tensor<float> result = tensorA.MatMul(tensorB);

            // Assert
            // Result should be a scalar tensor with value 32 (dot product)
            Assert.AreEqual(0, result.Rank);
            Assert.AreEqual(32.0f, result.ScalarValue, 1e-6);
        }

        [TestMethod]
        public void Test_MatMul_MatrixVector()
        {
            // Arrange
            float[] dataA = { 1, 2, 3, 4, 5, 6 }; // 2x3 matrix
            float[] dataB = { 7, 8, 9 }; // Vector of size 3
            Tensor<float> tensorA = new Tensor<float>(dataA, new int[] { 2, 3 });
            Tensor<float> tensorB = new Tensor<float>(dataB, new int[] { 3 });

            // Act
            Tensor<float> result = tensorA.MatMul(tensorB);

            // Assert
            // Result should be a vector of size 2
            float[] expected = { 50.0f, 122.0f };
            Assert.AreEqual(1, result.Rank);
            for (int i = 0; i < expected.Length; i++)
            {
                Assert.AreEqual(expected[i], result[i], 1e-6);
            }
        }

        [TestMethod]
        public void Test_MatMul_BatchedMatrices()
        {
            // Arrange
            // Data for Tensor A
            float[] dataA = {
                // Batch 0
                1, 2,  // Row 0
                3, 4,  // Row 1
                // Batch 1
                5, 6,  // Row 0
                7, 8   // Row 1
            };

            // Data for Tensor B
            float[] dataB = {
                // Batch 0
                9, 10, // Row 0
                11,12, // Row 1
                // Batch 1
                13,14, // Row 0
                15,16  // Row 1
            };

            Tensor<float> tensorA = new Tensor<float>(dataA, new int[] { 2, 2, 2 }); // Shape: [batch, rows, cols]
            Tensor<float> tensorB = new Tensor<float>(dataB, new int[] { 2, 2, 2 }); // Shape: [batch, rows, cols]

            // Act
            Tensor<float> result = tensorA.MatMul(tensorB);

            // Assert
            float[] expected = {
                // Batch 0 Result
                31, 34, // Row 0
                71, 78, // Row 1
                // Batch 1 Result
                155,166, // Row 0
                211,226  // Row 1
            };

            Assert.AreEqual(3, result.Rank);
            CollectionAssert.AreEqual(new int[] { 2, 2, 2 }, result.Shape);

            // Verify the results
            for (int i = 0; i < expected.Length; i++)
            {
                Assert.AreEqual(expected[i], result.Data[i], 1e-6, $"Mismatch at index {i}");
            }
        }

        [TestMethod]
        [ExpectedException(typeof(InvalidOperationException))]
        public void Test_MatMul_InvalidDimensions()
        {
            // Arrange
            float[] dataA = { 1, 2 }; // Vector of size 2
            float[] dataB = { 3, 4, 5 }; // Vector of size 3
            Tensor<float> tensorA = new Tensor<float>(dataA, new int[] { 2 });
            Tensor<float> tensorB = new Tensor<float>(dataB, new int[] { 3 });

            // Act
            tensorA.MatMul(tensorB);

            // Assert is handled by ExpectedException
        }

        [TestMethod]
        public void Test_ElementWiseOperatorOverloads()
        {
            // Arrange
            float[] dataA = { 3.0f, 6.0f };
            float[] dataB = { 2.0f, 4.0f };
            Tensor<float> tensorA = new Tensor<float>(dataA, new int[] { 2 });
            Tensor<float> tensorB = new Tensor<float>(dataB, new int[] { 2 });

            // Act
            Tensor<float> resultAdd = tensorA + tensorB;
            Tensor<float> resultSub = tensorA - tensorB;
            Tensor<float> resultMul = tensorA * tensorB;
            Tensor<float> resultDiv = tensorA / tensorB;

            // Assert
            float[] expectedAdd = { 5.0f, 10.0f };
            float[] expectedSub = { 1.0f, 2.0f };
            float[] expectedMul = { 6.0f, 24.0f };
            float[] expectedDiv = { 1.5f, 1.5f };

            for (int i = 0; i < dataA.Length; i++)
            {
                Assert.AreEqual(expectedAdd[i], resultAdd[i], 1e-6);
                Assert.AreEqual(expectedSub[i], resultSub[i], 1e-6);
                Assert.AreEqual(expectedMul[i], resultMul[i], 1e-6);
                Assert.AreEqual(expectedDiv[i], resultDiv[i], 1e-6);
            }
        }

        [TestMethod]
        public void Test_ScalarOperatorOverloads()
        {
            // Arrange
            float[] data = { 3.0f, 6.0f };
            Tensor<float> tensor = new Tensor<float>(data, new int[] { 2 });
            float scalar = 2.0f;

            // Act
            Tensor<float> resultAdd = tensor + scalar;
            Tensor<float> resultSub = tensor - scalar;
            Tensor<float> resultMul = tensor * scalar;
            Tensor<float> resultDiv = tensor / scalar;

            // Assert
            float[] expectedAdd = { 5.0f, 8.0f };
            float[] expectedSub = { 1.0f, 4.0f };
            float[] expectedMul = { 6.0f, 12.0f };
            float[] expectedDiv = { 1.5f, 3.0f };

            for (int i = 0; i < data.Length; i++)
            {
                Assert.AreEqual(expectedAdd[i], resultAdd[i], 1e-6);
                Assert.AreEqual(expectedSub[i], resultSub[i], 1e-6);
                Assert.AreEqual(expectedMul[i], resultMul[i], 1e-6);
                Assert.AreEqual(expectedDiv[i], resultDiv[i], 1e-6);
            }
        }

        [TestMethod]
        public void Test_ScalarOperatorOverloads_Commutative()
        {
            // Arrange
            float[] data = { 3.0f, 6.0f };
            Tensor<float> tensor = new Tensor<float>(data, new int[] { 2 });
            float scalar = 2.0f;

            // Act
            Tensor<float> resultAdd = scalar + tensor;
            Tensor<float> resultMul = scalar * tensor;

            // Assert
            float[] expectedAdd = { 5.0f, 8.0f };
            float[] expectedMul = { 6.0f, 12.0f };

            for (int i = 0; i < data.Length; i++)
            {
                Assert.AreEqual(expectedAdd[i], resultAdd[i], 1e-6);
                Assert.AreEqual(expectedMul[i], resultMul[i], 1e-6);
            }
        }

        [TestMethod]
        public void Test_ScalarInPlaceOperations()
        {
            // Arrange
            float[] data = { 3.0f, 6.0f };
            Tensor<float> tensor = new Tensor<float>(data, new int[] { 2 });
            float scalar = 2.0f;

            // Act
            tensor.AddScalarInPlace(scalar);

            // Assert
            float[] expected = { 5.0f, 8.0f };
            for (int i = 0; i < data.Length; i++)
            {
                Assert.AreEqual(expected[i], tensor[i], 1e-6);
            }

            // Act
            tensor.MultiplyScalarInPlace(scalar);

            // Assert
            expected = new float[] { 10.0f, 16.0f };
            for (int i = 0; i < data.Length; i++)
            {
                Assert.AreEqual(expected[i], tensor[i], 1e-6);
            }
        }

        [TestMethod]
        public void Test_InPlace_AddInPlace_Broadcasting()
        {
            // Arrange
            float[] dataA = { 1.0f, 2.0f, 3.0f };
            float[] dataB = { 5.0f };
            Tensor<float> tensorA = new Tensor<float>(dataA, new int[] { 3 });
            Tensor<float> tensorB = new Tensor<float>(dataB, new int[] { 1 });

            // Act
            tensorA.AddInPlace(tensorB);

            // Assert
            float[] expected = { 6.0f, 7.0f, 8.0f };
            for (int i = 0; i < expected.Length; i++)
            {
                Assert.AreEqual(expected[i], tensorA[i], 1e-6);
            }
        }

        //#region Element Wise Operations Tests

        //[TestMethod]
        //public async Task ElementWiseOperation_Addition_SameShape()
        //{
        //    // Arrange
        //    var tensorA = new Tensor<float>(new float[] { 1, 2, 3, 4 }, new int[] { 2, 2 });
        //    var tensorB = new Tensor<float>(new float[] { 5, 6, 7, 8 }, new int[] { 2, 2 });
        //    Func<float, float, float> add = (x, y) => x + y;

        //    // Act
        //    var result = await tensorA.ElementWiseOperationAsync(tensorB, add);

        //    // Assert
        //    var expected = new float[] { 6, 8, 10, 12 };
        //    CollectionAssert.AreEqual(expected, result.Data.ToArray());
        //}

        //[TestMethod]
        //public async Task ElementWiseOperation_Multiplication_Broadcasting()
        //{
        //    // Arrange
        //    var tensorA = new Tensor<float>(new float[] { 1, 2, 3 }, new int[] { 3, 1 });
        //    var tensorB = new Tensor<float>(new float[] { 4, 5 }, new int[] { 1, 2 });
        //    Func<float, float, float> multiply = (x, y) => x * y;

        //    // Act
        //    var result = await tensorA.ElementWiseOperationAsync(tensorB, multiply);

        //    // Assert
        //    var expected = new float[]
        //    {
        //        1 * 4, 1 * 5, // First row
        //        2 * 4, 2 * 5, // Second row
        //        3 * 4, 3 * 5  // Third row
        //            };
        //    CollectionAssert.AreEqual(expected, result.Data.ToArray(), "Element-wise multiplication with broadcasting failed.");
        //    CollectionAssert.AreEqual(new int[] { 3, 2 }, result.Shape.ToArray(), "Result shape mismatch after broadcasting.");
        //}

        //[TestMethod]
        //[ExpectedException(typeof(InvalidOperationException))]
        //public async Task ElementWiseOperation_IncompatibleShapes_ThrowsException()
        //{
        //    // Arrange
        //    var tensorA = new Tensor<float>(new float[] { 1, 2, 3, 4 }, new int[] { 2, 2 });
        //    var tensorB = new Tensor<float>(new float[] { 5, 6, 7 }, new int[] { 3 });
        //    Func<float, float, float> add = (x, y) => x + y;

        //    // Act & Assert
        //    await Assert.ThrowsExceptionAsync<InvalidOperationException>(() => tensorA.ElementWiseOperationAsync(tensorB, add));
        //}

        //[TestMethod]
        //public async Task ElementWiseOperation_EmptyTensors()
        //{
        //    // Arrange
        //    var tensorA = new Tensor<float>(new float[] { }, new int[] { 0 });
        //    var tensorB = new Tensor<float>(new float[] { }, new int[] { 0 });
        //    Func<float, float, float> add = (x, y) => x + y;

        //    // Act
        //    var result = await tensorA.ElementWiseOperationAsync(tensorB, add);

        //    // Assert
        //    Assert.AreEqual(0, result.Data.Length);
        //    CollectionAssert.AreEqual(new int[] { 0 }, result.Shape.ToArray());
        //}

        //[TestMethod]
        //public void ElementWiseOperation_InPlaceOperation()
        //{
        //    // Arrange
        //    var tensorA = new Tensor<float>(new float[] { 1, 2, 3, 4 }, new int[] { 2, 2 });
        //    var tensorB = new Tensor<float>(new float[] { 5, 6, 7, 8 }, new int[] { 2, 2 });
        //    Func<float, float, float> subtract = (x, y) => x - y;

        //    // Act
        //    tensorA.ElementWiseInPlaceOperation(tensorB, subtract);

        //    // Assert
        //    var expected = new float[] { -4, -4, -4, -4 };
        //    CollectionAssert.AreEqual(expected, tensorA.Data.ToArray());
        //}

        //[TestMethod]
        //public async Task ElementWiseOperation_UnsupportedOperation_Fallback()
        //{
        //    // Arrange
        //    var tensorA = new Tensor<float>(new float[] { 1, 2, 3 }, new int[] { 3 });
        //    var tensorB = new Tensor<float>(new float[] { 4, 5, 6 }, new int[] { 3 });
        //    // Define an unsupported operation (e.g., max)
        //    Func<float, float, float> maxOp = (x, y) => Math.Max(x, y);

        //    // Act
        //    var result = await tensorA.ElementWiseOperationAsync(tensorB, maxOp);

        //    // Assert
        //    var expected = new float[] { 4, 5, 6 };
        //    CollectionAssert.AreEqual(expected, result.Data.ToArray());
        //}

        //#endregion

        //#region Scalar Operations Tests
        //[TestMethod]
        //public async Task ScalarOperation_MultiplyByScalar()
        //{
        //    // Arrange
        //    var tensor = new Tensor<float>(new float[] { 1, 2, 3, 4 }, new int[] { 2, 2 });
        //    Func<float, float> multiply = x => x * 2;

        //    // Act
        //    var result = await tensor.ScalarOperationAsync(multiply);

        //    // Assert
        //    var expected = new float[] { 2, 4, 6, 8 };
        //    CollectionAssert.AreEqual(expected, result.Data.ToArray());
        //}

        //[TestMethod]
        //public void ScalarInPlaceOperation_SubtractScalar()
        //{
        //    // Arrange
        //    var tensor = new Tensor<float>(new float[] { 5, 6, 7, 8 }, new int[] { 2, 2 });

        //    // Act
        //    tensor.SubtractScalarInPlace(3);

        //    // Assert
        //    var expected = new float[] { 2, 3, 4, 5 };
        //    CollectionAssert.AreEqual(expected, tensor.Data.ToArray());
        //}

        //[TestMethod]
        //public async Task ScalarOperation_EmptyTensor()
        //{
        //    // Arrange
        //    var tensor = new Tensor<float>(new float[] { }, new int[] { 0 });
        //    Func<float, float> negate = x => -x;

        //    // Act
        //    var result = await tensor.ScalarOperationAsync(negate);

        //    // Assert
        //    Assert.AreEqual(0, result.Data.Length);
        //    CollectionAssert.AreEqual(new int[] { 0 }, result.Shape.ToArray());
        //}

        //[TestMethod]
        //public void ScalarOperation_InPlace_DivideScalar()
        //{
        //    // Arrange
        //    var tensor = new Tensor<float>(new float[] { 10, 20, 30, 40 }, new int[] { 2, 2 });

        //    // Act
        //    tensor.DivideScalarInPlace(10);

        //    // Assert
        //    var expected = new float[] { 1, 2, 3, 4 };
        //    CollectionAssert.AreEqual(expected, tensor.Data.ToArray());
        //}

        //[TestMethod]
        //public async Task ScalarOperation_Negation()
        //{
        //    // Arrange
        //    var tensor = new Tensor<float>(new float[] { -1, 2, -3, 4 }, new int[] { 2, 2 });
        //    Func<float, float> negate = x => -x;

        //    // Act
        //    var result = await tensor.ScalarOperationAsync(negate);

        //    // Assert
        //    var expected = new float[] { 1, -2, 3, -4 };
        //    CollectionAssert.AreEqual(expected, result.Data.ToArray());
        //}

        //#endregion

        //#region MatMul Tests

        //[TestMethod]
        //public void MatMulBatchOffset_SimpleBatch()
        //{
        //    // Arrange
        //    var tensorA = new Tensor<float>(new float[]
        //    {
        //        1, 2,
        //        3, 4
        //    }, new int[] { 1, 2, 2 });

        //    var tensorB = new Tensor<float>(new float[]
        //    {
        //        5, 6,
        //        7, 8
        //    }, new int[] { 1, 2, 2 });

        //    // Act
        //    var result = tensorA.MatMulBatchOffset(tensorB);

        //    // Assert
        //    var expected = new float[]
        //    {
        //        1*5 + 2*7, 1*6 + 2*8,
        //        3*5 + 4*7, 3*6 + 4*8
        //    };
        //    CollectionAssert.AreEqual(expected, result.Data.ToArray());
        //    CollectionAssert.AreEqual(new int[] { 1, 2, 2 }, result.Shape.ToArray());
        //}

        //[TestMethod]
        //public void MatMulBatchOffset_MismatchedBatchShapes_ThrowsException()
        //{
        //    // Arrange
        //    var tensorA = new Tensor<float>(new float[]
        //    {
        //        1, 2,
        //        3, 4
        //    }, new int[] { 2, 2 });

        //    var tensorB = new Tensor<float>(new float[]
        //    {
        //        5, 6,
        //        7, 8
        //    }, new int[] { 3, 2 });

        //    // Act & Assert
        //    Assert.ThrowsException<InvalidOperationException>(() => tensorA.MatMulBatchOffset(tensorB));
        //}

        //[TestMethod]
        //public void MatMulStrassen_ValidMultiplication()
        //{
        //    // Arrange
        //    var tensorA = new Tensor<float>(new float[]
        //    {
        //        1, 2, 3, 4
        //    }, new int[] { 2, 2 });

        //    var tensorB = new Tensor<float>(new float[]
        //    {
        //        5, 6,
        //        7, 8
        //    }, new int[] { 2, 2 });

        //    // Act
        //    var result = tensorA.MatMulStrassen(tensorB);

        //    // Assert
        //    var expected = new float[]
        //    {
        //        1*5 + 2*7, 1*6 + 2*8,
        //        3*5 + 4*7, 3*6 + 4*8
        //    };
        //    CollectionAssert.AreEqual(expected, result.Data.ToArray());
        //}

        //[TestMethod]
        //public void MatMulStrassen_NonSquareMatrix_ThrowsException()
        //{
        //    // Arrange
        //    var tensorA = new Tensor<float>(new float[]
        //    {
        //        1, 2, 3,
        //        4, 5, 6
        //    }, new int[] { 2, 3 });

        //    var tensorB = new Tensor<float>(new float[]
        //    {
        //        7, 8,
        //        9, 10,
        //        11, 12
        //    }, new int[] { 3, 2 });

        //    // Act
        //    var result = tensorA.MatMulStrassen(tensorB);

        //    // Assert
        //    var expected = new float[]
        //    {
        //        1*7 + 2*9 + 3*11, 1*8 + 2*10 + 3*12,
        //        4*7 + 5*9 + 6*11, 4*8 + 5*10 + 6*12
        //    };
        //    CollectionAssert.AreEqual(expected, result.Data.ToArray());
        //}

        //[TestMethod]
        //public void MatMulStrassen_IncompatibleDimensions_ThrowsException()
        //{
        //    // Arrange
        //    var tensorA = new Tensor<float>(new float[]
        //    {
        //        1, 2,
        //        3, 4
        //    }, new int[] { 2, 2 });

        //    var tensorB = new Tensor<float>(new float[]
        //    {
        //        5, 6, 7
        //    }, new int[] { 1, 3 });

        //    // Act & Assert
        //    Assert.ThrowsException<InvalidOperationException>(() => tensorA.MatMulStrassen(tensorB));
        //}

        //[TestMethod]
        //public void MatMulBatchOffset_LargeBatch_Performance()
        //{
        //    // This test checks functionality with a larger batch size
        //    // Not focused on performance but ensures correctness

        //    // Arrange
        //    int batchSize = 100;
        //    var dataA = Enumerable.Range(1, batchSize * 4).Select(i => (float)i).ToArray();
        //    var dataB = Enumerable.Range(1, batchSize * 4).Select(i => (float)i).ToArray();

        //    var tensorA = new Tensor<float>(dataA, new int[] { batchSize, 2, 2 });
        //    var tensorB = new Tensor<float>(dataB, new int[] { batchSize, 2, 2 });

        //    // Act
        //    var result = tensorA.MatMulBatchOffset(tensorB);

        //    // Assert
        //    for (int b = 0; b < batchSize; b++)
        //    {
        //        int offset = b * 4;
        //        float a11 = dataA[offset];
        //        float a12 = dataA[offset + 1];
        //        float a21 = dataA[offset + 2];
        //        float a22 = dataA[offset + 3];

        //        float b11 = dataB[offset];
        //        float b12 = dataB[offset + 1];
        //        float b21 = dataB[offset + 2];
        //        float b22 = dataB[offset + 3];

        //        float c11 = a11 * b11 + a12 * b21;
        //        float c12 = a11 * b12 + a12 * b22;
        //        float c21 = a21 * b11 + a22 * b21;
        //        float c22 = a21 * b12 + a22 * b22;

        //        Assert.AreEqual(c11, result[offset], $"Batch {b} c11 mismatch.");
        //        Assert.AreEqual(c12, result[offset + 1], $"Batch {b} c12 mismatch.");
        //        Assert.AreEqual(c21, result[offset + 2], $"Batch {b} c21 mismatch.");
        //        Assert.AreEqual(c22, result[offset + 3], $"Batch {b} c22 mismatch.");
        //    }
        //}

        //#endregion

        //#region Convolution Tests

        //[TestMethod]
        //public async Task Convolve_ValidPadding()
        //{
        //    // Arrange
        //    var input = new Tensor<float>(new float[]
        //    {
        //        1, 2, 3,
        //        4, 5, 6,
        //        7, 8, 9
        //    }, new int[] { 3, 3 });

        //    var kernel = new Tensor<float>(new float[]
        //    {
        //        1, 0,
        //        0, -1
        //    }, new int[] { 2, 2 });

        //    // Act
        //    var result = await input.ConvolveAsync(kernel, PaddingType.Valid);

        //    // Assert
        //    var expected = new float[]
        //    {
        //        1*1 + 2*0 + 4*0 + 5*(-1), // (1*1 + 2*0 + 4*0 + 5*(-1)) = 1 -5 = -4
        //        2*1 + 3*0 + 5*0 + 6*(-1), // 2 -6 = -4
        //        4*1 + 5*0 + 7*0 + 8*(-1), // 4 -8 = -4
        //        5*1 + 6*0 + 8*0 + 9*(-1)  // 5 -9 = -4
        //    };
        //    CollectionAssert.AreEqual(expected, result.Data.ToArray());
        //    CollectionAssert.AreEqual(new int[] { 2, 2 }, result.Shape.ToArray());
        //}

        //[TestMethod]
        //public async Task Convolve_SamePadding()
        //{
        //    // Arrange
        //    var input = new Tensor<float>(new float[]
        //    {
        //        1, 2, 3,
        //        4, 5, 6,
        //        7, 8, 9
        //    }, new int[] { 3, 3 });

        //    var kernel = new Tensor<float>(new float[]
        //    {
        //        1, 0,
        //        0, -1
        //    }, new int[] { 2, 2 });

        //    // Act
        //    var result = await input.ConvolveAsync(kernel, PaddingType.Same);

        //    // Assert
        //    var expected = new float[]
        //    {
        //        (0 *1 + 0*0 + 0*0 +1*(-1)), // Top-left corner (with padding)
        //        (0*1 +1*0 +0*0 +2*(-1)),
        //        (0*1 +0*0 +0*0 +3*(-1)),

        //        (0*1 +4*0 +0*0 +5*(-1)),
        //        (1*1 +5*0 +4*0 +6*(-1)),
        //        (2*1 +6*0 +5*0 +0*(-1)),

        //        (0*1 +7*0 +0*0 +8*(-1)),
        //        (4*1 +8*0 +7*0 +9*(-1)),
        //        (5*1 +9*0 +8*0 +0*(-1))
        //    };
        //    CollectionAssert.AreEqual(expected, result.Data.ToArray());
        //    CollectionAssert.AreEqual(new int[] { 3, 3 }, result.Shape.ToArray());
        //}

        //[TestMethod]
        //public async Task Convolve_EmptyKernel_ThrowsException()
        //{
        //    // Arrange
        //    var input = new Tensor<float>(new float[] { 1, 2, 3 }, new int[] { 3 });
        //    var kernel = new Tensor<float>(new float[] { }, new int[] { 0 });

        //    // Act & Assert
        //    await Assert.ThrowsExceptionAsync<InvalidOperationException>(() => input.ConvolveAsync(kernel));
        //}

        //[TestMethod]
        //public async Task Convolve_KernelLargerThanInput_ValidPadding()
        //{
        //    // Arrange
        //    var input = new Tensor<float>(new float[] { 1, 2, 3 }, new int[] { 1, 3 });
        //    var kernel = new Tensor<float>(new float[] { 1, 0, -1, 2 }, new int[] { 2, 2 });

        //    // Act
        //    var result = await input.ConvolveAsync(kernel, PaddingType.Valid);

        //    // Assert
        //    // Only one valid position where kernel fits:
        //    // [1, 2
        //    //  ___ ]
        //    // Result size 0 since kernel is larger than input in height
        //    // Depending on implementation, it might throw or return empty
        //    Assert.AreEqual(0, result.Data.Length);
        //    CollectionAssert.AreEqual(new int[] { 0, 2 }, result.Shape.ToArray());
        //}

        //[TestMethod]
        //public void Convolve_InvalidRank_ThrowsException()
        //{
        //    // Arrange
        //    var input = new Tensor<float>(new float[] { 1 }, new int[] { });
        //    var kernel = new Tensor<float>(new float[] { 1 }, new int[] { });

        //    // Act & Assert
        //    Assert.ThrowsException<InvalidOperationException>(() => input.Convolve(kernel));
        //}

        //[TestMethod]
        //public async Task Convolve_FullPadding()
        //{
        //    // Arrange
        //    var input = new Tensor<float>(new float[]
        //    {
        //        1, 2, 3,
        //        4, 5, 6,
        //        7, 8, 9
        //    }, new int[] { 3, 3 });

        //    var kernel = new Tensor<float>(new float[]
        //    {
        //        1, 1, 1,
        //        1, 1, 1,
        //        1, 1, 1
        //    }, new int[] { 3, 3 });

        //    // Act
        //    var result = await input.ConvolveAsync(kernel, PaddingType.Same);

        //    // Assert
        //    var expected = new float[]
        //    {
        //        1+2+3 +4+5+6 +7+8+9, // Simplistic example; actual convolution depends on kernel alignment
        //        // Adjust according to actual convolution implementation
        //    };
        //    // This test is illustrative; adjust expected values based on convolution specifics
        //    // For brevity, not fully implemented
        //}

        //#endregion

        //#region Decomposition Tests

        ////[TestMethod]
        ////public void QRDecomposition_SquareMatrix()
        ////{
        ////    // Arrange
        ////    var matrix = new Tensor<float>(new float[]
        ////    {
        ////        12, -51,   4,
        ////        6, 167, -68,
        ////        -4, 24, -41
        ////    }, new int[] { 3, 3 });

        ////    // Act
        ////    var (Q, R) = matrix.QRDecomposition();

        ////    // Assert
        ////    // Verify that Q * R approximates the original matrix
        ////    var reconstructed = Q.MatMul(R);
        ////    for (int i = 0; i < matrix.Data.Length; i++)
        ////    {
        ////        Assert.AreEqual(matrix.Data[i], reconstructed.Data[i], 1e-3, $"Element {i} mismatch.");
        ////    }

        ////    // Additional checks can include orthogonality of Q
        ////    var identity = Q.MatMul(Q.Transpose());
        ////    for (int i = 0; i < identity.Data.Length; i++)
        ////    {
        ////        if (i % identity.Shape[1] == i / identity.Shape[1])
        ////            Assert.AreEqual(1.0f, identity.Data[i], 1e-3, $"Identity diagonal element {i} mismatch.");
        ////        else
        ////            Assert.AreEqual(0.0f, identity.Data[i], 1e-3, $"Identity off-diagonal element {i} mismatch.");
        ////    }
        ////}

        ////[TestMethod]
        ////public void QRDecomposition_RectangularMatrix()
        ////{
        ////    // Arrange
        ////    var matrix = new Tensor<float>(new float[]
        ////    {
        ////        1, 2,
        ////        3, 4,
        ////        5, 6
        ////    }, new int[] { 3, 2 });

        ////    // Act
        ////    var (Q, R) = matrix.QRDecomposition();

        ////    // Assert
        ////    // Verify that Q * R approximates the original matrix
        ////    var reconstructed = Q.MatMul(R);
        ////    for (int i = 0; i < matrix.Data.Length; i++)
        ////    {
        ////        Assert.AreEqual(matrix.Data[i], reconstructed.Data[i], 1e-3, $"Element {i} mismatch.");
        ////    }

        ////    // Q should have orthonormal columns
        ////    var identity = Q.Transpose().MatMul(Q);
        ////    for (int i = 0; i < identity.Data.Length; i++)
        ////    {
        ////        if (i % identity.Shape[1] == i / identity.Shape[1])
        ////            Assert.AreEqual(1.0f, identity.Data[i], 1e-3, $"Identity diagonal element {i} mismatch.");
        ////        else
        ////            Assert.AreEqual(0.0f, identity.Data[i], 1e-3, $"Identity off-diagonal element {i} mismatch.");
        ////    }
        ////}

        //[TestMethod]
        //public void QRDecomposition_SingularMatrix_ThrowsException()
        //{
        //    // Arrange
        //    var matrix = new Tensor<float>(new float[]
        //    {
        //        1, 2,
        //        2, 4
        //    }, new int[] { 2, 2 });

        //    // Act
        //    // Depending on implementation, QR decomposition might handle it or throw
        //    // Here, we assume it handles and produces a valid Q and R
        //    var (Q, R) = matrix.QRDecomposition();

        //    // Assert
        //    // Verify that Q * R approximates the original matrix
        //    var reconstructed = Q.MatMul(R);
        //    for (int i = 0; i < matrix.Data.Length; i++)
        //    {
        //        Assert.AreEqual(matrix.Data[i], reconstructed.Data[i], 1e-3, $"Element {i} mismatch.");
        //    }
        //}

        //[TestMethod]
        //public void QRDecomposition_InvalidRank_ThrowsException()
        //{
        //    // Arrange
        //    var tensor = new Tensor<float>(new float[] { 1 }, new int[] { });

        //    // Act & Assert
        //    Assert.ThrowsException<InvalidOperationException>(() => tensor.QRDecomposition());
        //}

        //#endregion

        //#region AdvancedOperationsTests

        //[TestMethod]
        //public async Task LogSumExp_SingleAxis()
        //{
        //    // Arrange
        //    var tensor = new Tensor<float>(new float[]
        //    {
        //        1, 2,
        //        3, 4
        //    }, new int[] { 2, 2 });

        //    // Act
        //    var result = tensor.LogSumExp(axis: 1, keepDims: false);

        //    // Assert
        //    // For each row, log(sum(exp(x_i - max)), then add max
        //    // Row 1: max=2, sum=exp(1-2) + exp(2-2) = e^{-1} + 1 ≈ 1.3679
        //    // log_sum_exp = 2 + log(1.3679) ≈ 2 + 0.3133 = 2.3133
        //    // Row 2: max=4, sum=exp(3-4) + exp(4-4) = e^{-1} + 1 ≈ 1.3679
        //    // log_sum_exp = 4 + log(1.3679) ≈ 4 + 0.3133 = 4.3133
        //    float[] expected = new float[] { 2.3133f, 4.3133f };
        //    CollectionAssert.AreEqual(expected.Select(x => (float)Math.Round(x, 4)).ToArray(), result.Data.Select(x => (float)Math.Round(x, 4)).ToArray());
        //    CollectionAssert.AreEqual(new int[] { 2 }, result.Shape.ToArray());
        //}

        //[TestMethod]
        //public async Task Softmax_SingleAxis()
        //{
        //    // Arrange
        //    var tensor = new Tensor<float>(new float[]
        //    {
        //        1, 2, 3,
        //        4, 5, 6
        //    }, new int[] { 2, 3 });

        //    // Act
        //    var result = await Task.Run(() => tensor.Softmax(axis: 1));

        //    // Assert
        //    // For each row, softmax is exp(x_i)/sum(exp(x_j))
        //    // Row 1: [e^1, e^2, e^3] / (e^1 + e^2 + e^3)
        //    // Row 2: [e^4, e^5, e^6] / (e^4 + e^5 + e^6)
        //    float[] expectedRow1 = new float[]
        //    {
        //        (float)(Math.Exp(1) / (Math.Exp(1) + Math.Exp(2) + Math.Exp(3))),
        //        (float)(Math.Exp(2) / (Math.Exp(1) + Math.Exp(2) + Math.Exp(3))),
        //        (float)(Math.Exp(3) / (Math.Exp(1) + Math.Exp(2) + Math.Exp(3)))
        //    };
        //    float[] expectedRow2 = new float[]
        //    {
        //        (float)(Math.Exp(4) / (Math.Exp(4) + Math.Exp(5) + Math.Exp(6))),
        //        (float)(Math.Exp(5) / (Math.Exp(4) + Math.Exp(5) + Math.Exp(6))),
        //        (float)(Math.Exp(6) / (Math.Exp(4) + Math.Exp(5) + Math.Exp(6)))
        //    };
        //    var expected = expectedRow1.Concat(expectedRow2).ToArray();

        //    // Allow a small tolerance due to floating-point precision
        //    for (int i = 0; i < expected.Length; i++)
        //    {
        //        Assert.AreEqual(expected[i], result.Data[i], 1e-5, $"Element {i} mismatch.");
        //    }
        //}

        //[TestMethod]
        //public void LogSumExp_InvalidAxis_ThrowsException()
        //{
        //    // Arrange
        //    var tensor = new Tensor<float>(new float[] { 1, 2, 3 }, new int[] { 3 });

        //    // Act & Assert
        //    Assert.ThrowsException<ArgumentOutOfRangeException>(() => tensor.LogSumExp(axis: 3));
        //}

        //[TestMethod]
        //public async Task Softmax_AxisNegative()
        //{
        //    // Arrange
        //    var tensor = new Tensor<float>(new float[]
        //    {
        //        1, 2, 3,
        //        1, 2, 3
        //    }, new int[] { 2, 3 });

        //    // Act
        //    var result = await Task.Run(() => tensor.Softmax(axis: -1));

        //    // Assert
        //    // Should be same as axis 1
        //    float[] expected = new float[]
        //    {
        //        (float)(Math.Exp(1) / (Math.Exp(1) + Math.Exp(2) + Math.Exp(3))),
        //        (float)(Math.Exp(2) / (Math.Exp(1) + Math.Exp(2) + Math.Exp(3))),
        //        (float)(Math.Exp(3) / (Math.Exp(1) + Math.Exp(2) + Math.Exp(3))),

        //        (float)(Math.Exp(1) / (Math.Exp(1) + Math.Exp(2) + Math.Exp(3))),
        //        (float)(Math.Exp(2) / (Math.Exp(1) + Math.Exp(2) + Math.Exp(3))),
        //        (float)(Math.Exp(3) / (Math.Exp(1) + Math.Exp(2) + Math.Exp(3)))
        //    };
        //    for (int i = 0; i < expected.Length; i++)
        //    {
        //        Assert.AreEqual(expected[i], result.Data[i], 1e-5, $"Element {i} mismatch.");
        //    }
        //}

        //[TestMethod]
        //public async Task LogSumExp_KeepDims()
        //{
        //    // Arrange
        //    var tensor = new Tensor<float>(new float[]
        //    {
        //        1, 2,
        //        3, 4
        //    }, new int[] { 2, 2 });

        //    // Act
        //    var result = await Task.Run(() => tensor.LogSumExp(axis: 1, keepDims: true));

        //    // Assert
        //    float[] expected = new float[] { 2.3133f, 4.3133f };
        //    CollectionAssert.AreEqual(new int[] { 2, 1 }, result.Shape.ToArray());
        //    CollectionAssert.AreEqual(expected.Select(x => (float)Math.Round(x, 4)).ToArray(), result.Data.Select(x => (float)Math.Round(x, 4)).ToArray());
        //}

        //#endregion
    }
}
