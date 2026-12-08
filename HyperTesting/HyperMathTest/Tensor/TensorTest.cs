using HyperMath.src.Core.Tensor;

namespace HyperTesting.HyperMathTest.Tensor
{
    [TestClass]
    public class TensorTests
    {
        #region Constructor Tests

        [TestMethod]
        public void TestConstructor1D()
        {
            var tensor = new Tensor<double>(3);
            Assert.AreEqual(1, tensor.Rank);
            CollectionAssert.AreEqual(new int[] { 3 }, tensor.Shape);
            Assert.AreEqual(3, tensor.TotalSize);
            for (int i = 0; i < 3; i++)
            {
                Assert.AreEqual(0.0, tensor[i]);
            }
        }

        [TestMethod]
        public void TestConstructor2D()
        {
            var tensor = new Tensor<double>(3, 4);
            Assert.AreEqual(2, tensor.Rank);
            CollectionAssert.AreEqual(new int[] { 3, 4 }, tensor.Shape);
            Assert.AreEqual(12, tensor.TotalSize);
            for (int i = 0; i < 3; i++)
                for (int j = 0; j < 4; j++)
                    Assert.AreEqual(0.0, tensor[i, j]);
        }

        [TestMethod]
        public void TestConstructor3D()
        {
            var tensor = new Tensor<double>(2, 3, 4);
            Assert.AreEqual(3, tensor.Rank);
            CollectionAssert.AreEqual(new int[] { 2, 3, 4 }, tensor.Shape);
            Assert.AreEqual(24, tensor.TotalSize);
            for (int i = 0; i < 2; i++)
                for (int j = 0; j < 3; j++)
                    for (int k = 0; k < 4; k++)
                        Assert.AreEqual(0.0, tensor[i, j, k]);
        }

        [TestMethod]
        public void TestConstructor4D()
        {
            var tensor = new Tensor<double>(2, 2, 3, 4);
            Assert.AreEqual(4, tensor.Rank);
            CollectionAssert.AreEqual(new int[] { 2, 2, 3, 4 }, tensor.Shape);
            Assert.AreEqual(48, tensor.TotalSize);
            for (int i = 0; i < 2; i++)
                for (int j = 0; j < 2; j++)
                    for (int k = 0; k < 3; k++)
                        for (int l = 0; l < 4; l++)
                            Assert.AreEqual(0.0, tensor[i, j, k, l]);
        }

        #endregion

        #region Indexer Tests

        [TestMethod]
        public void TestIndexer1D()
        {
            var tensor = new Tensor<double>(5);
            for (int i = 0; i < 5; i++)
            {
                tensor[i] = i + 1;
            }
            for (int i = 0; i < 5; i++)
            {
                Assert.AreEqual(i + 1, tensor[i]);
            }
        }

        [TestMethod]
        public void TestIndexer2D()
        {
            var tensor = new Tensor<double>(2, 3);
            for (int i = 0; i < 2; i++)
                for (int j = 0; j < 3; j++)
                    tensor[i, j] = i * 3 + j + 1;

            for (int i = 0; i < 2; i++)
                for (int j = 0; j < 3; j++)
                    Assert.AreEqual(i * 3 + j + 1, tensor[i, j]);
        }

        [TestMethod]
        public void TestIndexer3D()
        {
            var tensor = new Tensor<double>(2, 2, 3);
            int value = 1;
            for (int i = 0; i < 2; i++)
                for (int j = 0; j < 2; j++)
                    for (int k = 0; k < 3; k++)
                        tensor[i, j, k] = value++;

            value = 1;
            for (int i = 0; i < 2; i++)
                for (int j = 0; j < 2; j++)
                    for (int k = 0; k < 3; k++)
                        Assert.AreEqual(value++, tensor[i, j, k]);
        }

        [TestMethod]
        public void TestIndexer4D()
        {
            var tensor = new Tensor<double>(2, 2, 2, 3);
            int value = 1;
            for (int i = 0; i < 2; i++)
                for (int j = 0; j < 2; j++)
                    for (int k = 0; k < 2; k++)
                        for (int l = 0; l < 3; l++)
                            tensor[i, j, k, l] = value++;

            value = 1;
            for (int i = 0; i < 2; i++)
                for (int j = 0; j < 2; j++)
                    for (int k = 0; k < 2; k++)
                        for (int l = 0; l < 3; l++)
                            Assert.AreEqual(value++, tensor[i, j, k, l]);
        }

        #endregion

        #region Cloning and Equality Tests

        [TestMethod]
        public void TestCloneAndEquality1D()
        {
            var tensor = new Tensor<double>(5);
            for (int i = 0; i < 5; i++)
            {
                tensor[i] = i + 1;
            }

            var clone = (Tensor<double>)tensor.Clone();
            Assert.IsTrue(tensor.Equals(clone));
            Assert.AreNotSame(tensor, clone);

            clone[0] = 10;
            Assert.AreEqual(1, tensor[0]);
            Assert.AreEqual(10, clone[0]);
        }

        [TestMethod]
        public void TestCloneAndEquality2D()
        {
            var tensor = new Tensor<double>(2, 2);
            tensor[0, 0] = 1;
            tensor[0, 1] = 2;
            tensor[1, 0] = 3;
            tensor[1, 1] = 4;

            var clone = (Tensor<double>)tensor.Clone();
            Assert.IsTrue(tensor.Equals(clone));
            Assert.AreNotSame(tensor, clone);

            clone[0, 0] = 10;
            Assert.AreEqual(1, tensor[0, 0]);
            Assert.AreEqual(10, clone[0, 0]);
        }

        [TestMethod]
        public void TestCloneAndEquality3D()
        {
            var tensor = new Tensor<double>(2, 2, 2);
            tensor[0, 0, 0] = 1;
            tensor[0, 0, 1] = 2;
            tensor[0, 1, 0] = 3;
            tensor[0, 1, 1] = 4;
            tensor[1, 0, 0] = 5;
            tensor[1, 0, 1] = 6;
            tensor[1, 1, 0] = 7;
            tensor[1, 1, 1] = 8;

            var clone = (Tensor<double>)tensor.Clone();
            Assert.IsTrue(tensor.Equals(clone));
            Assert.AreNotSame(tensor, clone);

            clone[0, 0, 0] = 10;
            Assert.AreEqual(1, tensor[0, 0, 0]);
            Assert.AreEqual(10, clone[0, 0, 0]);
        }

        [TestMethod]
        public void TestCloneAndEquality4D()
        {
            var tensor = new Tensor<double>(2, 2, 2, 2);
            int value = 1;
            for (int i = 0; i < 2; i++)
                for (int j = 0; j < 2; j++)
                    for (int k = 0; k < 2; k++)
                        for (int l = 0; l < 2; l++)
                            tensor[i, j, k, l] = value++;

            var clone = (Tensor<double>)tensor.Clone();
            Assert.IsTrue(tensor.Equals(clone));
            Assert.AreNotSame(tensor, clone);

            clone[0, 0, 0, 0] = 100;
            Assert.AreEqual(1, tensor[0, 0, 0, 0]);
            Assert.AreEqual(100, clone[0, 0, 0, 0]);
        }

        #endregion

        #region Arithmetic Operations Tests

        private const double Delta = 1e-10; // Tolerance for floating-point comparisons

        [TestMethod]
        public void TestArithmeticOperations1D()
        {
            // Initialize tensorA with values [1.0, 2.0, 3.0]
            var tensorA = new Tensor<double>(3);
            tensorA[0] = 1.0;
            tensorA[1] = 2.0;
            tensorA[2] = 3.0;

            // Initialize tensorB with values [4.0, 5.0, 6.0]
            var tensorB = new Tensor<double>(3);
            tensorB[0] = 4.0;
            tensorB[1] = 5.0;
            tensorB[2] = 6.0;

            // Test Addition
            var sum = tensorA + tensorB;
            Assert.AreEqual(5.0, sum[0], Delta, "Addition failed at index [0].");
            Assert.AreEqual(7.0, sum[1], Delta, "Addition failed at index [1].");
            Assert.AreEqual(9.0, sum[2], Delta, "Addition failed at index [2].");

            // Test Subtraction
            var diff = tensorA - tensorB;
            Assert.AreEqual(-3.0, diff[0], Delta, "Subtraction failed at index [0].");
            Assert.AreEqual(-3.0, diff[1], Delta, "Subtraction failed at index [1].");
            Assert.AreEqual(-3.0, diff[2], Delta, "Subtraction failed at index [2].");

            // Test Multiplication
            var prod = tensorA * tensorB;
            Assert.AreEqual(4.0, prod[0], Delta, "Multiplication failed at index [0].");
            Assert.AreEqual(10.0, prod[1], Delta, "Multiplication failed at index [1].");
            Assert.AreEqual(18.0, prod[2], Delta, "Multiplication failed at index [2].");

            // Test Division
            var div = tensorB / tensorA;
            Assert.AreEqual(4.0 / 1.0, div[0], Delta, "Division failed at index [0].");
            Assert.AreEqual(5.0 / 2.0, div[1], Delta, "Division failed at index [1].");
            Assert.AreEqual(6.0 / 3.0, div[2], Delta, "Division failed at index [2].");
        }

        [TestMethod]
        public void TestArithmeticOperations2D()
        {
            // Initialize tensorA with values:
            // [ [1.0, 2.0],
            //   [3.0, 4.0] ]
            var tensorA = new Tensor<double>(2, 2);
            tensorA[0, 0] = 1.0;
            tensorA[0, 1] = 2.0;
            tensorA[1, 0] = 3.0;
            tensorA[1, 1] = 4.0;

            // Initialize tensorB with values:
            // [ [5.0, 6.0],
            //   [7.0, 8.0] ]
            var tensorB = new Tensor<double>(2, 2);
            tensorB[0, 0] = 5.0;
            tensorB[0, 1] = 6.0;
            tensorB[1, 0] = 7.0;
            tensorB[1, 1] = 8.0;

            // Test Addition
            var sum = tensorA + tensorB;
            Assert.AreEqual(6.0, sum[0, 0], Delta, "Addition failed at index [0,0].");
            Assert.AreEqual(8.0, sum[0, 1], Delta, "Addition failed at index [0,1].");
            Assert.AreEqual(10.0, sum[1, 0], Delta, "Addition failed at index [1,0].");
            Assert.AreEqual(12.0, sum[1, 1], Delta, "Addition failed at index [1,1].");

            // Test Subtraction
            var diff = tensorA - tensorB;
            Assert.AreEqual(-4.0, diff[0, 0], Delta, "Subtraction failed at index [0,0].");
            Assert.AreEqual(-4.0, diff[0, 1], Delta, "Subtraction failed at index [0,1].");
            Assert.AreEqual(-4.0, diff[1, 0], Delta, "Subtraction failed at index [1,0].");
            Assert.AreEqual(-4.0, diff[1, 1], Delta, "Subtraction failed at index [1,1].");

            // Test Multiplication
            var prod = tensorA * tensorB;
            Assert.AreEqual(5.0, prod[0, 0], Delta, "Multiplication failed at index [0,0].");
            Assert.AreEqual(12.0, prod[0, 1], Delta, "Multiplication failed at index [0,1].");
            Assert.AreEqual(21.0, prod[1, 0], Delta, "Multiplication failed at index [1,0].");
            Assert.AreEqual(32.0, prod[1, 1], Delta, "Multiplication failed at index [1,1].");

            // Test Division
            var div = tensorB / tensorA;
            Assert.AreEqual(5.0 / 1.0, div[0, 0], Delta, "Division failed at index [0,0].");
            Assert.AreEqual(6.0 / 2.0, div[0, 1], Delta, "Division failed at index [0,1].");
            Assert.AreEqual(7.0 / 3.0, div[1, 0], Delta, "Division failed at index [1,0].");
            Assert.AreEqual(8.0 / 4.0, div[1, 1], Delta, "Division failed at index [1,1].");
        }

        [TestMethod]
        public void TestArithmeticOperations3D()
        {
            // Initialize tensorA with values from 1.0 to 8.0
            var tensorA = new Tensor<double>(2, 2, 2);
            var tensorB = new Tensor<double>(2, 2, 2);
            int valueA = 1;
            int valueB = 8;
            for (int i = 0; i < 2; i++)
                for (int j = 0; j < 2; j++)
                    for (int k = 0; k < 2; k++)
                    {
                        tensorA[i, j, k] = valueA++;
                        tensorB[i, j, k] = valueB--;
                    }

            // Test Addition
            var sum = tensorA + tensorB;
            for (int i = 0; i < 2; i++)
                for (int j = 0; j < 2; j++)
                    for (int k = 0; k < 2; k++)
                    {
                        double expected = 9.0; // Since 1+8, 2+7, ... all sum to 9
                        Assert.AreEqual(expected, sum[i, j, k], Delta, $"Addition failed at index [{i},{j},{k}].");
                    }

            // Test Subtraction
            var diff = tensorA - tensorB;
            // Expected differences: 1-8=-7, 2-7=-5, 3-6=-3, 4-5=-1, 5-4=1, 6-3=3, 7-2=5, 8-1=7
            double[] expectedDiff = { -7.0, -5.0, -3.0, -1.0, 1.0, 3.0, 5.0, 7.0 };
            int index = 0;
            for (int i = 0; i < 2; i++)
                for (int j = 0; j < 2; j++)
                    for (int k = 0; k < 2; k++)
                    {
                        Assert.AreEqual(expectedDiff[index], diff[i, j, k], Delta, $"Subtraction failed at index [{i},{j},{k}].");
                        index++;
                    }

            // Test Multiplication
            var prod = tensorA * tensorB;
            // Expected products: 1*8=8, 2*7=14, 3*6=18, 4*5=20, ...
            double[] expectedProd = { 8.0, 14.0, 18.0, 20.0, 20.0, 18.0, 14.0, 8.0 };
            index = 0;
            for (int i = 0; i < 2; i++)
                for (int j = 0; j < 2; j++)
                    for (int k = 0; k < 2; k++)
                    {
                        Assert.AreEqual(expectedProd[index], prod[i, j, k], Delta, $"Multiplication failed at index [{i},{j},{k}].");
                        index++;
                    }

            // Test Division
            var div = tensorB / tensorA;
            // Expected divisions: 8/1=8.0, 7/2=3.5, 6/3=2.0, 5/4=1.25, 4/5=0.8, 3/6=0.5, 2/7≈0.2857142857, 1/8=0.125
            double[] expectedDiv = { 8.0, 3.5, 2.0, 1.25, 0.8, 0.5, 0.2857142857, 0.125 };
            index = 0;
            for (int i = 0; i < 2; i++)
                for (int j = 0; j < 2; j++)
                    for (int k = 0; k < 2; k++)
                    {
                        Assert.AreEqual(expectedDiv[index], div[i, j, k], Delta, $"Division failed at index [{i},{j},{k}].");
                        index++;
                    }
        }

        [TestMethod]
        public void TestArithmeticOperations4D()
        {
            var tensorA = new Tensor<double>(2, 2, 2, 2);
            var tensorB = new Tensor<double>(2, 2, 2, 2);
            int valueA = 1, valueB = 16;

            // Initialize tensorA and tensorB
            for (int i = 0; i < 2; i++)
                for (int j = 0; j < 2; j++)
                    for (int k = 0; k < 2; k++)
                        for (int l = 0; l < 2; l++)
                        {
                            tensorA[i, j, k, l] = valueA++;
                            tensorB[i, j, k, l] = valueB--;
                        }

            // Test Addition
            var sum = tensorA + tensorB;
            foreach (var elem in sum)
            {
                Assert.AreEqual(17, elem, "Addition operation failed.");
            }

            // Test Subtraction
            var diff = tensorA - tensorB;
            valueA = 1;
            for (int i = 0; i < 2; i++)
                for (int j = 0; j < 2; j++)
                    for (int k = 0; k < 2; k++)
                        for (int l = 0; l < 2; l++)
                        {
                            double expected = valueA - (17 - valueA);
                            Assert.AreEqual(expected, diff[i, j, k, l], $"Subtraction operation failed at indices [{i},{j},{k},{l}].");
                            valueA++;
                        }

            // Test Multiplication
            var prod = tensorA * tensorB;
            valueA = 1; valueB = 16;
            for (int i = 0; i < 2; i++)
                for (int j = 0; j < 2; j++)
                    for (int k = 0; k < 2; k++)
                        for (int l = 0; l < 2; l++)
                        {
                            double expected = valueA * valueB;
                            Assert.AreEqual(expected, prod[i, j, k, l], $"Multiplication operation failed at indices [{i},{j},{k},{l}].");
                            valueA++; valueB--;
                        }

            // Test Division
            var div = tensorB / tensorA;
            valueA = 1; valueB = 16;
            for (int i = 0; i < 2; i++)
                for (int j = 0; j < 2; j++)
                    for (int k = 0; k < 2; k++)
                        for (int l = 0; l < 2; l++)
                        {
                            double expected = valueB / (double)valueA;
                            Assert.AreEqual(expected, div[i, j, k, l], $"Division operation failed at indices [{i},{j},{k},{l}].");
                            valueA++; valueB--;
                        }
        }

        [TestMethod]
        public void TestScalarOperations1D()
        {
            // Initialize a 1D tensor with 3 elements
            var tensor = new Tensor<double>(3);
            tensor[0] = 1.0;
            tensor[1] = 2.0;
            tensor[2] = 3.0;

            // Define a delta for floating-point comparisons
            double delta = 1e-10;

            // Test Addition with Scalar
            var tensorAddScalar = tensor + 5.0;
            Assert.AreEqual(6.0, tensorAddScalar[0], delta, "Addition with scalar failed at index [0].");
            Assert.AreEqual(7.0, tensorAddScalar[1], delta, "Addition with scalar failed at index [1].");
            Assert.AreEqual(8.0, tensorAddScalar[2], delta, "Addition with scalar failed at index [2].");

            // Test Multiplication with Scalar
            var tensorMulScalar = tensor * 2.0;
            Assert.AreEqual(2.0, tensorMulScalar[0], delta, "Multiplication with scalar failed at index [0].");
            Assert.AreEqual(4.0, tensorMulScalar[1], delta, "Multiplication with scalar failed at index [1].");
            Assert.AreEqual(6.0, tensorMulScalar[2], delta, "Multiplication with scalar failed at index [2].");

            // Test Division with Scalar
            var tensorDivScalar = tensor / 2.0;
            Assert.AreEqual(0.5, tensorDivScalar[0], delta, "Division with scalar failed at index [0].");
            Assert.AreEqual(1.0, tensorDivScalar[1], delta, "Division with scalar failed at index [1].");
            Assert.AreEqual(1.5, tensorDivScalar[2], delta, "Division with scalar failed at index [2].");

            // Test Subtraction with Scalar
            var tensorSubScalar = tensor - 1.0;
            Assert.AreEqual(0.0, tensorSubScalar[0], delta, "Subtraction with scalar failed at index [0].");
            Assert.AreEqual(1.0, tensorSubScalar[1], delta, "Subtraction with scalar failed at index [1].");
            Assert.AreEqual(2.0, tensorSubScalar[2], delta, "Subtraction with scalar failed at index [2].");
        }

        [TestMethod]
        public void TestScalarOperations2D()
        {
            // Initialize a 2D tensor with dimensions (2, 2)
            var tensor = new Tensor<double>(2, 2);
            tensor[0, 0] = 1.0;
            tensor[0, 1] = 2.0;
            tensor[1, 0] = 3.0;
            tensor[1, 1] = 4.0;

            double delta = 1e-10;

            // Test Addition with Scalar
            var tensorAddScalar = tensor + 10.0;
            Assert.AreEqual(11.0, tensorAddScalar[0, 0], delta, "Addition with scalar failed at index [0,0].");
            Assert.AreEqual(12.0, tensorAddScalar[0, 1], delta, "Addition with scalar failed at index [0,1].");
            Assert.AreEqual(13.0, tensorAddScalar[1, 0], delta, "Addition with scalar failed at index [1,0].");
            Assert.AreEqual(14.0, tensorAddScalar[1, 1], delta, "Addition with scalar failed at index [1,1].");

            // Test Multiplication with Scalar
            var tensorMulScalar = tensor * 2.0;
            Assert.AreEqual(2.0, tensorMulScalar[0, 0], delta, "Multiplication with scalar failed at index [0,0].");
            Assert.AreEqual(4.0, tensorMulScalar[0, 1], delta, "Multiplication with scalar failed at index [0,1].");
            Assert.AreEqual(6.0, tensorMulScalar[1, 0], delta, "Multiplication with scalar failed at index [1,0].");
            Assert.AreEqual(8.0, tensorMulScalar[1, 1], delta, "Multiplication with scalar failed at index [1,1].");

            // Test Division with Scalar
            var tensorDivScalar = tensor / 2.0;
            Assert.AreEqual(0.5, tensorDivScalar[0, 0], delta, "Division with scalar failed at index [0,0].");
            Assert.AreEqual(1.0, tensorDivScalar[0, 1], delta, "Division with scalar failed at index [0,1].");
            Assert.AreEqual(1.5, tensorDivScalar[1, 0], delta, "Division with scalar failed at index [1,0].");
            Assert.AreEqual(2.0, tensorDivScalar[1, 1], delta, "Division with scalar failed at index [1,1].");

            // Test Subtraction with Scalar
            var tensorSubScalar = tensor - 1.0;
            Assert.AreEqual(0.0, tensorSubScalar[0, 0], delta, "Subtraction with scalar failed at index [0,0].");
            Assert.AreEqual(1.0, tensorSubScalar[0, 1], delta, "Subtraction with scalar failed at index [0,1].");
            Assert.AreEqual(2.0, tensorSubScalar[1, 0], delta, "Subtraction with scalar failed at index [1,0].");
            Assert.AreEqual(3.0, tensorSubScalar[1, 1], delta, "Subtraction with scalar failed at index [1,1].");
        }

        [TestMethod]
        public void TestScalarOperations3D()
        {
            // Initialize a 3D tensor with dimensions (2, 3, 4) and values from 1 to 24
            var tensor = new Tensor<double>(2, 3, 4);
            int value = 1;
            for (int i = 0; i < 2; i++)
                for (int j = 0; j < 3; j++)
                    for (int k = 0; k < 4; k++)
                    {
                        tensor[i, j, k] = value++;
                    }

            // Test Addition with Scalar (e.g., adding 10)
            double scalarAdd = 10.0;
            var tensorAddScalar = tensor + scalarAdd;
            value = 1;
            for (int i = 0; i < 2; i++)
                for (int j = 0; j < 3; j++)
                    for (int k = 0; k < 4; k++)
                    {
                        double expected = value + scalarAdd;
                        Assert.AreEqual(expected, tensorAddScalar[i, j, k],
                            $"Addition with scalar failed at indices [{i},{j},{k}]. Expected {expected}, got {tensorAddScalar[i, j, k]}.");
                        value++;
                    }

            // Test Subtraction with Scalar (e.g., subtracting 5)
            double scalarSub = 5.0;
            var tensorSubScalar = tensor - scalarSub;
            value = 1;
            for (int i = 0; i < 2; i++)
                for (int j = 0; j < 3; j++)
                    for (int k = 0; k < 4; k++)
                    {
                        double expected = value - scalarSub;
                        Assert.AreEqual(expected, tensorSubScalar[i, j, k],
                            $"Subtraction with scalar failed at indices [{i},{j},{k}]. Expected {expected}, got {tensorSubScalar[i, j, k]}.");
                        value++;
                    }

            // Test Multiplication with Scalar (e.g., multiplying by 3)
            double scalarMul = 3.0;
            var tensorMulScalar = tensor * scalarMul;
            value = 1;
            for (int i = 0; i < 2; i++)
                for (int j = 0; j < 3; j++)
                    for (int k = 0; k < 4; k++)
                    {
                        double expected = value * scalarMul;
                        Assert.AreEqual(expected, tensorMulScalar[i, j, k],
                            $"Multiplication with scalar failed at indices [{i},{j},{k}]. Expected {expected}, got {tensorMulScalar[i, j, k]}.");
                        value++;
                    }

            // Test Division with Scalar (e.g., dividing by 2)
            double scalarDiv = 2.0;
            var tensorDivScalar = tensor / scalarDiv;
            value = 1;
            for (int i = 0; i < 2; i++)
                for (int j = 0; j < 3; j++)
                    for (int k = 0; k < 4; k++)
                    {
                        double expected = value / scalarDiv;
                        Assert.AreEqual(expected, tensorDivScalar[i, j, k],
                            $"Division with scalar failed at indices [{i},{j},{k}]. Expected {expected}, got {tensorDivScalar[i, j, k]}.");
                        value++;
                    }
        }

        [TestMethod]
        public void TestScalarOperations4D()
        {
            var tensor = new Tensor<double>(2, 2, 2, 2);
            int value = 1;

            // Initialize tensor with values from 1 to 16
            for (int i = 0; i < 2; i++)
                for (int j = 0; j < 2; j++)
                    for (int k = 0; k < 2; k++)
                        for (int l = 0; l < 2; l++)
                        {
                            tensor[i, j, k, l] = value++;
                        }

            // Test Addition with Scalar
            var tensorAddScalar = tensor + 5;
            value = 1;
            for (int i = 0; i < 2; i++)
                for (int j = 0; j < 2; j++)
                    for (int k = 0; k < 2; k++)
                        for (int l = 0; l < 2; l++)
                        {
                            double expected = value + 5;
                            Assert.AreEqual(expected, tensorAddScalar[i, j, k, l], $"Addition with scalar failed at indices [{i},{j},{k},{l}].");
                            value++;
                        }

            // Test Multiplication with Scalar
            var tensorMulScalar = tensor * 2;
            value = 1;
            for (int i = 0; i < 2; i++)
                for (int j = 0; j < 2; j++)
                    for (int k = 0; k < 2; k++)
                        for (int l = 0; l < 2; l++)
                        {
                            double expected = value * 2;
                            Assert.AreEqual(expected, tensorMulScalar[i, j, k, l], $"Multiplication with scalar failed at indices [{i},{j},{k},{l}].");
                            value++;
                        }

            // Test Division with Scalar
            var tensorDivScalar = tensor / 2;
            value = 1;
            for (int i = 0; i < 2; i++)
                for (int j = 0; j < 2; j++)
                    for (int k = 0; k < 2; k++)
                        for (int l = 0; l < 2; l++)
                        {
                            double expected = value / 2.0;
                            Assert.AreEqual(expected, tensorDivScalar[i, j, k, l], $"Division with scalar failed at indices [{i},{j},{k},{l}].");
                            value++;
                        }

            // Test Subtraction with Scalar
            var tensorSubScalar = tensor - 1;
            value = 1;
            for (int i = 0; i < 2; i++)
                for (int j = 0; j < 2; j++)
                    for (int k = 0; k < 2; k++)
                        for (int l = 0; l < 2; l++)
                        {
                            double expected = value - 1;
                            Assert.AreEqual(expected, tensorSubScalar[i, j, k, l], $"Subtraction with scalar failed at indices [{i},{j},{k},{l}].");
                            value++;
                        }
        }

        #endregion

        #region Reduction Operations Tests

        [TestMethod]
        public void TestSum1D()
        {
            var tensor = new Tensor<double>(5);
            for (int i = 0; i < 5; i++)
                tensor[i] = i + 1; // 1,2,3,4,5
            var sum = tensor.Sum();
            Assert.AreEqual(15, sum);
        }

        [TestMethod]
        public void TestMean1D()
        {
            var tensor = new Tensor<double>(5);
            for (int i = 0; i < 5; i++)
                tensor[i] = i + 1; // 1,2,3,4,5
            var mean = tensor.Mean();
            Assert.AreEqual(3, mean);
        }

        [TestMethod]
        public void TestMax1D()
        {
            var tensor = new Tensor<double>(5);
            tensor[0] = -1;
            tensor[1] = 3;
            tensor[2] = 0;
            tensor[3] = 5;
            tensor[4] = 2;
            var max = tensor.Max();
            Assert.AreEqual(5, max);
        }

        [TestMethod]
        public void TestMin1D()
        {
            var tensor = new Tensor<double>(5);
            tensor[0] = -1;
            tensor[1] = 3;
            tensor[2] = 0;
            tensor[3] = 5;
            tensor[4] = 2;
            var min = tensor.Min();
            Assert.AreEqual(-1, min);
        }

        [TestMethod]
        public void TestSumAxis2D()
        {
            var tensor = new Tensor<double>(2, 3);
            tensor[0, 0] = 1;
            tensor[0, 1] = 2;
            tensor[0, 2] = 3;
            tensor[1, 0] = 4;
            tensor[1, 1] = 5;
            tensor[1, 2] = 6;

            var sumAxis0 = tensor.Sum(0);
            Assert.AreEqual(1, sumAxis0.Rank);
            CollectionAssert.AreEqual(new int[] { 3 }, sumAxis0.Shape);
            Assert.AreEqual(5, sumAxis0[0]);
            Assert.AreEqual(7, sumAxis0[1]);
            Assert.AreEqual(9, sumAxis0[2]);

            var sumAxis1 = tensor.Sum(1);
            Assert.AreEqual(1, sumAxis1.Rank);
            CollectionAssert.AreEqual(new int[] { 2 }, sumAxis1.Shape);
            Assert.AreEqual(6, sumAxis1[0]);
            Assert.AreEqual(15, sumAxis1[1]);
        }

        [TestMethod]
        public void TestMeanAxis2D()
        {
            var tensor = new Tensor<double>(2, 2);
            tensor[0, 0] = 1;
            tensor[0, 1] = 3;
            tensor[1, 0] = 5;
            tensor[1, 1] = 7;

            var meanAxis0 = tensor.Mean(0);
            Assert.AreEqual(1, meanAxis0.Rank);
            CollectionAssert.AreEqual(new int[] { 2 }, meanAxis0.Shape);
            Assert.AreEqual(3, meanAxis0[0]);
            Assert.AreEqual(5, meanAxis0[1]);

            var meanAxis1 = tensor.Mean(1);
            Assert.AreEqual(1, meanAxis1.Rank);
            CollectionAssert.AreEqual(new int[] { 2 }, meanAxis1.Shape);
            Assert.AreEqual(2, meanAxis1[0]);
            Assert.AreEqual(6, meanAxis1[1]);
        }

        [TestMethod]
        public void TestMaxAxis2D()
        {
            var tensor = new Tensor<double>(2, 3);
            tensor[0, 0] = 1;
            tensor[0, 1] = 7;
            tensor[0, 2] = 3;
            tensor[1, 0] = 4;
            tensor[1, 1] = 2;
            tensor[1, 2] = 6;

            var maxAxis0 = tensor.Max(0);
            Assert.AreEqual(1, maxAxis0.Rank);
            CollectionAssert.AreEqual(new int[] { 3 }, maxAxis0.Shape);
            Assert.AreEqual(4, maxAxis0[0]);
            Assert.AreEqual(7, maxAxis0[1]);
            Assert.AreEqual(6, maxAxis0[2]);
        }

        [TestMethod]
        public void TestMinAxis2D()
        {
            var tensor = new Tensor<double>(2, 3);
            tensor[0, 0] = 1;
            tensor[0, 1] = 7;
            tensor[0, 2] = 3;
            tensor[1, 0] = 4;
            tensor[1, 1] = 2;
            tensor[1, 2] = 6;

            var minAxis1 = tensor.Min(1);
            Assert.AreEqual(1, minAxis1.Rank);
            CollectionAssert.AreEqual(new int[] { 2 }, minAxis1.Shape);
            Assert.AreEqual(1, minAxis1[0]);
            Assert.AreEqual(2, minAxis1[1]);
        }

        #endregion

        #region Advanced Operations Tests

        #region TestMatMul

        [TestMethod]
        public void TestMatMul()
        {
            // Initialize tensorA (2x3)
            var tensorA = new Tensor<double>(2, 3)
            {
                [0, 0] = 1.0,
                [0, 1] = 2.0,
                [0, 2] = 3.0,
                [1, 0] = 4.0,
                [1, 1] = 5.0,
                [1, 2] = 6.0
            };

            // Initialize tensorB (3x2)
            var tensorB = new Tensor<double>(3, 2)
            {
                [0, 0] = 7.0,
                [0, 1] = 8.0,
                [1, 0] = 9.0,
                [1, 1] = 10.0,
                [2, 0] = 11.0,
                [2, 1] = 12.0
            };

            // Perform matrix multiplication: result should be (2x2)
            var result = tensorA.MatMul(tensorB);

            // Verify the rank
            Assert.AreEqual(2, result.Rank, "Result tensor rank mismatch.");

            // Verify the shape
            CollectionAssert.AreEqual(new int[] { 2, 2 }, result.Shape, "Result tensor shape mismatch.");

            // Define expected results
            double[,] expectedValues = new double[,]
            {
                { 58.0, 64.0 },
                { 139.0, 154.0 }
            };

            // Define a small delta for floating-point comparisons
            double delta = 1e-10;

            // Verify each element in the result tensor
            for (int i = 0; i < 2; i++)
                for (int j = 0; j < 2; j++)
                {
                    double expected = expectedValues[i, j];
                    double actual = result[i, j];
                    Assert.AreEqual(expected, actual, delta, $"MatMul failed at index [{i},{j}]. Expected {expected}, got {actual}.");
                }
        }

        #endregion

        #region TestTranspose

        [TestMethod]
        public void TestTranspose()
        {
            // Initialize tensor (2x3)
            var tensor = new Tensor<double>(2, 3)
            {
                [0, 0] = 1.0,
                [0, 1] = 2.0,
                [0, 2] = 3.0,
                [1, 0] = 4.0,
                [1, 1] = 5.0,
                [1, 2] = 6.0
            };

            // Perform transposition: swap axes 0 and 1 (result should be 3x2)
            var transposed = tensor.Transpose(0, 1);

            // Verify the rank
            Assert.AreEqual(2, transposed.Rank, "Transposed tensor rank mismatch.");

            // Verify the shape
            CollectionAssert.AreEqual(new int[] { 3, 2 }, transposed.Shape, "Transposed tensor shape mismatch.");

            // Define expected results after transposition
            double[,] expectedValues = new double[,]
            {
                {1.0, 4.0},
                {2.0, 5.0},
                {3.0, 6.0}
            };

            // Define a small delta for floating-point comparisons
            double delta = 1e-10;

            // Verify each element in the transposed tensor
            for (int i = 0; i < 3; i++)
                for (int j = 0; j < 2; j++)
                {
                    double expected = expectedValues[i, j];
                    double actual = transposed[i, j];
                    Assert.AreEqual(expected, actual, delta, $"Transpose failed at index [{i},{j}]. Expected {expected}, got {actual}.");
                }
        }

        #endregion

        #region TestTranspose3D

        [TestMethod]
        public void TestTranspose3D()
        {
            // Initialize a 3D tensor with dimensions (2, 3, 4) and values from 1 to 24
            var tensor = new Tensor<double>(2, 3, 4);
            int value = 1;
            for (int i = 0; i < 2; i++)
                for (int j = 0; j < 3; j++)
                    for (int k = 0; k < 4; k++)
                        tensor[i, j, k] = value++;

            // Perform transposition: swap axes 0 and 2 (result should be 4x3x2)
            var transposed = tensor.Transpose(0, 2);

            // Verify the rank
            Assert.AreEqual(3, transposed.Rank, "Transposed tensor rank mismatch.");

            // Verify the shape
            CollectionAssert.AreEqual(new int[] { 4, 3, 2 }, transposed.Shape, "Transposed tensor shape mismatch.");

            // Define a small delta for floating-point comparisons
            double delta = 1e-10;

            // Verify each element in the transposed tensor
            for (int k = 0; k < 4; k++)
                for (int j = 0; j < 3; j++)
                    for (int i = 0; i < 2; i++)
                    {
                        double expected = tensor[i, j, k];
                        double actual = transposed[k, j, i];
                        Assert.AreEqual(expected, actual, delta, $"Transpose3D failed at index [{k},{j},{i}]. Expected {expected}, got {actual}.");
                    }
        }

        #endregion

        #endregion

        #region Serialization Tests

        [TestMethod]
        public void TestSerializationJson()
        {
            var tensor = new Tensor<double>(2, 2);
            tensor[0, 0] = 1.1;
            tensor[0, 1] = 2.2;
            tensor[1, 0] = 3.3;
            tensor[1, 1] = 4.4;

            using var ms = new MemoryStream();
            tensor.ToJson(ms);
            ms.Position = 0;
            var deserializedTensor = Tensor<double>.FromJson(ms);

            Assert.IsTrue(tensor.Equals(deserializedTensor));
        }

        [TestMethod]
        public void TestSerializationBinary()
        {
            var tensor = new Tensor<double>(2, 2);
            tensor[0, 0] = 10;
            tensor[0, 1] = 20;
            tensor[1, 0] = 30;
            tensor[1, 1] = 40;

            using var ms = new MemoryStream();
            tensor.ToBinary(ms);
            ms.Position = 0;
            var deserializedTensor = Tensor<double>.FromBinary(ms);

            Assert.IsTrue(tensor.Equals(deserializedTensor));
        }

        #endregion

        #region Helper Methods Tests

        [TestMethod]
        public void TestDisplay()
        {
            var tensor = new Tensor<double>(2, 2);
            tensor[0, 0] = 1.1;
            tensor[0, 1] = 2.2;
            tensor[1, 0] = 3.3;
            tensor[1, 1] = 4.4;

            string display = tensor.Display();
            string expected = "[1.1, 2.2]\r\n[3.3, 4.4]\r\n";
            Assert.AreEqual(expected, display);
        }

        #endregion

    }
}
