using HyperMath.src.Core.Tensor;

namespace HyperTesting.HyperMathTest.Tensor
{
    [TestClass]
    public class TensorArenaTest
    {
        [TestMethod]
        public void Rent_CreatesZeroFilledTensorWithRequestedShape()
        {
            using var arena = new TensorArena<float>();

            var tensor = arena.Rent(2, 3);

            CollectionAssert.AreEqual(new[] { 2, 3 }, tensor.Shape);
            Assert.AreEqual(6, tensor.TotalSize);
            Assert.IsTrue(tensor.Data.Take(tensor.TotalSize).All(value => value == 0f));
        }

        [TestMethod]
        public void RentColumnMajor_SetsColumnMajorLayout()
        {
            using var arena = new TensorArena<float>();

            var tensor = arena.RentColumnMajor(2, 3);

            Assert.IsFalse(tensor.IsRowMajor);
            CollectionAssert.AreEqual(new[] { 2, 3 }, tensor.Shape);
        }

        [TestMethod]
        public void RentLike_MatchesPrototypeLayout()
        {
            using var arena = new TensorArena<float>();
            var prototype = new Tensor<float>(false, 2, 3);

            var tensor = arena.RentLike(prototype);

            Assert.AreEqual(prototype.IsRowMajor, tensor.IsRowMajor);
            CollectionAssert.AreEqual(prototype.Shape, tensor.Shape);
            CollectionAssert.AreEqual(prototype.Strides, tensor.Strides);
        }

        [TestMethod]
        public void ArenaOwnsStorage_NotTensorHandles()
        {
            using var arena = new TensorArena<float>();
            var first = arena.Rent(2, 2);
            var second = arena.Rent(2, 2);

            // Tensor handles are not disposable owners; storage remains valid
            // until the arena is disposed.
            second[0, 0] = 3f;

            Assert.AreEqual(3f, second[0, 0]);
            Assert.AreEqual(0f, first[0, 0]);
            Assert.AreEqual(2, arena.StorageCount);
        }

        [TestMethod]
        public void DisposingArena_InvalidatesAllTensors()
        {
            var arena = new TensorArena<float>();
            var tensor = arena.Rent(2, 2);
            tensor[0, 0] = 1f;

            arena.Dispose();

            Assert.ThrowsException<ObjectDisposedException>(() => tensor[0, 0]);
        }

        [TestMethod]
        public void RentAfterDispose_Throws()
        {
            var arena = new TensorArena<float>();
            arena.Dispose();

            Assert.ThrowsException<ObjectDisposedException>(() => arena.Rent(2, 2));
        }

        [TestMethod]
        public void DisposeTwice_IsSafe()
        {
            var arena = new TensorArena<float>();
            arena.Rent(2, 2);

            arena.Dispose();
            arena.Dispose();
        }

        [TestMethod]
        public void BeginScope_RoutesDimensionAllocationsToArena()
        {
            var arena = new TensorArena<float>();
            Tensor<float> tensor;

            using (arena.BeginScope())
            {
                tensor = new Tensor<float>(2, 2);
            }

            Assert.AreEqual(1, arena.StorageCount);

            arena.Dispose();

            Assert.ThrowsException<ObjectDisposedException>(() => tensor[0, 0]);
        }

        [TestMethod]
        public void BeginScope_IsolatesNestedArenas()
        {
            using var outer = new TensorArena<float>();
            using var inner = new TensorArena<float>();

            using (outer.BeginScope())
            {
                using (inner.BeginScope())
                {
                    _ = new Tensor<float>(1);
                    Assert.AreEqual(1, inner.StorageCount);
                    Assert.AreEqual(0, outer.StorageCount);
                }

                _ = new Tensor<float>(1);
                Assert.AreEqual(1, outer.StorageCount);
            }
        }

        [TestMethod]
        public void FromArray_InsideScope_UsesArenaStorage()
        {
            using var arena = new TensorArena<float>();

            using (arena.BeginScope())
            {
                var tensor = Tensor<float>.FromArray(new[] { 1f, 2f, 3f });

                CollectionAssert.AreEqual(new[] { 1f, 2f, 3f }, tensor.Data.Take(tensor.TotalSize).ToArray());
                Assert.AreEqual(1, arena.StorageCount);
            }
        }
    }
}
