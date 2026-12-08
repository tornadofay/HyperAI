using HyperMath.src.Core.Tensor;

namespace HyperTesting.HyperMathTest.Tensor
{
    [TestClass]
    public class TensorStorageTest
    {
        [TestMethod]
        public void Tensor_DoesNotImplementIDisposable()
        {
            Assert.IsFalse(typeof(IDisposable).IsAssignableFrom(typeof(Tensor<float>)));
        }

        [TestMethod]
        public void ExternalArray_IsNotOwnedByTensor()
        {
            float[] data = { 1f, 2f, 3f, 4f };
            var tensor = new Tensor<float>(data, new[] { 2, 2 });

            // The tensor wraps caller-provided data; there is no tensor-owned
            // storage to release.
            CollectionAssert.AreEqual(new[] { 1f, 2f, 3f, 4f }, data);
            Assert.AreEqual(1f, tensor[0, 0]);
        }

        [TestMethod]
        public void ReshapedView_SharesParentStorage()
        {
            var tensor = new Tensor<float>(new[] { 2, 2 });
            tensor[0, 0] = 11f;
            tensor[0, 1] = 12f;
            tensor[1, 0] = 21f;
            tensor[1, 1] = 22f;

            var reshaped = tensor.Reshape(4);

            tensor[1, 1] = 99f;

            Assert.AreEqual(99f, reshaped[3]);
        }

        [TestMethod]
        public void ArenaDisposal_InvalidatesOwnerAndViews()
        {
            var arena = new TensorArena<float>();
            Tensor<float> tensor;
            Tensor<float> reshaped;

            using (arena.BeginScope())
            {
                tensor = new Tensor<float>(new[] { 2, 2 });
                tensor[0, 0] = 42f;
                reshaped = tensor.Reshape(4);
            }

            Assert.AreEqual(42f, reshaped[0]);

            arena.Dispose();

            Assert.ThrowsException<ObjectDisposedException>(() => _ = tensor[0, 0]);
            Assert.ThrowsException<ObjectDisposedException>(() => _ = reshaped[0]);
        }

        [TestMethod]
        public void View_SurvivesWhileStorageIsAlive()
        {
            using var arena = new TensorArena<float>();
            Tensor<float> view;
            Tensor<float> owner;

            using (arena.BeginScope())
            {
                owner = new Tensor<float>(new[] { 2, 3 });
                owner[1, 2] = 7f;
                view = owner.Reshape(6);
            }

            // No disposal of owner/view handles; storage is still owned by arena.
            Assert.AreEqual(7f, view[5]);
            Assert.AreEqual(7f, owner[1, 2]);
        }

        [TestMethod]
        public void StorageDisposal_InvalidatesViewsPredictably()
        {
            var arena = new TensorArena<float>();
            Tensor<float> a;
            Tensor<float> b;

            using (arena.BeginScope())
            {
                a = new Tensor<float>(new[] { 2, 2 });
                b = a.Transpose(0, 1);
            }

            arena.Dispose();

            Assert.ThrowsException<ObjectDisposedException>(() => _ = a[0, 0]);
            Assert.ThrowsException<ObjectDisposedException>(() => _ = b[0, 0]);
        }
    }
}
