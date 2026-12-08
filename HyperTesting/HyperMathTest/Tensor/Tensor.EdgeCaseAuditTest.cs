using HyperMath.src.Core.LossFunctions;
using HyperMath.src.Core.Tensor;

namespace HyperTesting.HyperMathTest.Tensor;

[TestClass]
public class TensorEdgeCaseAuditTest
{
    [TestMethod]
    public void Transpose_View_ReductionsAndInPlace_AreCorrect()
    {
        var t = new Tensor<float>(new float[] { 1, 2, 3, 4, 5, 6 }, new int[] { 2, 3 });
        var tr = t.Transpose(0, 1); // [[1,4],[2,5],[3,6]]
        Assert.AreEqual(21f, tr.Sum());
        Assert.AreEqual(1f, tr.Min());
        Assert.AreEqual(6f, tr.Max());

        var other = new Tensor<float>(new float[] { 1, 1, 1, 1, 1, 1 }, new int[] { 3, 2 });
        tr.AddInPlace(other);
        Assert.AreEqual(2f, t[0, 0]);
        Assert.AreEqual(6f, t[1, 1]);
        Assert.AreEqual(7f, t[1, 2]);
    }

    [TestMethod]
    public void Broadcast_Add_IsCorrect()
    {
        var a = new Tensor<float>(new float[] { 1, 2, 3, 4, 5, 6 }, new int[] { 2, 3 });
        var b = new Tensor<float>(new float[] { 10, 20, 30 }, new int[] { 1, 3 });
        var r = a.Add(b);
        Assert.AreEqual(11f, r[0, 0]);
        Assert.AreEqual(22f, r[0, 1]);
        Assert.AreEqual(33f, r[0, 2]);
        Assert.AreEqual(14f, r[1, 0]);
        Assert.AreEqual(36f, r[1, 2]);
    }

    [TestMethod]
    public void CrossEntropy_NegativeAxis_LastDim_Works()
    {
        var pred = new Tensor<float>(new float[] { 2.0f, 0.1f, 0.1f, 2.0f }, new int[] { 2, 2 });
        var target = new Tensor<float>(new float[] { 1f, 0f, 1f, 0f }, new int[] { 2, 2 });
        var ce = new CrossEntropyLoss<float>(axis: -1);
        var loss = ce.ComputeLoss(pred.CloneAsTensor(), target.CloneAsTensor(), fromLogits: true);
        var grad = ce.ComputeGradient(pred.CloneAsTensor(), target.CloneAsTensor(), fromLogits: true);
        Assert.IsFalse(float.IsNaN(loss));
        Assert.AreEqual(2, grad.Shape[0]);
        Assert.AreEqual(2, grad.Shape[1]);
    }
}
