using HyperMath.src.Core.LossFunctions;
using HyperMath.src.Core.Tensor;

namespace HyperTesting.HyperMathTest.Tensor;

[TestClass]
public class TensorViewStrideAuditTest
{
    [TestMethod]
    public void Reduction_OnSlicedOffsetView_UsesCorrectValues()
    {
        var t = new Tensor<float>(new float[] { 1, 2, 3, 4, 5, 6 }, new int[] { 2, 3 });
        var row1 = t.Slice((Start: 1, End: 2, Step: (int?)null), (Start: 0, End: 3, Step: (int?)null)); // [4,5,6]

        Assert.AreEqual(15f, row1.Sum());
        Assert.AreEqual(5f, row1.Mean());
        Assert.AreEqual(6f, row1.Max());
        Assert.AreEqual(4f, row1.Min());
    }

    [TestMethod]
    public void Elementwise_OnContiguousOffsetViews_IsCorrect()
    {
        var a = new Tensor<float>(new float[] { 1, 2, 3, 4, 5, 6 }, new int[] { 2, 3 });
        var b = new Tensor<float>(new float[] { 10, 20, 30, 40, 50, 60 }, new int[] { 2, 3 });
        var a1 = a.Slice((Start: 1, End: 2, Step: (int?)null), (Start: 0, End: 3, Step: (int?)null));
        var b1 = b.Slice((Start: 1, End: 2, Step: (int?)null), (Start: 0, End: 3, Step: (int?)null));

        var sum = a1.Add(b1);
        var prod = a1.Multiply(b1);

        Assert.AreEqual(44f, sum[0, 0]);
        Assert.AreEqual(55f, sum[0, 1]);
        Assert.AreEqual(66f, sum[0, 2]);
        Assert.AreEqual(160f, prod[0, 0]);
        Assert.AreEqual(250f, prod[0, 1]);
        Assert.AreEqual(360f, prod[0, 2]);
    }

    [TestMethod]
    public void ScalarAndInPlace_OnContiguousOffsetView_IsCorrect()
    {
        var t = new Tensor<float>(new float[] { 1, 2, 3, 4, 5, 6 }, new int[] { 2, 3 });
        var row1 = t.Slice((Start: 1, End: 2, Step: (int?)null), (Start: 0, End: 3, Step: (int?)null));

        var scaled = row1.MultiplyScalar(2f);
        Assert.AreEqual(8f, scaled[0, 0]);
        Assert.AreEqual(10f, scaled[0, 1]);
        Assert.AreEqual(12f, scaled[0, 2]);

        row1.AddScalarInPlace(1f);
        Assert.AreEqual(5f, t[1, 0]);
        Assert.AreEqual(6f, t[1, 1]);
        Assert.AreEqual(7f, t[1, 2]);
        Assert.AreEqual(1f, t[0, 0]);
    }

    [TestMethod]
    public void Transpose_NonContiguous_ScalarElementwiseAndMatMul_AreCorrect()
    {
        var t = new Tensor<float>(new float[] { 1, 2, 3, 4, 5, 6 }, new int[] { 2, 3 }); // [[1,2,3],[4,5,6]]
        var tr = t.Transpose(0, 1); // [[1,4],[2,5],[3,6]] view

        Assert.AreEqual(1f, tr[0, 0]);
        Assert.AreEqual(4f, tr[0, 1]);
        Assert.AreEqual(2f, tr[1, 0]);
        Assert.AreEqual(5f, tr[1, 1]);
        Assert.AreEqual(3f, tr[2, 0]);
        Assert.AreEqual(6f, tr[2, 1]);

        var doubled = tr.MultiplyScalar(2f);
        Assert.AreEqual(2f, doubled[0, 0]);
        Assert.AreEqual(8f, doubled[0, 1]);
        Assert.AreEqual(4f, doubled[1, 0]);
        Assert.AreEqual(10f, doubled[1, 1]);
        Assert.AreEqual(6f, doubled[2, 0]);
        Assert.AreEqual(12f, doubled[2, 1]);

        var sum = tr.Add(tr);
        Assert.AreEqual(2f, sum[0, 0]);
        Assert.AreEqual(8f, sum[0, 1]);
        Assert.AreEqual(12f, sum[2, 1]);

        var eye = new Tensor<float>(new float[] { 1, 0, 0, 1 }, new int[] { 2, 2 });
        var mm = tr.MatMul(eye);
        Assert.AreEqual(1f, mm[0, 0]);
        Assert.AreEqual(4f, mm[0, 1]);
        Assert.AreEqual(3f, mm[2, 0]);
        Assert.AreEqual(6f, mm[2, 1]);
    }

    [TestMethod]
    public void BCE_FromLogits_AnalyticGradient_MatchesNumerical()
    {
        var loss = new BinaryCrossEntropyLoss<float>();
        var pred = new Tensor<float>(new float[] { -1.2f, 0.3f, 2.0f, -0.5f }, new int[] { 4, 1 });
        var target = new Tensor<float>(new float[] { 0f, 1f, 1f, 0f }, new int[] { 4, 1 });

        loss.ComputeLoss(pred, target, fromLogits: true);
        var grad = loss.ComputeGradient(pred, target, fromLogits: true);
        var num = NumericalGradient(pred, target, (p, t) => loss.ComputeLoss(p, t, fromLogits: true));

        AssertTensorClose(num, grad, 1e-2f);
    }

    [TestMethod]
    public void BCE_FromProbabilities_AnalyticGradient_MatchesNumerical()
    {
        var loss = new BinaryCrossEntropyLoss<float>();
        var pred = new Tensor<float>(new float[] { 0.2f, 0.7f, 0.9f, 0.3f }, new int[] { 4, 1 });
        var target = new Tensor<float>(new float[] { 0f, 1f, 1f, 0f }, new int[] { 4, 1 });

        loss.ComputeLoss(pred, target, fromLogits: false);
        var grad = loss.ComputeGradient(pred, target, fromLogits: false);
        var num = NumericalGradient(pred, target, (p, t) => loss.ComputeLoss(p, t, fromLogits: false));

        AssertTensorClose(num, grad, 1e-2f);
    }

    [TestMethod]
    public void CCE_FromLogits_AnalyticGradient_MatchesNumerical()
    {
        var loss = new CategoricalCrossEntropyLoss<float>(axis: -1);
        var pred = new Tensor<float>(new float[] { 2.0f, 0.5f, -1.0f, 0.1f, 0.2f, 0.3f }, new int[] { 2, 3 });
        var target = new Tensor<float>(new float[] { 1f, 0f, 0f, 0f, 0f, 1f }, new int[] { 2, 3 });

        loss.ComputeLoss(pred, target, fromLogits: true);
        var grad = loss.ComputeGradient(pred, target, fromLogits: true);
        var num = NumericalGradient(pred, target, (p, t) => loss.ComputeLoss(p, t, fromLogits: true));

        AssertTensorClose(num, grad, 1e-2f);
    }

    [TestMethod]
    public void CCE_FromProbabilities_AnalyticGradient_MatchesNumerical()
    {
        var loss = new CategoricalCrossEntropyLoss<float>(axis: -1);
        var pred = new Tensor<float>(new float[] { 0.7f, 0.2f, 0.1f, 0.1f, 0.2f, 0.7f }, new int[] { 2, 3 });
        var target = new Tensor<float>(new float[] { 1f, 0f, 0f, 0f, 0f, 1f }, new int[] { 2, 3 });

        loss.ComputeLoss(pred, target, fromLogits: false);
        var grad = loss.ComputeGradient(pred, target, fromLogits: false);
        var num = NumericalGradient(pred, target, (p, t) => loss.ComputeLoss(p, t, fromLogits: false));

        AssertTensorClose(num, grad, 1e-2f);
    }

    [TestMethod]
    public void MSE_AnalyticGradient_MatchesNumerical()
    {
        var loss = new MeanSquaredError<float>();
        var pred = new Tensor<float>(new float[] { 0.2f, -0.5f, 1.5f, 0.0f }, new int[] { 2, 2 });
        var target = new Tensor<float>(new float[] { 0f, 0f, 1f, -1f }, new int[] { 2, 2 });

        loss.ComputeLoss(pred, target, fromLogits: true);
        var grad = loss.ComputeGradient(pred, target, fromLogits: true);
        var num = NumericalGradient(pred, target, (p, t) => loss.ComputeLoss(p, t, fromLogits: true));

        AssertTensorClose(num, grad, 1e-2f);
    }

    private static Tensor<float> NumericalGradient(Tensor<float> pred, Tensor<float> target, Func<Tensor<float>, Tensor<float>, float> lossFn, float eps = 1e-3f)
    {
        var grad = new Tensor<float>((int[])pred.Shape.Clone());
        int total = pred.Shape.Aggregate(1, (a, b) => a * b);
        for (int i = 0; i < total; i++)
        {
            var plus = CloneWithEpsilon(pred, i, eps);
            var minus = CloneWithEpsilon(pred, i, -eps);
            float lp = lossFn(plus, target);
            float lm = lossFn(minus, target);
            SetFlat(grad, i, (lp - lm) / (2f * eps));
        }
        return grad;
    }

    private static Tensor<float> CloneWithEpsilon(Tensor<float> src, int flatIndex, float eps)
    {
        int total = src.Shape.Aggregate(1, (a, b) => a * b);
        var data = new float[total];
        for (int i = 0; i < total; i++) data[i] = GetFlat(src, i);
        data[flatIndex] += eps;
        return new Tensor<float>(data, (int[])src.Shape.Clone());
    }

    private static float GetFlat(Tensor<float> t, int flat)
    {
        var idx = Unflatten(flat, t.Shape);
        return t[idx];
    }

    private static void SetFlat(Tensor<float> t, int flat, float value)
    {
        var idx = Unflatten(flat, t.Shape);
        t[idx] = value;
    }

    private static int[] Unflatten(int flat, int[] shape)
    {
        var idx = new int[shape.Length];
        int rem = flat;
        for (int d = shape.Length - 1; d >= 0; d--)
        {
            idx[d] = rem % shape[d];
            rem /= shape[d];
        }
        return idx;
    }

    private static void AssertTensorClose(Tensor<float> expected, Tensor<float> actual, float tol)
    {
        Assert.AreEqual(expected.Shape.Length, actual.Shape.Length);
        CollectionAssert.AreEqual(expected.Shape, actual.Shape);
        int total = expected.Shape.Aggregate(1, (a, b) => a * b);
        for (int i = 0; i < total; i++)
        {
            float e = GetFlat(expected, i);
            float a = GetFlat(actual, i);
            Assert.IsTrue(MathF.Abs(e - a) <= tol, $"Mismatch at {i}: expected {e}, actual {a}");
        }
    }
}
