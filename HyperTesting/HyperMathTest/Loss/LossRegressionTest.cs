using HyperMath.src.Core.LossFunctions;
using HyperMath.src.Core.Tensor;

namespace HyperTesting.HyperMathTest.Loss;

[TestClass]
public class LossRegressionTest
{
    [TestMethod]
    public void CategoricalCrossEntropy_LabelSmoothing_DoesNotBreakGradient()
    {
        var loss = new CategoricalCrossEntropyLoss<float>(axis: -1, labelSmoothing: 0.1);
        var predictions = new Tensor<float>(new float[] { 2.0f, 0.5f, 0.1f, 0.1f, 2.0f, 0.5f }, new int[] { 2, 3 });
        var target = new Tensor<float>(new float[] { 1f, 0f, 0f, 0f, 1f, 0f }, new int[] { 2, 3 });

        var v = loss.ComputeLoss(predictions, target, fromLogits: true);
        var grad = loss.ComputeGradient(predictions, target);

        Assert.IsFalse(float.IsNaN(v));
        Assert.AreEqual(predictions.Shape[0], grad.Shape[0]);
        Assert.AreEqual(predictions.Shape[1], grad.Shape[1]);
    }

    [TestMethod]
    public void CrossEntropy_Gradient_IsBatchNormalized()
    {
        var loss = new CrossEntropyLoss<float>(axis: -1);
        var predictions = new Tensor<float>(new float[] { 2.0f, 0.1f, 0.1f, 2.0f }, new int[] { 2, 2 });
        var target = new Tensor<float>(new float[] { 1f, 0f, 1f, 0f }, new int[] { 2, 2 });

        loss.ComputeLoss(predictions, target, fromLogits: true);
        var grad = loss.ComputeGradient(predictions, target);

        // For perfect confident predictions, gradient magnitude should be small and batch-normalized.
        Assert.IsTrue(MathF.Abs(grad[0, 0]) < 1.0f);
        Assert.IsTrue(MathF.Abs(grad[1, 0]) < 1.0f);
    }

    [TestMethod]
    public void CrossEntropy_FromLogits_AnalyticGradient_MatchesNumerical()
    {
        var loss = new CrossEntropyLoss<float>(axis: -1);
        var pred = new Tensor<float>(new float[] { 2.0f, 0.5f, -1.0f, 0.1f, 0.2f, 0.3f }, new int[] { 2, 3 });
        var target = new Tensor<float>(new float[] { 1f, 0f, 0f, 0f, 0f, 1f }, new int[] { 2, 3 });

        loss.ComputeLoss(pred, target, fromLogits: true);
        var grad = loss.ComputeGradient(pred, target, fromLogits: true);
        var num = NumericalGradient(pred, target, (p, t) => loss.ComputeLoss(p, t, fromLogits: true));

        AssertTensorClose(num, grad, 1e-2f);
    }

    [TestMethod]
    public void CrossEntropy_FromProbabilities_AnalyticGradient_MatchesNumerical()
    {
        var loss = new CrossEntropyLoss<float>(axis: -1);
        var pred = new Tensor<float>(new float[] { 0.7f, 0.2f, 0.1f, 0.1f, 0.2f, 0.7f }, new int[] { 2, 3 });
        var target = new Tensor<float>(new float[] { 1f, 0f, 0f, 0f, 0f, 1f }, new int[] { 2, 3 });

        loss.ComputeLoss(pred, target, fromLogits: false);
        var grad = loss.ComputeGradient(pred, target, fromLogits: false);
        var num = NumericalGradient(pred, target, (p, t) => loss.ComputeLoss(p, t, fromLogits: false));

        AssertTensorClose(num, grad, 1e-2f);
    }

    [TestMethod]
    public void MeanSquaredError_BroadcastGradient_ReducesToPredictedShape()
    {
        var loss = new MeanSquaredError<float>();
        // predicted broadcasts over columns: [3,1] vs target [3,4]
        var pred = new Tensor<float>(new float[] { 0.5f, -1.0f, 2.0f }, new int[] { 3, 1 });
        var target = new Tensor<float>(new float[]
        {
            0.0f, 1.0f, -1.0f, 2.0f,
            1.0f, 0.0f, -2.0f, -1.0f,
            2.0f, 2.0f, 1.0f,  3.0f
        }, new int[] { 3, 4 });

        var grad = loss.ComputeGradient(pred, target);
        var num = NumericalGradient(pred, target, (p, t) => loss.ComputeLoss(p, t));

        CollectionAssert.AreEqual(new[] { 3, 1 }, grad.Shape);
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
        int total = expected.Shape.Aggregate(1, (a, b) => a * b);
        for (int i = 0; i < total; i++)
        {
            float e = GetFlat(expected, i);
            float a = GetFlat(actual, i);
            Assert.IsTrue(MathF.Abs(e - a) <= tol, $"Mismatch at {i}: expected {e}, actual {a}");
        }
    }
}
