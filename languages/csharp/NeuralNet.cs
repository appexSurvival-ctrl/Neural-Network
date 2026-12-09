using System;

namespace NeuralNetworkOcr;

public sealed class DenseLayer
{
    public int InDim { get; }
    public int OutDim { get; }
    public double[] Weights { get; } // [InDim * OutDim]
    public double[] Bias { get; }
    public double[] GradW { get; }
    public double[] GradB { get; }

    private double[] _lastInput = Array.Empty<double>();
    private int _lastBatch;

    public DenseLayer(int inDim, int outDim, Random rng)
    {
        InDim = inDim;
        OutDim = outDim;
        Weights = new double[inDim * outDim];
        Bias = new double[outDim];
        GradW = new double[inDim * outDim];
        GradB = new double[outDim];

        double std = Math.Sqrt(2.0 / inDim);
        for (int i = 0; i < Weights.Length; i++)
        {
            double u1 = 1.0 - rng.NextDouble();
            double u2 = 1.0 - rng.NextDouble();
            double z = Math.Sqrt(-2.0 * Math.Log(u1)) * Math.Cos(2.0 * Math.PI * u2);
            Weights[i] = z * std;
        }
    }

    public double[] Forward(double[] input, int batchSize)
    {
        _lastInput = input;
        _lastBatch = batchSize;
        var output = new double[batchSize * OutDim];
        for (int b = 0; b < batchSize; b++)
        {
            int inOff = b * InDim;
            int outOff = b * OutDim;
            for (int o = 0; o < OutDim; o++)
                output[outOff + o] = Bias[o];

            for (int i = 0; i < InDim; i++)
            {
                double x = input[inOff + i];
                int wOff = i * OutDim;
                for (int o = 0; o < OutDim; o++)
                    output[outOff + o] += x * Weights[wOff + o];
            }
        }
        return output;
    }

    public double[] Backward(double[] dOut)
    {
        Array.Clear(GradW);
        Array.Clear(GradB);
        var dIn = new double[_lastBatch * InDim];

        for (int b = 0; b < _lastBatch; b++)
        {
            int inOff = b * InDim;
            int outOff = b * OutDim;
            for (int o = 0; o < OutDim; o++)
                GradB[o] += dOut[outOff + o];

            for (int i = 0; i < InDim; i++)
            {
                double x = _lastInput[inOff + i];
                int wOff = i * OutDim;
                double acc = 0.0;
                for (int o = 0; o < OutDim; o++)
                {
                    double go = dOut[outOff + o];
                    GradW[wOff + o] += x * go;
                    acc += go * Weights[wOff + o];
                }
                dIn[inOff + i] = acc;
            }
        }
        return dIn;
    }
}

public sealed class OcrNetwork
{
    private readonly DenseLayer _fc1;
    private readonly DenseLayer _fc2;
    private double[] _h1Pre = Array.Empty<double>();
    private int _step;
    private readonly double[] _m1W, _v1W, _m1B, _v1B;
    private readonly double[] _m2W, _v2W, _m2B, _v2B;

    public OcrNetwork(int inDim, int hiddenDim, int numClasses, int seed = 42)
    {
        var rng = new Random(seed);
        _fc1 = new DenseLayer(inDim, hiddenDim, rng);
        _fc2 = new DenseLayer(hiddenDim, numClasses, rng);
        _m1W = new double[_fc1.Weights.Length];
        _v1W = new double[_fc1.Weights.Length];
        _m1B = new double[_fc1.Bias.Length];
        _v1B = new double[_fc1.Bias.Length];
        _m2W = new double[_fc2.Weights.Length];
        _v2W = new double[_fc2.Weights.Length];
        _m2B = new double[_fc2.Bias.Length];
        _v2B = new double[_fc2.Bias.Length];
    }

    public double[] Forward(double[] x, int batchSize)
    {
        _h1Pre = _fc1.Forward(x, batchSize);
        var h1 = new double[_h1Pre.Length];
        for (int i = 0; i < _h1Pre.Length; i++)
            h1[i] = _h1Pre[i] > 0.0 ? _h1Pre[i] : 0.01 * _h1Pre[i];
        return _fc2.Forward(h1, batchSize);
    }

    public double TrainStep(double[] x, int[] targets, double lr = 0.015, double wd = 1e-4)
    {
        int batch = targets.Length;
        int classes = _fc2.OutDim;
        var logits = Forward(x, batch);

        var dLogits = new double[logits.Length];
        double loss = 0.0;
        for (int b = 0; b < batch; b++)
        {
            int off = b * classes;
            double maxVal = double.NegativeInfinity;
            for (int c = 0; c < classes; c++)
                maxVal = Math.Max(maxVal, logits[off + c]);

            double sumExp = 0.0;
            for (int c = 0; c < classes; c++)
            {
                double e = Math.Exp(logits[off + c] - maxVal);
                dLogits[off + c] = e;
                sumExp += e;
            }
            for (int c = 0; c < classes; c++)
                dLogits[off + c] /= sumExp;

            int tgt = targets[b];
            loss -= Math.Log(Math.Max(dLogits[off + tgt], 1e-12));
            dLogits[off + tgt] -= 1.0;
            for (int c = 0; c < classes; c++)
                dLogits[off + c] /= batch;
        }

        var dH1 = _fc2.Backward(dLogits);
        for (int i = 0; i < dH1.Length; i++)
            dH1[i] *= _h1Pre[i] > 0.0 ? 1.0 : 0.01;
        _fc1.Backward(dH1);

        _step++;
        AdamWUpdate(_fc1.Weights, _fc1.GradW, _m1W, _v1W, lr, wd);
        AdamWUpdate(_fc1.Bias, _fc1.GradB, _m1B, _v1B, lr, 0.0);
        AdamWUpdate(_fc2.Weights, _fc2.GradW, _m2W, _v2W, lr, wd);
        AdamWUpdate(_fc2.Bias, _fc2.GradB, _m2B, _v2B, lr, 0.0);

        return loss / batch;
    }

    private void AdamWUpdate(
        double[] p, double[] g, double[] m, double[] v, double lr, double wd)
    {
        const double b1 = 0.9, b2 = 0.999, eps = 1e-8;
        double bc1 = 1.0 - Math.Pow(b1, _step);
        double bc2 = 1.0 - Math.Pow(b2, _step);
        for (int i = 0; i < p.Length; i++)
        {
            if (wd > 0.0) p[i] *= 1.0 - lr * wd;
            m[i] = b1 * m[i] + (1.0 - b1) * g[i];
            v[i] = b2 * v[i] + (1.0 - b2) * g[i] * g[i];
            double mHat = m[i] / bc1;
            double vHat = v[i] / bc2;
            p[i] -= lr * mHat / (Math.Sqrt(vHat) + eps);
        }
    }

    public int[] Predict(double[] x, int batchSize)
    {
        var logits = Forward(x, batchSize);
        int classes = _fc2.OutDim;
        var preds = new int[batchSize];
        for (int b = 0; b < batchSize; b++)
        {
            int off = b * classes;
            int best = 0;
            for (int c = 1; c < classes; c++)
                if (logits[off + c] > logits[off + best]) best = c;
            preds[b] = best;
        }
        return preds;
    }
}
