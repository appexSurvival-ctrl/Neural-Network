using System;
using System.Diagnostics;

namespace NeuralNetworkOcr;

public static class Program
{
    private static readonly string[][] DigitTemplates =
    {
        new[] { "..####..", ".##..##.", "##....##", "##....##", "##....##", "##....##", ".##..##.", "..####.." },
        new[] { "...##...", "..###...", ".####...", "...##...", "...##...", "...##...", "...##...", ".######." },
        new[] { ".#####..", "##...##.", ".....##.", "....##..", "...##...", "..##....", ".##.....", "#######." },
        new[] { ".#####..", "##...##.", ".....##.", "..####..", ".....##.", ".....##.", "##...##.", ".#####.." },
        new[] { "....##..", "...###..", "..#.##..", ".#..##..", "##..##..", "#######.", "....##..", "....##.." },
        new[] { "#######.", "##......", "##......", "######..", ".....##.", ".....##.", "##...##.", ".#####.." },
        new[] { "..####..", ".##.....", "##......", "######..", "##...##.", "##...##.", "##...##.", ".#####.." },
        new[] { "#######.", ".....##.", "....##..", "...##...", "..##....", "..##....", "..##....", "..##...." },
        new[] { ".#####..", "##...##.", "##...##.", ".#####..", "##...##.", "##...##.", "##...##.", ".#####.." },
        new[] { ".#####..", "##...##.", "##...##.", ".######.", ".....##.", ".....##.", "....##..", ".####..." }
    };

    private static (double[] x, int[] y) GenerateOcrDataset(int perClass, double noise, int seed)
    {
        var rng = new Random(seed);
        int n = perClass * 10;
        var x = new double[n * 64];
        var y = new int[n];
        int idx = 0;
        for (int digit = 0; digit < 10; digit++)
        {
            for (int s = 0; s < perClass; s++)
            {
                int dx = rng.Next(-1, 2);
                int dy = rng.Next(-1, 2);
                for (int r = 0; r < 8; r++)
                {
                    for (int c = 0; c < 8; c++)
                    {
                        int sr = r - dy, sc = c - dx;
                        double v = (sr is >= 0 and < 8 && sc is >= 0 and < 8 && DigitTemplates[digit][sr][sc] == '#')
                            ? 1.0 : 0.0;
                        v += (rng.NextDouble() * 2.0 - 1.0) * noise;
                        x[idx * 64 + r * 8 + c] = Math.Clamp(v, 0.0, 1.0);
                    }
                }
                y[idx++] = digit;
            }
        }
        return (x, y);
    }

    public static void Main()
    {
        var (trainX, trainY) = GenerateOcrDataset(perClass: 25, noise: 0.18, seed: 42);
        var (valX, valY) = GenerateOcrDataset(perClass: 8, noise: 0.18, seed: 99);

        var net = new OcrNetwork(64, 40, 10, seed: 42);
        for (int epoch = 1; epoch <= 60; epoch++)
        {
            double loss = net.TrainStep(trainX, trainY, lr: 0.02, wd: 1e-4);
            if (epoch == 1 || epoch % 15 == 0)
            {
                var preds = net.Predict(valX, valY.Length);
                int ok = 0;
                for (int i = 0; i < valY.Length; i++)
                    if (preds[i] == valY[i]) ok++;
                double acc = (double)ok / valY.Length;
                Console.WriteLine($"Epoch {epoch,2}/60 | loss={loss:F4} | val_acc={acc * 100:F1}%");
            }
        }

        var finalPreds = net.Predict(valX, valY.Length);
        int correct = 0;
        for (int i = 0; i < valY.Length; i++)
            if (finalPreds[i] == valY[i]) correct++;
        double finalAcc = (double)correct / valY.Length;
        Console.WriteLine($"C# Neural Network OCR Final Val Accuracy: {finalAcc * 100:F2}%");
        Debug.Assert(finalAcc >= 0.90, "Expected >= 90% OCR validation accuracy");
        if (finalAcc < 0.90) Environment.Exit(1);
    }
}
