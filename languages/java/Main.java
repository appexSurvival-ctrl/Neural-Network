public final class Main {
    public static void main(String[] args) {
        NeuralNetwork nn = new NeuralNetwork(new int[] { 2, 12, 2 }, 42L);
        double[][] xorX = { { -1, -1 }, { -1, 1 }, { 1, -1 }, { 1, 1 } };
        int[] xorY = { 0, 1, 1, 0 };

        for (int epoch = 1; epoch <= 200; epoch++) {
            double totalLoss = 0.0;
            for (int i = 0; i < xorX.length; i++) {
                totalLoss += nn.trainSample(xorX[i], xorY[i], 0.08);
            }
            if (epoch == 1 || epoch % 50 == 0) {
                int ok = 0;
                for (int i = 0; i < xorX.length; i++) {
                    if (nn.predict(xorX[i]) == xorY[i]) ok++;
                }
                System.out.printf("Epoch %3d/200 | loss=%.4f | acc=%.1f%%%n",
                        epoch, totalLoss / xorX.length, 100.0 * ok / xorX.length);
            }
        }

        int finalOk = 0;
        for (int i = 0; i < xorX.length; i++) {
            if (nn.predict(xorX[i]) == xorY[i]) finalOk++;
        }
        if (finalOk != xorX.length) {
            throw new AssertionError("Java NeuralNetwork failed to converge on XOR");
        }
        System.out.println("Java NeuralNetwork (The Nature of Code style) passed XOR: 100.0%");
    }
}
