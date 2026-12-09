import java.util.Random;

public final class NeuralNetwork {
    private final int[] sizes;
    private final Matrix[] weights;
    private final Matrix[] biases;

    public NeuralNetwork(int[] layerSizes, long seed) {
        this.sizes = layerSizes.clone();
        int n = layerSizes.length - 1;
        this.weights = new Matrix[n];
        this.biases = new Matrix[n];
        Random rng = new Random(seed);
        for (int l = 0; l < n; l++) {
            double std = Math.sqrt(1.0 / layerSizes[l]);
            weights[l] = Matrix.randomGaussian(layerSizes[l + 1], layerSizes[l], std, rng);
            biases[l] = new Matrix(layerSizes[l + 1], 1);
        }
    }

    public Matrix[] forwardWithCache(double[] input) {
        int n = weights.length;
        Matrix[] acts = new Matrix[n + 1];
        acts[0] = Matrix.fromColumn(input);
        for (int l = 0; l < n; l++) {
            Matrix z = weights[l].matmul(acts[l]);
            z.addInPlace(biases[l]);
            if (l < n - 1) {
                for (int i = 0; i < z.data.length; i++) {
                    z.data[i] = Math.tanh(z.data[i]);
                }
            }
            acts[l + 1] = z;
        }
        return acts;
    }

    public static double[] softmax(Matrix logits) {
        double maxV = Double.NEGATIVE_INFINITY;
        for (double v : logits.data) maxV = Math.max(maxV, v);
        double[] probs = new double[logits.data.length];
        double sum = 0.0;
        for (int i = 0; i < probs.length; i++) {
            probs[i] = Math.exp(logits.data[i] - maxV);
            sum += probs[i];
        }
        for (int i = 0; i < probs.length; i++) probs[i] /= sum;
        return probs;
    }

    public double trainSample(double[] input, int targetClass, double lr) {
        Matrix[] acts = forwardWithCache(input);
        double[] probs = softmax(acts[acts.length - 1]);
        double loss = -Math.log(Math.max(probs[targetClass], 1e-12));

        Matrix dOut = Matrix.fromColumn(probs);
        dOut.data[targetClass] -= 1.0;

        for (int l = weights.length - 1; l >= 0; l--) {
            Matrix dZ = new Matrix(dOut.rows, 1);
            if (l < weights.length - 1) {
                for (int i = 0; i < dZ.data.length; i++) {
                    double y = acts[l + 1].data[i];
                    dZ.data[i] = dOut.data[i] * (1.0 - y * y);
                }
            } else {
                System.arraycopy(dOut.data, 0, dZ.data, 0, dOut.data.length);
            }

            Matrix dPrev = weights[l].transpose().matmul(dZ);
            Matrix dW = dZ.matmul(acts[l].transpose());

            for (int i = 0; i < weights[l].data.length; i++) {
                weights[l].data[i] -= lr * dW.data[i];
            }
            for (int i = 0; i < biases[l].data.length; i++) {
                biases[l].data[i] -= lr * dZ.data[i];
            }
            dOut = dPrev;
        }
        return loss;
    }

    public int predict(double[] input) {
        Matrix[] acts = forwardWithCache(input);
        double[] logits = acts[acts.length - 1].data;
        int best = 0;
        for (int i = 1; i < logits.length; i++) {
            if (logits[i] > logits[best]) best = i;
        }
        return best;
    }
}
