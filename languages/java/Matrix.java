import java.util.Random;

public final class Matrix {
    public final int rows;
    public final int cols;
    public final double[] data;

    public Matrix(int rows, int cols) {
        this.rows = rows;
        this.cols = cols;
        this.data = new double[rows * cols];
    }

    public static Matrix randomGaussian(int rows, int cols, double std, Random rng) {
        Matrix m = new Matrix(rows, cols);
        for (int i = 0; i < m.data.length; i++) {
            m.data[i] = rng.nextGaussian() * std;
        }
        return m;
    }

    public static Matrix fromColumn(double[] vec) {
        Matrix m = new Matrix(vec.length, 1);
        System.arraycopy(vec, 0, m.data, 0, vec.length);
        return m;
    }

    public Matrix matmul(Matrix other) {
        if (this.cols != other.rows) {
            throw new IllegalArgumentException("Shape mismatch in matmul");
        }
        Matrix out = new Matrix(this.rows, other.cols);
        for (int i = 0; i < this.rows; i++) {
            int rowOff = i * this.cols;
            int outOff = i * other.cols;
            for (int k = 0; k < this.cols; k++) {
                double aik = this.data[rowOff + k];
                int bOff = k * other.cols;
                for (int j = 0; j < other.cols; j++) {
                    out.data[outOff + j] += aik * other.data[bOff + j];
                }
            }
        }
        return out;
    }

    public Matrix transpose() {
        Matrix out = new Matrix(this.cols, this.rows);
        for (int r = 0; r < this.rows; r++) {
            for (int c = 0; c < this.cols; c++) {
                out.data[c * this.rows + r] = this.data[r * this.cols + c];
            }
        }
        return out;
    }

    public void addInPlace(Matrix other) {
        for (int i = 0; i < this.data.length; i++) {
            this.data[i] += other.data[i];
        }
    }
}
