/// C-ABI matrix multiply `C[m, n] = A[m, k] @ B[k, n]` for Python/ctypes FFI acceleration.
///
/// # Safety
/// Caller must ensure `a`, `b`, and `out` point to valid contiguous buffers of sizes
/// `m * k`, `k * n`, and `m * n` respectively.
#[no_mangle]
pub unsafe extern "C" fn nn_matmul_f64(
    a: *const f64,
    m: usize,
    k: usize,
    b: *const f64,
    n: usize,
    out: *mut f64,
) {
    let (a_sl, b_sl, out_sl) = unsafe {
        (
            std::slice::from_raw_parts(a, m * k),
            std::slice::from_raw_parts(b, k * n),
            std::slice::from_raw_parts_mut(out, m * n),
        )
    };
    out_sl.fill(0.0);
    for i in 0..m {
        let a_row = &a_sl[i * k..(i + 1) * k];
        let c_row = &mut out_sl[i * n..(i + 1) * n];
        for kk in 0..k {
            let aik = a_row[kk];
            let b_row = &b_sl[kk * n..(kk + 1) * n];
            for j in 0..n {
                c_row[j] += aik * b_row[j];
            }
        }
    }
}

pub struct Linear {
    pub in_dim: usize,
    pub out_dim: usize,
    pub weights: Vec<f64>,
    pub bias: Vec<f64>,
    pub grad_w: Vec<f64>,
    pub grad_b: Vec<f64>,
    m_w: Vec<f64>,
    v_w: Vec<f64>,
    m_b: Vec<f64>,
    v_b: Vec<f64>,
}

struct Rng(u64);

impl Rng {
    fn next_f64(&mut self) -> f64 {
        self.0 = self.0.wrapping_mul(6364136223846793005).wrapping_add(1);
        ((self.0 >> 11) as f64) / ((1u64 << 53) as f64)
    }

    fn gauss(&mut self, std: f64) -> f64 {
        let u1 = self.next_f64().max(1e-12);
        let u2 = self.next_f64();
        (-2.0 * u1.ln()).sqrt() * (2.0 * std::f64::consts::PI * u2).cos() * std
    }
}

impl Linear {
    pub fn new(in_dim: usize, out_dim: usize, seed: u64) -> Self {
        let mut rng = Rng(seed);
        let std = (1.0 / in_dim as f64).sqrt();
        let weights = (0..in_dim * out_dim).map(|_| rng.gauss(std)).collect();
        Self {
            in_dim,
            out_dim,
            weights,
            bias: vec![0.0; out_dim],
            grad_w: vec![0.0; in_dim * out_dim],
            grad_b: vec![0.0; out_dim],
            m_w: vec![0.0; in_dim * out_dim],
            v_w: vec![0.0; in_dim * out_dim],
            m_b: vec![0.0; out_dim],
            v_b: vec![0.0; out_dim],
        }
    }

    pub fn forward(&self, x: &[f64], batch: usize) -> Vec<f64> {
        let mut out = vec![0.0; batch * self.out_dim];
        for b in 0..batch {
            let in_off = b * self.in_dim;
            let out_off = b * self.out_dim;
            out[out_off..out_off + self.out_dim].copy_from_slice(&self.bias);
            for i in 0..self.in_dim {
                let xi = x[in_off + i];
                let w_off = i * self.out_dim;
                for o in 0..self.out_dim {
                    out[out_off + o] += xi * self.weights[w_off + o];
                }
            }
        }
        out
    }

    pub fn backward(&mut self, x: &[f64], d_out: &[f64], batch: usize) -> Vec<f64> {
        self.grad_w.fill(0.0);
        self.grad_b.fill(0.0);
        let mut d_in = vec![0.0; batch * self.in_dim];
        for b in 0..batch {
            let in_off = b * self.in_dim;
            let out_off = b * self.out_dim;
            for o in 0..self.out_dim {
                self.grad_b[o] += d_out[out_off + o];
            }
            for i in 0..self.in_dim {
                let xi = x[in_off + i];
                let w_off = i * self.out_dim;
                let mut acc = 0.0;
                for o in 0..self.out_dim {
                    let go = d_out[out_off + o];
                    self.grad_w[w_off + o] += xi * go;
                    acc += go * self.weights[w_off + o];
                }
                d_in[in_off + i] = acc;
            }
        }
        d_in
    }

    pub fn adamw_step(&mut self, step: usize, lr: f64, wd: f64) {
        let b1: f64 = 0.9;
        let b2: f64 = 0.999;
        let eps: f64 = 1e-8;
        let bc1: f64 = 1.0 - b1.powi(step as i32);
        let bc2: f64 = 1.0 - b2.powi(step as i32);

        for i in 0..self.weights.len() {
            self.weights[i] *= 1.0 - lr * wd;
            self.m_w[i] = b1 * self.m_w[i] + (1.0 - b1) * self.grad_w[i];
            self.v_w[i] = b2 * self.v_w[i] + (1.0 - b2) * self.grad_w[i] * self.grad_w[i];
            let mh = self.m_w[i] / bc1;
            let vh = self.v_w[i] / bc2;
            self.weights[i] -= lr * mh / (vh.sqrt() + eps);
        }
        for i in 0..self.bias.len() {
            self.m_b[i] = b1 * self.m_b[i] + (1.0 - b1) * self.grad_b[i];
            self.v_b[i] = b2 * self.v_b[i] + (1.0 - b2) * self.grad_b[i] * self.grad_b[i];
            let mh = self.m_b[i] / bc1;
            let vh = self.v_b[i] / bc2;
            self.bias[i] -= lr * mh / (vh.sqrt() + eps);
        }
    }
}

pub struct Mlp {
    pub fc1: Linear,
    pub fc2: Linear,
    step: usize,
}

impl Mlp {
    pub fn new(in_dim: usize, hidden: usize, out_dim: usize, seed: u64) -> Self {
        Self {
            fc1: Linear::new(in_dim, hidden, seed),
            fc2: Linear::new(hidden, out_dim, seed.wrapping_add(1)),
            step: 0,
        }
    }

    pub fn forward(&self, x: &[f64], batch: usize) -> (Vec<f64>, Vec<f64>) {
        let z1 = self.fc1.forward(x, batch);
        let h1: Vec<f64> = z1.into_iter().map(|v| v.tanh()).collect();
        let logits = self.fc2.forward(&h1, batch);
        (logits, h1)
    }

    pub fn train_step(&mut self, x: &[f64], targets: &[usize], lr: f64) -> f64 {
        let batch = targets.len();
        let classes = self.fc2.out_dim;
        let (logits, h1) = self.forward(x, batch);

        let mut d_logits = vec![0.0; logits.len()];
        let mut loss = 0.0;
        for b in 0..batch {
            let off = b * classes;
            let row = &logits[off..off + classes];
            let max_v = row.iter().copied().fold(f64::NEG_INFINITY, f64::max);
            let mut sum_exp = 0.0;
            for c in 0..classes {
                let e = (row[c] - max_v).exp();
                d_logits[off + c] = e;
                sum_exp += e;
            }
            for c in 0..classes {
                d_logits[off + c] /= sum_exp;
            }
            let t = targets[b];
            loss -= d_logits[off + t].max(1e-12).ln();
            d_logits[off + t] -= 1.0;
            for c in 0..classes {
                d_logits[off + c] /= batch as f64;
            }
        }

        let mut d_h1 = self.fc2.backward(&h1, &d_logits, batch);
        for (dh, &h) in d_h1.iter_mut().zip(h1.iter()) {
            *dh *= 1.0 - h * h;
        }
        self.fc1.backward(x, &d_h1, batch);

        self.step += 1;
        self.fc1.adamw_step(self.step, lr, 1e-4);
        self.fc2.adamw_step(self.step, lr, 1e-4);
        loss / batch as f64
    }

    pub fn predict(&self, x: &[f64], batch: usize) -> Vec<usize> {
        let (logits, _) = self.forward(x, batch);
        let classes = self.fc2.out_dim;
        (0..batch)
            .map(|b| {
                let row = &logits[b * classes..(b + 1) * classes];
                row.iter()
                    .enumerate()
                    .max_by(|a, b| a.1.partial_cmp(b.1).unwrap())
                    .map(|(idx, _)| idx)
                    .unwrap()
            })
            .collect()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn mlp_learns_xor() {
        let mut mlp = Mlp::new(2, 12, 2, 42);
        let x = [-1.0, -1.0, -1.0, 1.0, 1.0, -1.0, 1.0, 1.0];
        let y = [0, 1, 1, 0];
        for _ in 0..200 {
            mlp.train_step(&x, &y, 0.05);
        }
        assert_eq!(mlp.predict(&x, 4), vec![0, 1, 1, 0]);
    }
}
