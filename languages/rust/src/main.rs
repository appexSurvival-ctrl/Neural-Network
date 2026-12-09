use neural_net_rs::Mlp;

fn main() {
    let mut mlp = Mlp::new(2, 16, 2, 42);
    let x = [-1.0, -1.0, -1.0, 1.0, 1.0, -1.0, 1.0, 1.0];
    let y = [0, 1, 1, 0];

    for epoch in 1..=120 {
        let loss = mlp.train_step(&x, &y, 0.05);
        if epoch == 1 || epoch % 40 == 0 {
            let preds = mlp.predict(&x, 4);
            let ok = preds.iter().zip(y.iter()).filter(|(p, t)| p == t).count();
            println!("Epoch {epoch:3}/120 | loss={loss:.4} | acc={:.1}%", ok as f64 * 25.0);
        }
    }
}
