package main

import "testing"

func TestMLPLearnsXOR(t *testing.T) {
	mlp := NewMLP([]int{2, 8, 2}, 7)
	xs := [][]float64{{-1, -1}, {-1, 1}, {1, -1}, {1, 1}}
	ys := []int{0, 1, 1, 0}

	for epoch := 0; epoch < 150; epoch++ {
		for i := range xs {
			mlp.TrainSample(xs[i], ys[i], 0.04, 0.85)
		}
	}
	for i := range xs {
		if got := mlp.Predict(xs[i]); got != ys[i] {
			t.Fatalf("sample %d: expected %d, got %d", i, ys[i], got)
		}
	}
}
