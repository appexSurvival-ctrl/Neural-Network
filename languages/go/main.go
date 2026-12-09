package main

import (
	"fmt"
	"math"
	"math/rand"
)

func makeMoons(n int, noise float64, seed int64) ([][]float64, []int) {
	rng := rand.New(rand.NewSource(seed))
	xs := make([][]float64, 0, n)
	ys := make([]int, 0, n)
	half := n / 2
	for i := 0; i < half; i++ {
		a := math.Pi * float64(i) / float64(max(1, half-1))
		xs = append(xs, []float64{math.Cos(a) + rng.NormFloat64()*noise, math.Sin(a) + rng.NormFloat64()*noise})
		ys = append(ys, 0)
	}
	for i := 0; i < n-half; i++ {
		a := math.Pi * float64(i) / float64(max(1, n-half-1))
		xs = append(xs, []float64{1 - math.Cos(a) + rng.NormFloat64()*noise, 1 - math.Sin(a) - 0.5 + rng.NormFloat64()*noise})
		ys = append(ys, 1)
	}
	return xs, ys
}

func main() {
	trainX, trainY := makeMoons(180, 0.12, 7)
	valX, valY := makeMoons(60, 0.12, 99)
	rng := rand.New(rand.NewSource(42))
	mlp := NewMLP([]int{2, 16, 16, 2}, 42)

	for epoch := 1; epoch <= 80; epoch++ {
		perm := rng.Perm(len(trainX))
		lossSum := 0.0
		for _, idx := range perm {
			lossSum += mlp.TrainSample(trainX[idx], trainY[idx], 0.015, 0.8)
		}
		if epoch == 1 || epoch%20 == 0 {
			ok := 0
			for i := range valX {
				if mlp.Predict(valX[i]) == valY[i] {
					ok++
				}
			}
			fmt.Printf("Epoch %2d/80 | loss=%.4f | val_acc=%.1f%%\n",
				epoch, lossSum/float64(len(trainX)), 100.0*float64(ok)/float64(len(valX)))
		}
	}
}
