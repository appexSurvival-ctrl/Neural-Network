package main

import (
	"math"
	"math/rand"
)

// MLP is a cache-friendly flat-slice Multi-Layer Perceptron with Momentum SGD.
type MLP struct {
	Sizes   []int
	Weights [][]float64
	Biases  [][]float64
	VelW    [][]float64
	VelB    [][]float64
}

func NewMLP(sizes []int, seed int64) *MLP {
	rng := rand.New(rand.NewSource(seed))
	n := len(sizes) - 1
	weights := make([][]float64, n)
	biases := make([][]float64, n)
	velW := make([][]float64, n)
	velB := make([][]float64, n)

	for l := 0; l < n; l++ {
		inDim, outDim := sizes[l], sizes[l+1]
		std := math.Sqrt(1.0 / float64(inDim))
		w := make([]float64, inDim*outDim)
		for i := range w {
			w[i] = rng.NormFloat64() * std
		}
		weights[l] = w
		biases[l] = make([]float64, outDim)
		velW[l] = make([]float64, inDim*outDim)
		velB[l] = make([]float64, outDim)
	}

	return &MLP{
		Sizes:   append([]int(nil), sizes...),
		Weights: weights,
		Biases:  biases,
		VelW:    velW,
		VelB:    velB,
	}
}

func (m *MLP) Forward(input []float64) ([]float64, [][]float64) {
	acts := make([][]float64, len(m.Sizes))
	cur := append([]float64(nil), input...)
	acts[0] = cur
	numLayers := len(m.Weights)

	for l := 0; l < numLayers; l++ {
		inDim, outDim := m.Sizes[l], m.Sizes[l+1]
		w := m.Weights[l]
		b := m.Biases[l]
		next := make([]float64, outDim)
		isHidden := l < numLayers-1

		for o := 0; o < outDim; o++ {
			sum := b[o]
			for i := 0; i < inDim; i++ {
				sum += cur[i] * w[i*outDim+o]
			}
			if isHidden {
				next[o] = math.Tanh(sum)
			} else {
				next[o] = sum
			}
		}
		cur = next
		acts[l+1] = cur
	}
	return cur, acts
}

func softmax(logits []float64) []float64 {
	maxV := math.Inf(-1)
	for _, v := range logits {
		if v > maxV {
			maxV = v
		}
	}
	probs := make([]float64, len(logits))
	sum := 0.0
	for i, v := range logits {
		e := math.Exp(v - maxV)
		probs[i] = e
		sum += e
	}
	for i := range probs {
		probs[i] /= sum
	}
	return probs
}

func (m *MLP) TrainSample(input []float64, targetClass int, lr, momentum float64) float64 {
	logits, acts := m.Forward(input)
	probs := softmax(logits)
	loss := -math.Log(math.Max(probs[targetClass], 1e-12))

	dOut := probs
	dOut[targetClass] -= 1.0
	numLayers := len(m.Weights)

	for l := numLayers - 1; l >= 0; l-- {
		inDim, outDim := m.Sizes[l], m.Sizes[l+1]
		prevAct := acts[l]
		curAct := acts[l+1]
		w := m.Weights[l]
		b := m.Biases[l]
		vw := m.VelW[l]
		vb := m.VelB[l]
		isHidden := l < numLayers-1

		dZ := make([]float64, outDim)
		for o := 0; o < outDim; o++ {
			if isHidden {
				dZ[o] = dOut[o] * (1.0 - curAct[o]*curAct[o])
			} else {
				dZ[o] = dOut[o]
			}
		}

		dPrev := make([]float64, inDim)
		for i := 0; i < inDim; i++ {
			acc := 0.0
			wOff := i * outDim
			for o := 0; o < outDim; o++ {
				acc += dZ[o] * w[wOff+o]
				g := prevAct[i] * dZ[o]
				vw[wOff+o] = momentum*vw[wOff+o] + g
				w[wOff+o] -= lr * vw[wOff+o]
			}
			dPrev[i] = acc
		}
		for o := 0; o < outDim; o++ {
			vb[o] = momentum*vb[o] + dZ[o]
			b[o] -= lr * vb[o]
		}
		dOut = dPrev
	}
	return loss
}

func (m *MLP) Predict(input []float64) int {
	logits, _ := m.Forward(input)
	best := 0
	for i := 1; i < len(logits); i++ {
		if logits[i] > logits[best] {
			best = i
		}
	}
	return best
}
