namespace NeuralNetworkFSharp

open System

type Layer =
    { InDim: int
      OutDim: int
      Weights: float[,]
      Bias: float[] }

type Network = Layer list

module NeuralNet =
    let private tanh x = Math.Tanh x
    let private tanhDeriv y = 1.0 - y * y

    let initLayer (rng: Random) inDim outDim : Layer =
        let scale = sqrt (1.0 / float inDim)
        let weights =
            Array2D.init inDim outDim (fun _ _ ->
                let u1 = 1.0 - rng.NextDouble()
                let u2 = 1.0 - rng.NextDouble()
                sqrt (-2.0 * log u1) * cos (2.0 * Math.PI * u2) * scale)
        { InDim = inDim
          OutDim = outDim
          Weights = weights
          Bias = Array.zeroCreate outDim }

    let createNetwork seed (dims: int list) : Network =
        let rng = Random seed
        dims
        |> List.pairwise
        |> List.map (fun (i, o) -> initLayer rng i o)

    let private forwardLayer (useActivation: bool) (input: float[]) (layer: Layer) =
        let out =
            Array.init layer.OutDim (fun o ->
                let mutable acc = layer.Bias.[o]
                for i = 0 to layer.InDim - 1 do
                    acc <- acc + input.[i] * layer.Weights.[i, o]
                if useActivation then tanh acc else acc)
        out

    let forward (net: Network) (input: float[]) =
        let lastIdx = List.length net - 1
        let rec loop idx cur acc =
            match net |> List.tryItem idx with
            | None -> (cur, List.rev acc)
            | Some layer ->
                let isHidden = idx < lastIdx
                let act = forwardLayer isHidden cur layer
                loop (idx + 1) act ((cur, act, isHidden) :: acc)
        loop 0 input []

    let private softmax (logits: float[]) =
        let m = Array.max logits
        let exps = logits |> Array.map (fun z -> exp (z - m))
        let s = Array.sum exps
        exps |> Array.map (fun e -> e / s)

    let trainSample (lr: float) (net: Network) (x: float[]) (targetClass: int) =
        let logits, cache = forward net x
        let probs = softmax logits
        let loss = -log (max probs.[targetClass] 1e-12)

        let dLogits = Array.copy probs
        dLogits.[targetClass] <- dLogits.[targetClass] - 1.0

        let pairs = List.zip net cache |> List.rev

        let updatedRev, _ =
            pairs
            |> List.fold
                (fun (accLayers, dOut: float[]) (layer, (inp: float[], out: float[], isHidden)) ->
                    let dZ =
                        if isHidden then
                            Array.map2 (fun g y -> g * tanhDeriv y) dOut out
                        else
                            dOut

                    let dIn =
                        Array.init layer.InDim (fun i ->
                            let mutable s = 0.0
                            for o = 0 to layer.OutDim - 1 do
                                s <- s + dZ.[o] * layer.Weights.[i, o]
                            s)

                    let newWeights =
                        Array2D.init layer.InDim layer.OutDim (fun i o ->
                            layer.Weights.[i, o] - lr * inp.[i] * dZ.[o])

                    let newBias =
                        Array.init layer.OutDim (fun o -> layer.Bias.[o] - lr * dZ.[o])

                    let updated = { layer with Weights = newWeights; Bias = newBias }
                    (updated :: accLayers, dIn))
                ([], dLogits)

        (updatedRev, loss)

    let evaluate (net: Network) (samples: (float[] * int) list) =
        let mutable totalLoss = 0.0
        let mutable correct = 0
        for (x, y) in samples do
            let logits, _ = forward net x
            let probs = softmax logits
            totalLoss <- totalLoss - log (max probs.[y] 1e-12)
            let pred = probs |> Array.indexed |> Array.maxBy snd |> fst
            if pred = y then correct <- correct + 1
        let n = float (List.length samples)
        (totalLoss / n, float correct / n)
