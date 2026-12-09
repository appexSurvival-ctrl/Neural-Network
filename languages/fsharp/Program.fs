open System
open NeuralNetworkFSharp

let makeMoons (count: int) (noise: float) (seed: int) =
    let rng = Random seed
    let half = count / 2
    let gauss () =
        let u1 = 1.0 - rng.NextDouble()
        let u2 = 1.0 - rng.NextDouble()
        sqrt (-2.0 * log u1) * cos (2.0 * Math.PI * u2) * noise

    let upper =
        [ for i in 0 .. half - 1 do
            let a = Math.PI * float i / float (max 1 (half - 1))
            yield ([| cos a + gauss (); sin a + gauss () |], 0) ]

    let lower =
        [ for i in 0 .. (count - half) - 1 do
            let a = Math.PI * float i / float (max 1 (count - half - 1))
            yield ([| 1.0 - cos a + gauss (); 1.0 - sin a - 0.5 + gauss () |], 1) ]

    upper @ lower

[<EntryPoint>]
let main _ =
    let trainData = makeMoons 180 0.12 7
    let valData = makeMoons 60 0.12 99
    let rng = Random 7
    let mutable net = NeuralNet.createNetwork 42 [ 2; 16; 16; 2 ]

    for epoch in 1 .. 80 do
        let shuffled = trainData |> List.sortBy (fun _ -> rng.Next())
        let lr = 0.04 * (1.0 - 0.7 * float epoch / 80.0)
        for (x, y) in shuffled do
            let updated, _ = NeuralNet.trainSample lr net x y
            net <- updated
        if epoch = 1 || epoch % 20 = 0 then
            let vLoss, vAcc = NeuralNet.evaluate net valData
            printfn "Epoch %2d/80 | val_loss=%.4f | val_acc=%.1f%%" epoch vLoss (vAcc * 100.0)

    let _, finalAcc = NeuralNet.evaluate net valData
    printfn "F# Functional Neural Network Final Val Accuracy: %.2f%%" (finalAcc * 100.0)
    if finalAcc < 0.90 then 1 else 0
