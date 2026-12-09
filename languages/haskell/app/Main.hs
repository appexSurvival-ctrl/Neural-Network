{-# LANGUAGE DataKinds #-}

module Main where

import System.Exit (exitFailure)
import TypeSafeNN

type N2 = 'S ('S 'Z)
type N4 = 'S ('S N2)

vec2 :: Double -> Double -> Vec N2 Double
vec2 a b = VCons a (VCons b VNil)

vec4 :: Double -> Double -> Double -> Double -> Vec N4 Double
vec4 a b c d = VCons a (VCons b (VCons c (VCons d VNil)))

initNet :: Network N2 N2
initNet =
  let l1 :: Layer N2 N4
      l1 = Layer
        (vec4
          (vec2 0.7 (-0.6))
          (vec2 (-0.5) 0.8)
          (vec2 0.9 0.4)
          (vec2 (-0.4) (-0.9)))
        (vec4 0.1 (-0.1) 0.05 0.0)
      l2 :: Layer N4 N2
      l2 = Layer
        (vec2
          (vec4 0.5 (-0.4) 0.3 0.2)
          (vec4 (-0.3) 0.6 (-0.2) 0.4))
        (vec2 0.0 0.0)
   in l1 :&~ OutLayer l2

main :: IO ()
main = do
  let xorSamples :: [(Vec N2 Double, Int)]
      xorSamples =
        [ (vec2 (-1) (-1), 0)
        , (vec2 (-1) 1, 1)
        , (vec2 1 (-1), 1)
        , (vec2 1 1, 0)
        ]

      runEpochs :: Int -> Network N2 N2 -> Network N2 N2
      runEpochs 0 net = net
      runEpochs n net =
        let net' = foldl (\cur (x, y) -> fst (trainStep 0.08 cur x y)) net xorSamples
         in runEpochs (n - 1) net'

      trained = runEpochs 250 initNet
      preds   = map (\(x, y) -> (predictClass trained x, y)) xorSamples
      correct = length (filter (uncurry (==)) preds)

  putStrLn $ "Haskell Type-Safe Network (2 -> 4 -> 2) XOR accuracy: "
    ++ show correct ++ "/" ++ show (length xorSamples)
  if correct /= length xorSamples
    then exitFailure
    else pure ()
