{-# LANGUAGE DataKinds #-}
{-# LANGUAGE GADTs #-}
{-# LANGUAGE KindSignatures #-}
{-# LANGUAGE RankNTypes #-}
{-# LANGUAGE ScopedTypeVariables #-}
{-# LANGUAGE TypeOperators #-}

module TypeSafeNN
  ( Vec (..)
  , Layer (..)
  , Network (..)
  , vFromList
  , vToList
  , vMap
  , vZipWith
  , vDot
  , forwardNet
  , trainStep
  , predictClass
  ) where

import Data.Kind (Type)
import GHC.TypeNats (Nat, type (+), KnownNat)

-- | Length-indexed vector enforcing dimension safety at compile time.
data Vec :: Nat -> Type -> Type where
  VNil  :: Vec 0 a
  VCons :: a -> Vec n a -> Vec (1 + n) a

instance Functor (Vec n) where
  fmap _ VNil        = VNil
  fmap f (VCons x xs) = VCons (f x) (fmap f xs)

vMap :: (a -> b) -> Vec n a -> Vec n b
vMap = fmap

vZipWith :: (a -> b -> c) -> Vec n a -> Vec n b -> Vec n c
vZipWith _ VNil         VNil         = VNil
vZipWith f (VCons x xs) (VCons y ys) = VCons (f x y) (vZipWith f xs ys)

vSum :: Num a => Vec n a -> a
vSum VNil         = 0
vSum (VCons x xs) = x + vSum xs

vDot :: Num a => Vec n a -> Vec n a -> a
vDot a b = vSum (vZipWith (*) a b)

vToList :: Vec n a -> [a]
vToList VNil         = []
vToList (VCons x xs) = x : vToList xs

vFromList :: [a] -> (forall n. Vec n a -> r) -> r
vFromList []       k = k VNil
vFromList (x : xs) k = vFromList xs (\v -> k (VCons x v))

-- | Dense layer mapping i inputs to o outputs.
data Layer (i :: Nat) (o :: Nat) = Layer
  { layerWeights :: Vec o (Vec i Double)
  , layerBiases  :: Vec o Double
  }

-- | Type-safe feed-forward neural network indexed by input and output sizes.
data Network :: Nat -> Nat -> Type where
  OutLayer :: Layer i o -> Network i o
  (:&~)    :: KnownNat h => Layer i h -> Network h o -> Network i o

infixr 5 :&~

forwardLayer :: Layer i o -> Vec i Double -> Vec o Double
forwardLayer (Layer ws bs) x =
  vZipWith (\wRow b -> vDot wRow x + b) ws bs

forwardNet :: Network i o -> Vec i Double -> Vec o Double
forwardNet (OutLayer l) x = forwardLayer l x
forwardNet (l :&~ rest) x = forwardNet rest (vMap tanh (forwardLayer l x))

softmaxList :: [Double] -> [Double]
softmaxList xs =
  let m = maximum xs
      exps = map (\v -> exp (v - m)) xs
      s = sum exps
   in map (/ s) exps

-- | Backpropagation step updating weights via SGD with cross-entropy loss.
trainStep :: Double -> Network i o -> Vec i Double -> Int -> (Network i o, Double)
trainStep lr net0 input target =
  let (updated, dLoss, _) = go net0 input
   in (updated, dLoss)
  where
    go :: forall a b. Network a b -> Vec a Double -> (Network a b, Double, Vec a Double)
    go (OutLayer (Layer ws bs)) x =
      let logits = forwardLayer (Layer ws bs) x
          probs  = softmaxList (vToList logits)
          loss   = -log (max 1e-12 (probs !! target))
          dLogit = zipWith (\idx p -> if idx == target then p - 1.0 else p) [0 ..] probs
          dVec   = zipVecWithList logits dLogit (\_ g -> g)
          (ws', bs', dIn) = updateLayer ws bs x dVec
       in (OutLayer (Layer ws' bs'), loss, dIn)
    go (Layer ws bs :&~ rest) x =
      let z      = forwardLayer (Layer ws bs) x
          h      = vMap tanh z
          (rest', loss, dH) = go rest h
          dZ     = vZipWith (\g y -> g * (1.0 - y * y)) dH h
          (ws', bs', dIn) = updateLayer ws bs x dZ
       in (Layer ws' bs' :&~ rest', loss, dIn)

    zipVecWithList :: Vec n p -> [q] -> (p -> q -> r) -> Vec n r
    zipVecWithList VNil         _        _ = VNil
    zipVecWithList (VCons p ps) (q : qs) f = VCons (f p q) (zipVecWithList ps qs f)
    zipVecWithList (VCons _ _)  []       _ = error "length mismatch"

    updateLayer
      :: Vec o' (Vec i' Double)
      -> Vec o' Double
      -> Vec i' Double
      -> Vec o' Double
      -> (Vec o' (Vec i' Double), Vec o' Double, Vec i' Double)
    updateLayer ws bs x dZ =
      let ws' = vZipWith (\wRow dz -> vZipWith (\w xi -> w - lr * dz * xi) wRow x) ws dZ
          bs' = vZipWith (\b dz -> b - lr * dz) bs dZ
          dIn = transposeMul ws dZ x
       in (ws', bs', dIn)

    transposeMul :: Vec o' (Vec i' Double) -> Vec o' Double -> Vec i' Double -> Vec i' Double
    transposeMul VNil _ template = vMap (const 0.0) template
    transposeMul (VCons wRow ws) (VCons dz dzs) template =
      let acc = transposeMul ws dzs template
       in vZipWith (\w a -> w * dz + a) wRow acc

predictClass :: Network i o -> Vec i Double -> Int
predictClass net x =
  let xs = vToList (forwardNet net x)
   in snd $ maximum (zip xs [0 ..])
