-- | [AI code] Tests of Torch.Layer.ProtoType.RoPE
module Main where

import Control.Monad    (unless)                --base
import System.Exit      (exitFailure)           --base
import Test.HUnit                               --HUnit
--hasktorch
import Torch.Tensor     (asValue,reshape,sliceDim)
import Torch.Functional (Dim(..),KeepDim(..),matmul,transpose,sumDim,expand)
import qualified Torch.Functional as F
import Torch.DType      (DType(..))
import Torch.Internal.Managed.Type.Context (manual_seed_L)
--hasktorch-tools
import Torch.Device.Env (getDevice)
import Torch.Layer.ProtoType.RoPE
import Torch.Tensor.TensorFactories (asTensor'',randnIO')

main :: IO ()
main = do
  dev <- getDevice
  manual_seed_L 1
  let seqLen = 12; d = 8
      angles = rotaryAngles dev seqLen d
      distance a b = asValue (F.max $ F.abs $ a - b) :: Float
      norms x = sumDim (Dim 3) RemoveDim Float (x * x)
  x <- randnIO' dev [2,3,seqLen,d]
  q0 <- randnIO' dev [1,1,1,d]
  k0 <- randnIO' dev [1,1,1,d]
  let rotated = applyRoPE angles x
      everywhere v = expand v False [1,1,seqLen,d] -- the same vector at every position
      q = applyRoPE angles $ everywhere q0
      k = applyRoPE angles $ everywhere k0
      scores = reshape [seqLen,seqLen] $ q `matmul` transpose (Dim 2) (Dim 3) k -- (m,n)
      shifted = sliceDim 0 1 seqLen 1 . sliceDim 1 1 seqLen 1
      unshifted = sliceDim 0 0 (seqLen-1) 1 . sliceDim 1 0 (seqLen-1) 1
      two = applyRoPE (rotaryAngles dev 3 2) $ asTensor'' dev [[[[1,0],[1,0],[0,1::Float]]]]
  counts <- runTestTT $ TestList [
    "position 0 is not rotated" ~: True ~=? distance (sliceDim 2 0 1 1 rotated) (sliceDim 2 0 1 1 x) < 1e-6
    , "lengths are kept" ~: True ~=? distance (norms rotated) (norms x) < 1e-4
    , "scores depend only on m - n" ~: True ~=? distance (shifted scores) (unshifted scores) < 1e-4
    , "scores are not constant" ~: True ~=? distance (sliceDim 0 0 1 1 scores) (sliceDim 0 1 2 1 scores) > 1e-3
    , "dimQK = 2, by hand" ~: True ~=?
        distance two (asTensor'' dev [[[[1,0],[cos 1,sin 1],[-(sin 2),cos 2::Float]]]]) < 1e-6
    , "shorter sequences use the first angles" ~: True ~=?
        distance (applyRoPE angles $ sliceDim 2 0 5 1 x) (sliceDim 2 0 5 1 rotated) < 1e-6
    ]
  unless (errors counts + failures counts == 0) exitFailure
