-- | [AI code] Rotary position embedding (RoPE; Su et al. 2021, "RoFormer").
--
-- Instead of adding the positions to the input, each pair of dimensions (2i,2i+1) of the queries
-- and the keys at the position m is rotated by the angle m * theta_i, where
-- theta_i = 10000^(-2i/dimQK). The inner product of a query at m and a key at n then depends
-- only on the vectors and on m - n, the relative position. The values are not rotated.
module Torch.Layer.ProtoType.RoPE (
  RotaryAngles
  , rotaryAngles
  , applyRoPE
  ) where

import Prelude hiding (sin,cos)               --base
import Data.Function      ((&))               --base
--hasktorch
import Torch.Tensor       (Tensor,shape,reshape,sliceDim)
import Torch.Device       (Device(..))
import Torch.Functional   (Dim(..),sin,cos,stack)
--hasktorch-tools
import Torch.Tensor.TensorFactories (asTensor'')

-- | cos and sin of the angles, both <seqLen,dimQK/2>
type RotaryAngles = (Tensor,Tensor)

rotaryAngles :: Device
  -> Int -- ^ seqLen
  -> Int -- ^ dimQK (even)
  -> RotaryAngles
rotaryAngles dev seqLen dimQK
  | odd dimQK = error $ "RoPE needs an even dimQK: " ++ show dimQK
  | otherwise =
      let thetas = [10000 ** (-2 * fromIntegral i / fromIntegral dimQK) | i <- [0 .. dimQK `div` 2 - 1]] :: [Double]
          angles = asTensor'' dev [[realToFrac (fromIntegral m * theta) :: Float | theta <- thetas] | m <- [0..seqLen-1]]
      in (cos angles, sin angles)

-- | Rotate the vectors at each position
applyRoPE :: RotaryAngles
  -> Tensor -- ^ <nBatches,nHeads,seqLen,dimQK>
  -> Tensor -- ^ <nBatches,nHeads,seqLen,dimQK>
applyRoPE (c,s) x =
  let [nBatches,nHeads,seqLen,dimQK] = shape x
      half = dimQK `div` 2
      pairs = reshape [nBatches,nHeads,seqLen,half,2] x       -- (x_2i, x_2i+1)
      part j = pairs & sliceDim 4 j (j+1) 1 & reshape [nBatches,nHeads,seqLen,half]
      (x1,x2) = (part 0, part 1)                              -- <nBatches,nHeads,seqLen,dimQK/2>
      c' = reshape [1,1,seqLen,half] $ sliceDim 0 0 seqLen 1 c -- <1,1,seqLen,dimQK/2>
      s' = reshape [1,1,seqLen,half] $ sliceDim 0 0 seqLen 1 s
  in stack (Dim 4) [x1 * c' - x2 * s', x1 * s' + x2 * c']      -- <nBatches,nHeads,seqLen,dimQK/2,2>
     & reshape [nBatches,nHeads,seqLen,dimQK]
