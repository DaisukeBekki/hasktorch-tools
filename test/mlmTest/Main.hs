{-# LANGUAGE OverloadedStrings, RecordWildCards #-}

-- | [AI code] Tests of Torch.LangModel.MLM
module Main where

import Control.Monad    (foldM,unless)                --base
import System.Exit      (exitFailure)                 --base
import Test.HUnit                                     --HUnit
import qualified Data.Text as T                       --text
--hasktorch
import Torch.Tensor     (asValue,shape,reshape,sliceDim)
import Torch.NN         (sample,flattenParameters)
import Torch.Optim      (mkAdamW)
import qualified Torch.Functional as F
import Torch.Internal.Managed.Type.Context (manual_seed_L)
--hasktorch-tools
import Torch.Device.Env (getDevice)
import Torch.LangModel.MLM
import Torch.Tensor.TensorFactories (asTensor'')
import Torch.Train      (update)

main :: IO ()
main = do
  dev <- getDevice
  manual_seed_L 1
  let vocab = buildVocab 6 [["a","b","a","c"],["a","b","d"]]
      vSize = 50
      -- 200 sequences of 40 words and 10 paddings; [UNK] at the head
      rows = [unkId : [numSpecials + (i*7+j) `mod` (vSize-numSpecials) | j <- [1..39]] ++ replicate 10 padId | i <- [1..200]] :: [[Int]]
      tokens = idTensor dev rows
      ints t = asValue (reshape [-1] t) :: [Int]
  batch <- maskTokens dev vSize 0.15 tokens
  let original = concat rows
      input = ints $ maskedInput batch
      places = ints $ positions batch
      atPlaces = [(original !! p, input !! p) | p <- places]
      rate f = fromIntegral (length $ filter f atPlaces) / fromIntegral (length atPlaces) :: Double
      others = [(o,i) | (k,o,i) <- zip3 [0..] original input, k `notElem` places]
      near x y = abs (x-y) < 0.05
      hyp = MLMHypParams dev vSize 8 2 32 2 0 Sinusoidal
      small = idTensor dev (take 4 rows)
      -- the same sentence with and without paddings
      short = idTensor dev [take 6 (rows !! 0)]
      long = idTensor dev [take 6 (rows !! 0) ++ [padId,padId,padId]]
  model <- sample hyp
  fixed <- maskTokens dev vSize 0.15 small
  let loss m = mlmLoss fixed $ mlmLogitsAt hyp m True fixed
      step (m,o) _ = update m o (loss m) (asTensor'' dev (3e-3::Float))
      value t = asValue t :: Float
  (trained,_) <- foldM step (model, mkAdamW 0 0.9 0.999 0 (flattenParameters model)) [1..300::Int]
  counts <- runTestTT $ TestList [
    "tokenize" ~: ["tom","didn't","run",".","\"","why","?","\""] ~=? tokenize "Tom didn't run. \"Why?\""
    , "tokenize, curly quotes" ~: ["\"","it's","'"] ~=? tokenize "\8220It\8217s\8217"
    , "documents" ~: ["a b","c"] ~=? splitDocuments "a b\n<|endoftext|>\nc\n<|endoftext|>\n"
    , "lines" ~: ["a b","c"] ~=? splitDocuments "a b\n\n c \n"
    , "vocabulary" ~: ["[PAD]","[UNK]","[MASK]","a","b","c"] ~=? map (decodeId vocab) [0..vocabSize vocab-1]
    , "unknown word" ~: [3,unkId,4] ~=? encodeWords vocab (["a","d","b"]::[T.Text])
    , "sequences" ~: [[3,4,5],[6,7,padId]] ~=? toSequences 3 2 [3,4,5,6,7]
    , "short pieces are dropped" ~: [[3,4,5]] ~=? toSequences 3 2 [3,4,5,6]
    , "targets are the original words" ~: map fst atPlaces ~=? ints (targets batch)
    , "special tokens are not chosen" ~: True ~=? all ((>= numSpecials) . fst) atPlaces
    , "other words are unchanged" ~: True ~=? all (uncurry (==)) others
    , "15% are chosen" ~: True ~=? near 0.15 (fromIntegral (length places) / (200*39))
    , "80% are [MASK]" ~: True ~=? near 0.8 (rate ((== maskId) . snd))
    , "about 10% are unchanged" ~: True ~=? near 0.1 (rate (uncurry (==)))
    , "replaced by ordinary words" ~: True ~=? all (\(_,i) -> i == maskId || i >= numSpecials) atPlaces
    , "paddings do not change the result" ~: True ~=?
        value (F.max $ F.abs $ mlmHidden hyp model False short - sliceDim 1 0 6 1 (mlmHidden hyp model False long)) < 1e-4
    , "shape of the scores" ~: [length (ints $ targets fixed),vSize] ~=? shape (mlmLogitsAt hyp model False fixed)
    , "first loss is near the uniform one" ~: True ~=? abs (value (loss model) - log (fromIntegral vSize)) < 0.3
    , "a small batch can be memorized" ~: True ~=? value (loss trained) < 0.05
    , "all of its words are restored" ~: length (ints $ targets fixed) ~=? mlmAccuracy fixed (mlmLogitsAt hyp trained False fixed)
    ]
  unless (errors counts + failures counts == 0) exitFailure
