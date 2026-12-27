{-# LANGUAGE OverloadedStrings, RecordWildCards #-}

-- | [AI code] Tests of Torch.LangModel.GPT and Torch.LangModel.GPTText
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
import Torch.LangModel.GPT
import Torch.LangModel.GPTText
import Torch.LangModel.MLM (tokenize,vocabSize,encodeWords,decodeId,idTensor,padId,unkId,numSpecials)
import Torch.Tensor.TensorFactories (asTensor'')
import Torch.Train      (update)

main :: IO ()
main = do
  dev <- getDevice
  manual_seed_L 1
  let texts = ["Tom has a red ball.","Lily has a big dog, and the dog is happy!","\"Hi, Tom!\" Lily said."] :: [T.Text]
      docs = map tokenize texts
      vocab = buildGPTVocab 100 docs
      vSize = vocabSize vocab
      eos = eosId vocab
      seqLen = 16
      encoded = map (encodeDocument vocab) docs
      batch = nextWordBatch dev $ idTensor dev $ concatMap (nextWordSequences seqLen) encoded
      hyp = GPTHypParams dev vSize 8 2 32 2 0 Sinusoidal
      hidden m rows = gptHidden hyp m False $ idTensor dev (rows::[[Int]])
      distance a b = asValue (F.max $ F.abs $ a - b) :: Float
      firsts n = sliceDim 1 0 n 1
      (r1,r2,r3) = ([3,4,5,6,7,8],[3,4,5,9,10,11],[12,4,5,6,7,8])
      ints t = asValue (reshape [-1] t) :: [Int]
      odd' = nextWordBatch dev $ idTensor dev [[3,unkId,4,5,padId],[6,7,padId,padId,padId::Int]]
      pairs = countBigrams 10 [[3,4,3,4,5,padId]]
      ask = nextWordBatch dev $ idTensor dev [[3,4::Int]]
      near x y = abs (x-y) < (1e-4::Double)
      hypR = hyp { gptPosition = Rotary }
      lastOf m h rows = sliceDim 1 2 3 1 $ gptHidden h m False $ idTensor dev (rows::[[Int]])
  model <- sample hyp
  modelR <- sample hypR
  let loss m = gptLoss batch $ gptLogitsAt hyp m True batch
      step (m,o) _ = update m o (loss m) (asTensor'' dev (3e-3::Float))
      value t = asValue t :: Float
  (trained,_) <- foldM step (model, mkAdamW 0 0.9 0.999 0 (flattenParameters model)) [1..300::Int]
  let continue m strategy = generate hyp m strategy seqLen eos 30
      beginning doc = splitAt 2 (init doc) -- without [EOS]
  recalled <- mapM (continue trained Greedy . fst . beginning) encoded
  single <- continue trained (Sampling 1 1) $ fst $ beginning $ encoded !! 1
  various <- continue model (Sampling 5 1000) [3]
  long <- continue model (Sampling 5 1000) $ replicate 40 3
  counts <- runTestTT $ TestList [
    "sequences" ~: [[3,4,5,6],[6,7,8,padId]] ~=? nextWordSequences 3 [3,4,5,6,7,8]
    , "sequences, just fit" ~: [[3,4,5,6]] ~=? nextWordSequences 3 [3,4,5,6]
    , "sequences, too short" ~: [] ~=? nextWordSequences 3 [3]
    , "detokenize" ~: "\"hi, tom!\" she said." ~=? detokenize ["\"","hi",",","tom","!","\"","she","said","."]
    , "tokenize and detokenize" ~: map T.toLower texts ~=? map detokenize docs
    , "a document ends with [EOS]" ~: "[EOS]" ~=? decodeId vocab (last $ head encoded)
    , "answers are the next words" ~: concatMap (drop 1) encoded ~=? ints (answers batch)
    , "special tokens are not asked" ~: ([4,5,7],[1,2,4]) ~=? (ints $ answers odd', ints $ places odd')
    , "mask" ~: [True,False,False, True,True,False, True,True,False] ~=?
        (asValue (reshape [-1] $ gptMask dev $ idTensor dev [[3,4,padId::Int]]) :: [Bool])
    , "following words are invisible" ~: 0 ~=? distance (firsts 3 $ hidden model [r1]) (firsts 3 $ hidden model [r2])
    , "following words are invisible after training" ~: 0 ~=? distance (firsts 3 $ hidden trained [r1]) (firsts 3 $ hidden trained [r2])
    , "rotary: following words are invisible" ~: 0 ~=?
        distance (firsts 3 $ gptHidden hypR modelR False $ idTensor dev [r1]) (firsts 3 $ gptHidden hypR modelR False $ idTensor dev [r2])
    , "sinusoidal: the word order matters" ~: True ~=? distance (lastOf model hyp [[3,4,5]]) (lastOf model hyp [[4,3,5]]) > 1e-4
    , "rotary: the word order matters" ~: True ~=? distance (lastOf modelR hypR [[3,4,5]]) (lastOf modelR hypR [[4,3,5]]) > 1e-4
    , "preceding words are visible" ~: True ~=? distance (sliceDim 1 5 6 1 $ hidden model [r1]) (sliceDim 1 5 6 1 $ hidden model [r3]) > 1e-4
    , "paddings do not change the result" ~: True ~=?
        distance (hidden model [r1]) (firsts 6 $ hidden model [r1 ++ [padId,padId]]) < 1e-4
    , "shape of the scores" ~: [length $ ints $ answers batch,vSize] ~=? shape (gptLogitsAt hyp model False batch)
    , "first loss is near the uniform one" ~: True ~=? abs (value (loss model) - log (fromIntegral vSize)) < 0.3
    , "a small corpus is memorized and recalled" ~: map (snd . beginning) encoded ~=? recalled
    , "one candidate is the same as greedy" ~: recalled !! 1 ~=? single
    , "special tokens are not generated" ~: True ~=? all (>= numSpecials) (various ++ long)
    , "bigram: only one word follows" ~: True ~=? near 0 (bigramLoss pairs 1 $ nextWordBatch dev $ idTensor dev [[5,padId],[3,4::Int]])
    , "bigram: frequency alone" ~: True ~=? near (negate $ log $ 3/11) (bigramLoss pairs 0 ask)
    , "bigram: mixture" ~: True ~=? near (negate $ log $ 0.5 + 0.5*3/11) (bigramLoss pairs 0.5 ask)
    , "words of the beginning" ~: ["tom","has"] ~=? map (decodeId vocab) (encodeWords vocab ["tom","has"])
    ]
  unless (errors counts + failures counts == 0) exitFailure
