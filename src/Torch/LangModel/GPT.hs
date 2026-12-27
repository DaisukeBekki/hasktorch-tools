{-# LANGUAGE DeriveGeneric #-}

-- | [AI code] A GPT-like language model: predict the next word from the preceding words.
--
-- The body is the encoder in "Torch.Layer.ProtoType.Transformer". With the mask that hides the
-- following words, it works as the decoder without cross attention (Radford et al. 2018, 2019).
-- See app/gpt for a program for training and generation.
module Torch.LangModel.GPT (
  -- * Batches
  NextWordBatch(..)
  , nextWordBatch
  -- * Model
  , GPTHypParams(..)
  , GPTParams(..)
  , PositionEncoding(..)
  , gptMask
  , gptHidden
  , gptLogits
  , gptLogitsAt
  , gptLoss
  , gptAccuracy
  -- * Generation
  , Strategy(..)
  , generate
  -- * Baseline
  , Bigram
  , countBigrams
  , bigramLoss
  ) where

import Data.List       (foldl')                   --base
import GHC.Generics    (Generic)                  --base
import qualified Data.IntMap.Strict as IM         --containers
--hasktorch
import Torch.Tensor     (Tensor,shape,reshape,asValue,sliceDim)
import Torch.Device     (Device(..))
import Torch.DType      (DType(..))
import Torch.Functional (Dim(..),KeepDim(..),Diag(..),matmul,transpose,mulScalar,embedding',logSoftmax,softmax,
                         nllLoss',logicalAnd,gt,ge,ne,eq,nonzero,argmax,topK,tril,toDType,sumAll,flattenAll)
import Torch.NN         (Parameterized(..),Randomizable(..),Parameter,sample)
import Torch.Autograd   (toDependent,makeIndependent)
--hasktorch-tools
import Torch.LangModel.MLM (idTensor,padId,numSpecials)
import Torch.Layer.NonLinear (ActName(..))
import Torch.Layer.ProtoType.Transformer (TransformerHypParams(..),TransformerParams,PositionEncoding(..),encoder)
import Torch.Tensor.TensorFactories (asTensor'',randIO',randnIO',zeros',ones')

-- * Batches

data NextWordBatch = NextWordBatch {
  inputs :: Tensor      -- ^ <nBatches,seqLen> token ids
  , places :: Tensor    -- ^ <nAnswers> places in the flattened batch where the next word is asked
  , answers :: Tensor   -- ^ <nAnswers> the next words there
  }

-- | From sequences <nBatches,seqLen+1> made by 'nextWordSequences'.
-- The special tokens ([PAD] and [UNK]) are not asked.
nextWordBatch :: Device -> Tensor -> NextWordBatch
nextWordBatch dev sequences =
  let len = last $ shape sequences
      next = flattenAll $ sliceDim 1 1 len 1 sequences
      asked = reshape [-1] $ nonzero $ next `ge` idTensor dev numSpecials
  in NextWordBatch {
    inputs = sliceDim 1 0 (len-1) 1 sequences
    , places = asked
    , answers = reshape [-1] $ embedding' (reshape [-1,1] next) asked
    }

-- * Model

data GPTHypParams = GPTHypParams {
  gptDev :: Device
  , gptVocabSize :: Int
  , gptDimQK :: Int     -- ^ dimModel = gptDimQK * gptNHeads
  , gptNHeads :: Int
  , gptDimFF :: Int
  , gptNLayers :: Int
  , gptDropout :: Double
  , gptPosition :: PositionEncoding
  } deriving (Eq,Show)

data GPTParams = GPTParams {
  tokenEmbedding :: Parameter -- ^ <vocabSize,dimModel>
  , bodyParams :: TransformerParams
  , outputWeight :: Parameter -- ^ <vocabSize,dimModel>
  , outputBias :: Parameter   -- ^ <vocabSize>
  } deriving (Generic)
instance Parameterized GPTParams

instance Randomizable GPTHypParams GPTParams where
  sample GPTHypParams{..} = do
    let dimModel = gptDimQK * gptNHeads
    GPTParams
      <$> (makeIndependent =<< randnIO' gptDev [gptVocabSize,dimModel])
      <*> sample (TransformerHypParams gptDev True dimModel gptDimQK gptDimFF gptNHeads gptNLayers Relu)
      -- small weights: the model starts from an almost uniform distribution
      <*> (makeIndependent =<< mulScalar (0.02::Float) <$> randnIO' gptDev [gptVocabSize,dimModel])
      <*> makeIndependent (zeros' gptDev [gptVocabSize])

-- | True where the word (the last dimension) is visible from the position (the second one):
-- the word is not after the position, and is not a padding.
gptMask :: Device
  -> Tensor -- ^ <nBatches,seqLen> token ids
  -> Tensor -- ^ <nBatches,seqLen,seqLen>
gptMask dev tokens =
  let (nBatches,seqLen) = batchShape tokens
      notAfter = reshape [1,seqLen,seqLen] $ tril (Diag 0) (ones' dev [seqLen,seqLen]) `gt` asTensor'' dev (0::Float)
      notPadding = reshape [nBatches,1,seqLen] $ tokens `ne` idTensor dev padId
  in notAfter `logicalAnd` notPadding

batchShape :: Tensor -> (Int,Int)
batchShape tokens = case shape tokens of
  [nBatches,seqLen] -> (nBatches,seqLen)
  other -> error $ "illegal shape of token ids: " ++ show other

-- | Vectors of the positions, each of which depends only on the words up to there.
-- A sequence must not begin with a padding.
gptHidden :: GPTHypParams -> GPTParams
  -> Bool   -- ^ isTraining
  -> Tensor -- ^ <nBatches,seqLen> token ids
  -> Tensor -- ^ <nBatches,seqLen,dimModel>
gptHidden GPTHypParams{..} GPTParams{..} isTraining tokens =
  let -- scaled by sqrt dimModel as in "Attention Is All You Need"
      scale = sqrt $ fromIntegral $ gptDimQK * gptNHeads :: Float
      embedded = mulScalar scale $ embedding' (toDependent tokenEmbedding) tokens
  in encoder bodyParams gptDev gptNHeads gptDimQK gptDropout isTraining gptPosition (Just $ gptMask gptDev tokens) embedded

-- | Scores of all the words, for vectors of the shape <n,dimModel>
gptLogits :: GPTParams -> Tensor -> Tensor
gptLogits GPTParams{..} vectors =
  (vectors `matmul` transpose (Dim 0) (Dim 1) (toDependent outputWeight)) + toDependent outputBias

-- | Scores <nAnswers,vocabSize> of the next words
gptLogitsAt :: GPTHypParams -> GPTParams -> Bool -> NextWordBatch -> Tensor
gptLogitsAt hyp params isTraining NextWordBatch{..} =
  let hidden = gptHidden hyp params isTraining inputs
  in gptLogits params $ embedding' (reshape [-1,last $ shape hidden] hidden) places

-- | Mean cross entropy (in nats)
gptLoss :: NextWordBatch -> Tensor -> Tensor
gptLoss NextWordBatch{..} logits = nllLoss' answers $ logSoftmax (Dim 1) logits

-- | Number of the words that are predicted correctly by the best guess
gptAccuracy :: NextWordBatch -> Tensor -> Int
gptAccuracy NextWordBatch{..} logits =
  round (asValue (sumAll $ toDType Float $ argmax (Dim 1) RemoveDim logits `eq` answers) :: Float)

-- * Generation

data Strategy =
  Greedy -- ^ always the most probable word
  | Sampling {
      temperature :: Float  -- ^ below 1: safer, above 1: more various
      , candidates :: Int   -- ^ choose among this number of the most probable words
      }
  deriving (Eq,Show)

-- | Continue the words, until the end of the document or the given number of new words.
-- Only the new words are returned, without [EOS]. The whole context is computed again for each word.
generate :: GPTHypParams -> GPTParams -> Strategy
  -> Int   -- ^ length of the context (seqLen in training)
  -> Int   -- ^ id of [EOS]
  -> Int   -- ^ maximal number of new words
  -> [Int] -- ^ beginning, at least one word
  -> IO [Int]
generate hyp@GPTHypParams{..} params strategy seqLen eos maxNew = go maxNew . reverse
  where
    k = case strategy of
      Greedy -> 1
      Sampling{..} -> max 1 $ min candidates (gptVocabSize - numSpecials)
    heat = case strategy of
      Greedy -> 1
      Sampling{..} -> temperature
    go _ [] = error "generate: the beginning is empty"
    go 0 _ = return []
    go n reversed = do
      let context = reverse $ take seqLen reversed
          len = length context
          vector = sliceDim 0 (len-1) len 1 $ reshape [len,-1] $ gptHidden hyp params False $ idTensor gptDev [context]
          -- the special tokens are never generated
          logits = sliceDim 1 numSpecials gptVocabSize 1 $ gptLogits params vector
          (scores,best) = topK k (Dim 1) True True logits
          probs = asValue (reshape [-1] $ softmax (Dim 1) $ mulScalar (1/heat) scores) :: [Float]
          ids = map (+ numSpecials) (asValue (reshape [-1] best) :: [Int])
      r <- asValue <$> randIO' gptDev [1] :: IO Float
      let word = choose (r * sum probs) (zip ids probs)
      if word == eos then return [] else (word :) <$> go (n-1) (word : reversed)
    choose _ [] = error "generate: no candidate"
    choose _ [(i,_)] = i
    choose r ((i,p):rest) = if r < p then i else choose (r-p) rest

-- * Baseline

-- | Counts of the words by the preceding word, and of the words alone
data Bigram = Bigram {
  pairCounts :: IM.IntMap (IM.IntMap Int)
  , wordCounts :: IM.IntMap Int
  , nWords :: Int
  , nTypes :: Int
  }

countBigrams :: Int -- ^ vocabulary size
  -> [[Int]] -- ^ sequences made by 'nextWordSequences'
  -> Bigram
countBigrams vSize sequences = Bigram pairs' singles (sum $ IM.elems singles) (vSize - numSpecials)
  where
    pairs = [(a,b) | s <- sequences, (a,b) <- zip s (drop 1 s), b >= numSpecials]
    pairs' = foldl' (\m (a,b) -> IM.insertWith (\_ old -> IM.insertWith (+) b 1 old) a (IM.singleton b 1) m) IM.empty pairs
    singles = IM.unionsWith (+) $ IM.elems pairs'

-- | The loss of predicting the next word from the last word alone, comparable with 'gptLoss':
-- weight * (relative frequency after the last word) + (1 - weight) * (frequency, with one added).
-- With the weight 0, it is the loss by the frequency alone.
bigramLoss :: Bigram -> Double -> NextWordBatch -> Double
bigramLoss Bigram{..} weight NextWordBatch{..} = negate $ sum (map logProb asked) / fromIntegral (length asked)
  where
    asked = zip (asValue (reshape [-1] $ embedding' (reshape [-1,1] $ flattenAll inputs) places) :: [Int])
                (asValue answers :: [Int])
    logProb (a,b) =
      let after = IM.findWithDefault IM.empty a pairCounts
          total = sum $ IM.elems after
          bigram = if total == 0 then alone else fromIntegral (IM.findWithDefault 0 b after) / fromIntegral total
          alone = (1 + fromIntegral (IM.findWithDefault 0 b wordCounts)) / fromIntegral (nWords + nTypes)
      in log $ weight * bigram + (1 - weight) * alone
