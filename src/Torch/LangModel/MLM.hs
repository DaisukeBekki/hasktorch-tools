{-# LANGUAGE DeriveGeneric, OverloadedStrings #-}

-- | [AI code] Masked language model on top of the encoder in "Torch.Layer.ProtoType.Transformer".
--
-- A text is split into words, some of the words are hidden, and the model is trained to
-- restore them (Devlin et al. 2019, BERT). See app/mlm for a training program.
module Torch.LangModel.MLM (
  -- * Text to token ids
  tokenize
  , splitDocuments
  , Vocab(..)
  , buildVocab
  , vocabSize
  , encodeWords
  , decodeId
  , toSequences
  , idTensor
  , padId, unkId, maskId, numSpecials
  -- * Hiding words
  , MaskedBatch(..)
  , maskTokens
  -- * Model
  , MLMHypParams(..)
  , PositionEncoding(..)
  , MLMParams(..)
  , mlmHidden
  , mlmLogits
  , mlmLogitsAt
  , mlmLoss
  , mlmAccuracy
  -- * Baseline
  , unigramLogProbs
  , unigramLoss
  ) where

import Data.Char       (isAlphaNum,isSpace)       --base
import Data.List       (sortOn)                   --base
import Data.Ord        (Down(..))                 --base
import GHC.Generics    (Generic)                  --base
import qualified Data.Map.Strict as M             --containers
import qualified Data.Text as T                   --text
import qualified Data.Vector as V                 --vector
--hasktorch
import Torch.Tensor     (Tensor,TensorLike(..),shape,reshape,asValue)
import Torch.TensorOptions (defaultOpts,withDType,withDevice)
import Torch.Device     (Device(..))
import Torch.DType      (DType(..))
import Torch.Functional (Dim(..),KeepDim(..),matmul,transpose,mulScalar,embedding',logSoftmax,nllLoss',
                         logicalAnd,lt,ge,ne,eq,nonzero,argmax,toDType,sumAll,flattenAll)
import Torch.Functional.Internal (where')
import Torch.NN         (Parameterized(..),Randomizable(..),Parameter,sample)
import Torch.Autograd   (toDependent,makeIndependent)
--hasktorch-tools
import Torch.Layer.NonLinear (ActName(..))
import Torch.Layer.ProtoType.Transformer (TransformerHypParams(..),TransformerParams,PositionEncoding(..),encoder)
import Torch.Tensor.TensorFactories (asTensor'',randIO',randnIO',randintIO',zeros')

-- * Text to token ids

-- | Lower-case the text and split it into words and punctuation marks.
--
-- >>> tokenize "Tom didn't run. \"Why?\""
-- ["tom","didn't","run",".","\"","why","?","\""]
tokenize :: T.Text -> [T.Text]
tokenize text = go $ T.toLower $ T.map straighten text
  where
    go t = case T.uncons (T.dropWhile isSpace t) of
      Nothing -> []
      Just (c,rest)
        | isAlphaNum c -> let (word,rest') = spanWord (T.cons c rest) in word : go rest'
        | otherwise    -> T.singleton c : go rest
    -- an apostrophe is a part of the word only between letters (didn't)
    spanWord t =
      let (w,rest) = T.span isAlphaNum t
      in case T.uncons rest of
           Just ('\'',rest') | Just (c,_) <- T.uncons rest', isAlphaNum c ->
             let (w',rest'') = spanWord rest' in (T.concat [w,"'",w'],rest'')
           _ -> (w,rest)
    straighten c = case c of
      '\8216' -> '\''
      '\8217' -> '\''
      '\8220' -> '"'
      '\8221' -> '"'
      _ -> c

-- | Split at the lines @<|endoftext|>@ (as in TinyStories) if there are any,
-- and otherwise regard each non-empty line as a document (as in WikiText).
splitDocuments :: T.Text -> [T.Text]
splitDocuments text = filter (not . T.null) $ map T.strip $
  if separator `T.isInfixOf` text then T.splitOn separator text else T.lines text
  where separator = "<|endoftext|>"

data Vocab = Vocab {
  wordToId :: M.Map T.Text Int
  , idToWord :: V.Vector T.Text
  } deriving (Eq,Show)

padId, unkId, maskId, numSpecials :: Int
padId  = 0
unkId  = 1
maskId = 2
numSpecials = 3 -- ^ the ids of the ordinary words start here

-- | The special tokens and the most frequent words.
buildVocab :: Int -- ^ maximal size, including the special tokens
  -> [[T.Text]]
  -> Vocab
buildVocab maxSize docs = Vocab (M.fromList $ zip entries [0..]) (V.fromList entries)
  where
    counts = M.fromListWith (+) [(w,1::Int) | doc <- docs, w <- doc]
    frequent = map fst $ sortOn (\(w,n) -> (Down n,w)) $ M.toList counts
    entries = ["[PAD]","[UNK]","[MASK]"] ++ take (maxSize - numSpecials) frequent

vocabSize :: Vocab -> Int
vocabSize = V.length . idToWord

encodeWords :: Vocab -> [T.Text] -> [Int]
encodeWords Vocab{..} = map (\w -> M.findWithDefault unkId w wordToId)

decodeId :: Vocab -> Int -> T.Text
decodeId Vocab{..} i = idToWord V.! i

-- | Cut a document into sequences of the same length, padding the last one.
-- Pieces shorter than the minimal length are dropped, so that no sequence consists of paddings only.
toSequences :: Int -- ^ length of the sequences
  -> Int -- ^ minimal number of words (>= 1)
  -> [Int]
  -> [[Int]]
toSequences seqLen minLen ids = case splitAt seqLen ids of
  ([],_) -> []
  (piece,rest)
    | length piece < max 1 minLen -> toSequences seqLen minLen rest
    | otherwise -> take seqLen (piece ++ repeat padId) : toSequences seqLen minLen rest

-- | A tensor of token ids. (asTensor'' makes a tensor of floating point numbers even from integers.)
idTensor :: TensorLike a => Device -> a -> Tensor
idTensor dev ids = asTensor' ids $ withDType Int64 $ withDevice dev defaultOpts

-- * Hiding words

data MaskedBatch = MaskedBatch {
  maskedInput :: Tensor -- ^ <nBatches,seqLen> token ids given to the model
  , positions :: Tensor -- ^ <nTargets> places of the words to be restored, in the flattened batch
  , targets :: Tensor   -- ^ <nTargets> the original ids there
  }

-- | Choose 15% of the words to be restored. In the input, 80% of them are replaced by [MASK],
-- 10% by a random word, and 10% are left as they are. The special tokens are never chosen.
maskTokens :: Device
  -> Int    -- ^ vocabulary size
  -> Double -- ^ rate of the words to be restored (0.15 in BERT)
  -> Tensor -- ^ <nBatches,seqLen> token ids
  -> IO MaskedBatch
maskTokens dev vSize rate tokens = do
  let size = shape tokens
      number x = asTensor'' dev (x::Float)
      index i = idTensor dev (i::Int)
  choice <- randIO' dev size
  kind   <- randIO' dev size
  random <- toDType Int64 <$> randintIO' dev numSpecials vSize size
  let chosen = (choice `lt` number (realToFrac rate)) `logicalAnd` (tokens `ge` index numSpecials)
      hidden   = chosen `logicalAnd` (kind `lt` number 0.8)
      replaced = chosen `logicalAnd` (kind `ge` number 0.8) `logicalAnd` (kind `lt` number 0.9)
      places = reshape [-1] $ nonzero $ flattenAll chosen
  return MaskedBatch {
    maskedInput = where' hidden (index maskId) $ where' replaced random tokens
    , positions = places
    , targets = pick places $ flattenAll tokens
    }

-- | The elements of a vector at the given indices
pick :: Tensor -> Tensor -> Tensor
pick indices vector = reshape [-1] $ embedding' (reshape [-1,1] vector) indices

-- * Model

data MLMHypParams = MLMHypParams {
  mlmDev :: Device
  , mlmVocabSize :: Int
  , mlmDimQK :: Int     -- ^ dimModel = mlmDimQK * mlmNHeads
  , mlmNHeads :: Int
  , mlmDimFF :: Int
  , mlmNLayers :: Int
  , mlmDropout :: Double
  , mlmPosition :: PositionEncoding
  } deriving (Eq,Show)

data MLMParams = MLMParams {
  tokenEmbedding :: Parameter -- ^ <vocabSize,dimModel>
  , encoderParams :: TransformerParams
  , outputWeight :: Parameter -- ^ <vocabSize,dimModel>
  , outputBias :: Parameter   -- ^ <vocabSize>
  } deriving (Generic)
instance Parameterized MLMParams

instance Randomizable MLMHypParams MLMParams where
  sample MLMHypParams{..} = do
    let dimModel = mlmDimQK * mlmNHeads
    MLMParams
      <$> (makeIndependent =<< randnIO' mlmDev [mlmVocabSize,dimModel])
      <*> sample (TransformerHypParams mlmDev True dimModel mlmDimQK mlmDimFF mlmNHeads mlmNLayers Relu)
      -- small weights: the model starts from an almost uniform distribution
      <*> (makeIndependent =<< mulScalar (0.02::Float) <$> randnIO' mlmDev [mlmVocabSize,dimModel])
      <*> makeIndependent (zeros' mlmDev [mlmVocabSize])

-- | Contextual vectors of the words. The paddings are hidden from the attention.
mlmHidden :: MLMHypParams -> MLMParams
  -> Bool   -- ^ isTraining
  -> Tensor -- ^ <nBatches,seqLen> token ids
  -> Tensor -- ^ <nBatches,seqLen,dimModel>
mlmHidden MLMHypParams{..} MLMParams{..} isTraining tokens =
  let (nBatches,seqLen) = case shape tokens of
        [b,n] -> (b,n)
        other -> error $ "mlmHidden: illegal input shape: " ++ show other
      visible = reshape [nBatches,1,seqLen] $ tokens `ne` idTensor mlmDev padId
      -- scaled by sqrt dimModel as in "Attention Is All You Need"
      scale = sqrt $ fromIntegral $ mlmDimQK * mlmNHeads :: Float
      embedded = mulScalar scale $ embedding' (toDependent tokenEmbedding) tokens
  in encoder encoderParams mlmDev mlmNHeads mlmDimQK mlmDropout isTraining mlmPosition (Just visible) embedded

-- | Scores of all the words, for vectors of the shape <n,dimModel>
mlmLogits :: MLMParams -> Tensor -> Tensor
mlmLogits MLMParams{..} vectors =
  (vectors `matmul` transpose (Dim 0) (Dim 1) (toDependent outputWeight)) + toDependent outputBias

-- | Scores <nTargets,vocabSize> at the words to be restored
mlmLogitsAt :: MLMHypParams -> MLMParams -> Bool -> MaskedBatch -> Tensor
mlmLogitsAt hyp params isTraining MaskedBatch{..} =
  let hidden = mlmHidden hyp params isTraining maskedInput
      dimModel = last $ shape hidden
  in mlmLogits params $ embedding' (reshape [-1,dimModel] hidden) positions

-- | Mean cross entropy (in nats). The batch must have at least one word to be restored.
mlmLoss :: MaskedBatch -> Tensor -> Tensor
mlmLoss MaskedBatch{..} logits = nllLoss' targets $ logSoftmax (Dim 1) logits

-- | Number of the words that are restored correctly by the best guess
mlmAccuracy :: MaskedBatch -> Tensor -> Int
mlmAccuracy MaskedBatch{..} logits =
  round (asValue (sumAll $ toDType Float $ argmax (Dim 1) RemoveDim logits `eq` targets) :: Float)

-- * Baseline

-- | Log probabilities <vocabSize> of the words by their frequency alone.
-- One is added to each count, and the special tokens, which are never to be restored, are excluded.
unigramLogProbs :: Device -> Int -> [[Int]] -> Tensor
unigramLogProbs dev vSize sequences = asTensor'' dev logProbs
  where
    counts = M.fromListWith (+) [(i,1::Int) | s <- sequences, i <- s, i >= numSpecials]
    total = fromIntegral $ sum (M.elems counts) + vSize - numSpecials :: Double
    logProbs = [if i < numSpecials then -100
                else realToFrac $ log $ (1 + fromIntegral (M.findWithDefault 0 i counts)) / total
               | i <- [0..vSize-1]] :: [Float]

-- | The loss when every word is guessed by the frequency alone, comparable with 'mlmLoss'
unigramLoss :: Tensor -> MaskedBatch -> Float
unigramLoss logProbs MaskedBatch{..} =
  negate (asValue (sumAll $ pick targets logProbs)) / fromIntegral (product $ shape targets)
