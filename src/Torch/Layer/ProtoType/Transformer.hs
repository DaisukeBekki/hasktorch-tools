{-# LANGUAGE DeriveGeneric, RecordWildCards, DisambiguateRecordFields, DuplicateRecordFields #-}

module Torch.Layer.ProtoType.Transformer (
  TransformerHypParams(..)
  , TransformerParams(..)
  , AttentionHypParams(..)
  , AttentionParams(..)
  , LayerNormHypParams(..)
  , LayerNormParams(..)
  , sdpAttention
  , positionwiseFeedForward
  , normalize
  , attentionLayer
  , positionalEncoding
  , encoder
  , PositionEncoding(..)
  ) where 

import Prelude hiding (sqrt,sin,cos,exp)
import GHC.Generics                         --base
import Data.List          (foldl')          --base
import Control.Monad      (forM,unless)     --base
import System.IO.Unsafe   (unsafePerformIO) --base
import Data.Function      ((&))             --base
--hasktorch
import Torch.Tensor       (Tensor(..),shape,reshape,sliceDim)
import Torch.Device       (Device(..),DeviceType(..))
import Torch.DType        (DType(..))
import Torch.Functional   (Dim(..),KeepDim(..),mul,exp,sin,cos,matmul,sqrt,transpose,cat,stack,softmax,sumDim,dropout,unsqueeze,flattenAll,chunk,expand,logicalNot)
import Torch.Functional.Internal (layer_norm,maskedFillScalar)
import Torch.NN           (Parameterized(..),Randomizable(..),Parameter,sample)
import Torch.Autograd     (IndependentTensor(..),makeIndependent)
--hasktorch-tools
import Torch.Layer.Linear (LinearHypParams(..),LinearParams(..),linearLayer)
import Torch.Layer.MLP    (MLPHypParams(..),MLPParams(..),mlpLayer)
import Torch.Tensor.TensorFactories (asTensor'',zeros',ones')
import Torch.Layer.NonLinear (ActName(..))
import Torch.Layer.ProtoType.RoPE (RotaryAngles,rotaryAngles,applyRoPE)

-- | Backwards function application.
(.->) :: a -> (a -> b) -> b
(.->) = (&)

for :: [a] -> (a -> b) -> [b]
for = flip fmap

-- | Dropout with a pure type. It does nothing if isTraining is False.
dropoutLayer :: Double -- ^ dropoutProb
  -> Bool   -- ^ isTraining
  -> Tensor -- ^ input tensor
  -> Tensor -- ^ output tensor of the same shape
dropoutLayer dropoutProb isTraining = unsafePerformIO . (dropout dropoutProb isTraining)

debug :: Bool
debug = True

-- | How the positions of the words are given to the model
data PositionEncoding =
  Sinusoidal -- ^ added to the input (Vaswani et al. 2017)
  | Rotary   -- ^ rotating Q and K in each attention layer (RoPE, Su et al. 2021)
  deriving (Eq, Show)

data TransformerHypParams = TransformerHypParams {
  dev :: Device
  , hasBias :: Bool  -- ^ If False, then the layer does not use bias weights b_ih and b_hh.
  , dimInput :: Int  -- ^ The number of expected features in the input x
  , dimQK :: Int 
  , dimFF :: Int
  , nHeads :: Int
  , numLayers :: Int 
  , nonLinearity :: ActName
  } deriving (Eq, Show)

data TransformerParams = TransformerParams {
  inputEmbeddingParams :: LinearParams
  , encoderParamsStack :: [AttentionParams]
  , finalNormParams :: LayerNormParams -- ^ applied after the last layer (pre-LN)
  , denomNumerP :: Tensor
} deriving (Generic)
instance Parameterized TransformerParams -- Generic

instance Randomizable TransformerHypParams TransformerParams where
  sample TransformerHypParams{..} = do
    let dimModel = nHeads * dimQK
        denomP = asTensor'' dev $ - (log (10000::Float)) / (fromIntegral dimModel) -- | <> seqLen=5, dimModel=6
        numerP = asTensor'' dev $ [0,2..dimModel-1]                                -- | <dimModel/2>
    TransformerParams
      <$> sample (LinearHypParams dev hasBias dimInput dimModel)
      <*> forM [1..numLayers] (\_ ->
            sample (AttentionHypParams dev hasBias nHeads dimQK dimFF nonLinearity)
            )
      <*> sample (LayerNormHypParams dev dimModel)
      <*> return (denomP * numerP)

data AttentionHypParams = AttentionHypParams {
  dev :: Device
  , hasBias :: Bool
  , nHeads :: Int
  , dimQK :: Int
  , dimFF :: Int
  , nonLinearity :: ActName
} deriving (Eq, Show)

data AttentionParams = AttentionParams {
  attnNormParams :: LayerNormParams
  , genQKV :: LinearParams
  , outProj :: LinearParams -- ^ W^O, which mixes the outputs of the heads
  , mlpNormParams :: LayerNormParams
  , mlpParams :: MLPParams
  , denomA :: Tensor
} deriving (Generic)
instance Parameterized AttentionParams

instance Randomizable AttentionHypParams AttentionParams where
  sample AttentionHypParams{..} = do
    let dimModel = nHeads * dimQK
    AttentionParams
      <$> sample (LayerNormHypParams dev dimModel)
      <*> sample (LinearHypParams dev hasBias dimModel (dimModel*3))
      <*> sample (LinearHypParams dev hasBias dimModel dimModel)
      <*> sample (LayerNormHypParams dev dimModel)
      <*> sample (MLPHypParams dev dimModel [(dimFF,nonLinearity),(dimModel,Id)])
      <*> return (sqrt $ asTensor'' dev [(fromIntegral dimQK)::Float])

data LayerNormHypParams = LayerNormHypParams {
  dev :: Device
  , dimNorm :: Int -- ^ size of the last dimension
} deriving (Eq, Show)

data LayerNormParams = LayerNormParams {
  gamma :: Parameter  -- ^ scale <dimNorm>
  , beta :: Parameter -- ^ shift <dimNorm>
} deriving (Generic)
instance Parameterized LayerNormParams

instance Randomizable LayerNormHypParams LayerNormParams where
  sample LayerNormHypParams{..} =
    LayerNormParams
      <$> makeIndependent (ones' dev [dimNorm])
      <*> makeIndependent (zeros' dev [dimNorm])

attentionLayer :: AttentionParams 
  -> Device 
  -> Int    -- ^ nHeads
  -> Int    -- ^ dimQK
  -> Double -- ^ dropoutProb
  -> Bool   -- ^ isTraining (dropout is applied only if True)
  -> Maybe RotaryAngles -- ^ angles for RoPE, or Nothing
  -> Maybe Tensor -- ^ attention mask <nBatches|1,seqLen|1,seqLen> (query,key), True where the key is visible
  -> Tensor -- ^ input tensor <nBatches,seqLen,dimModel>
  -> Tensor -- ^ output tensor <nBatches,seqLen,dimModel>
attentionLayer AttentionParams{..} dev nHeads dimQK dropoutProb isTraining rope mask input = unsafePerformIO $ do
  let [nBatches,seqLen,dimModel] = shape input
  unless (dimModel == nHeads * dimQK) $ ioError $ userError $ "illegal input shape: " ++ (show $ shape input)
  let [q,k,v] = input                 -- | <nBatches,seqLen,dimModel>
              .-> normalize attnNormParams -- | <nBatches,seqLen,dimModel>
              .-> linearLayer genQKV  -- | <nBatches,seqLen,dimModel*3>
              .-> chunk 3 (Dim 2)     -- | [<nBatches,seqLen,dimModel>] of length 3
      x = sdpAttention dev nBatches nHeads seqLen dimQK denomA rope mask q k v -- | <nBatches,seqLen,dimModel>
          .-> linearLayer outProj -- | <nBatches,seqLen,dimModel>
          .-> dropoutLayer dropoutProb isTraining -- | <nBatches,seqLen,dimModel>
          .-> (+ input)     -- | <nBatches,seqLen,dimModel>
  return $ x
           .-> normalize mlpNormParams -- | <nBatches,seqLen,dimModel>
           .-> mlpLayer mlpParams -- | <nBatches,seqLen,dimModel>
           .-> dropoutLayer dropoutProb isTraining -- | <nBatches,seqLen,dimModel>
           .-> (+ x)              -- | <nBatches,seqLen,dimModel> -- residual Connection

-- | scaled dot-product (multi headed) attention
sdpAttention :: Device -- ^ device
  -> Int -- ^ numBatches
  -> Int -- ^ nHeads (of Q,K,V)
  -> Int -- ^ seq length
  -> Int -- ^ dimQK (of Q,K,V)
  -> Tensor -- ^ denominator
  -> Maybe RotaryAngles -- ^ angles for RoPE, or Nothing
  -> Maybe Tensor -- ^ attention mask <nBatches|1,seqLen|1,seqLen> (query,key), True where the key is visible
  -> Tensor -- ^ Q <nBatches,seqLen,dimModel>
  -> Tensor -- ^ K <nBatches,seqLen,dimModel> 
  -> Tensor -- ^ V <nBatches,seqLen,dimModel>
  -> Tensor -- ^ output <nBatches,seqLen,Heads*dimQK>
sdpAttention dev nBatches nHeads seqLen dimQK denomA rope mask q k v = 
  let splitHeads x = x                                 -- | <nBatches,seqLen,dimModel>
           .-> reshape [nBatches,seqLen,nHeads,dimQK]  -- | <nBatches,seqLen,nHeads,dimQK>
           .-> transpose (Dim 1) (Dim 2)               -- | <nBatches,nHeads,seqLen,dimQK>
      rotate x = case rope of -- RoPE rotates only Q and K
        Nothing -> x
        Just angles -> applyRoPE angles x
      q' = splitHeads q .-> rotate                     -- | <nBatches,nHeads,seqLen,dimQK>
      k' = splitHeads k .-> rotate                     -- | <nBatches,nHeads,seqLen,dimQK>
      v' = splitHeads v                                -- | <nBatches,nHeads,seqLen,dimQK>
      hide x = case mask of -- set the scores of the invisible keys to -infinity
        Nothing -> x
        Just m -> maskedFillScalar x (unsqueeze (Dim 1) (logicalNot m)) (-1/0)
      scores = (q' `matmul` transpose (Dim 2) (Dim 3) k') / denomA -- | <nBatches,nHeads,seqLen,seqLen> (query,key)
      output = softmax (Dim 3) (hide scores) `matmul` v'           -- | <nBatches,nHeads,seqLen,dimQK>
  in output
     .-> transpose (Dim 1) (Dim 2)              -- | <nBatches,seqLen,nHeads,dimQK>
     .-> reshape [nBatches,seqLen,nHeads*dimQK] -- | <nBatches,seqLen,nHeads*dimQK=dimModel>

-- The previous version, kept for study. It computes the same value, one query (word) at a time:
-- for each i, the i-th query is compared with all the keys, and the results are concatenated.
-- The version above does this for all the queries by one matrix product, which is much faster.
{-
sdpAttention dev nBatches nHeads seqLen dimQK denomA mask q k v = 
  let q' = q                                           -- | <nBatches,seqLen,dimModel>
           .-> reshape [nBatches,seqLen,nHeads,dimQK]  -- | <nBatches,seqLen,nHeads,dimQK>
           .-> transpose (Dim 1) (Dim 2)               -- | <nBatches,nHeads,seqLen,dimQK>
      k' = k                                           -- | <nBatches,seqLen,dimModel>
           .-> reshape [nBatches,seqLen,nHeads,dimQK,1]  -- | <nBatches,seqLen,nHeads,dimQK,1>
           .-> transpose (Dim 1) (Dim 2)               -- | <nBatches,nHeads,seqLen,dimQK,1>
      v' = v                                           -- | <nBatches,seqLen,dimModel>
           .-> reshape [nBatches,seqLen,nHeads,dimQK]   -- | <nBatches,seqLen,nHeads,dimQK>
           .-> transpose (Dim 1) (Dim 2)               -- | <nBatches,nHeads,seqLen,dimQK>
      hidden = fmap (\m -> expand (logicalNot m) False [nBatches,seqLen,seqLen]) mask
      hide i x = case hidden of -- set the scores of the invisible keys to -infinity
        Nothing -> x
        Just h -> maskedFillScalar x (h .-> sliceDim 1 i (i+1) 1 .-> reshape [nBatches,1,seqLen,1]) (-1/0)
      a = for [0..(seqLen-1)] $ \i -> 
           q'                                       -- | <nBatches,nHeads,seqLen,dimQK>
           .-> sliceDim 2 i (i+1) 1                 -- | <nBatches,nHeads,1,dimQK>
           .-> reshape [nBatches,nHeads,1,1,dimQK]  -- | <nBatches,nHeads,1,1,dimQK>
           .-> (flip matmul) k'                     -- | <nBatches,nHeads,seqLen,1,1> broadcasting q
           .-> reshape [nBatches,nHeads,seqLen,1]   -- | <nBatches,nHeads,seqLen,1>
           .-> (\x ->  x / denomA)                   -- | <nBatches,nHeads,seqLen,1>
           .-> hide i                               -- | <nBatches,nHeads,seqLen,1>
           .-> softmax (Dim 2)                      -- | <nBatches,nHeads,seqLen,1>
           .-> (flip mul) v'                        -- | <nBatches,nHeads,seqLen,dimQK>
           .-> sumDim (Dim 2) KeepDim Float         -- | <nBatches,nHeads,1,dimQK>
  in a               -- | [<nBatches,nHeads,1,dimQK>] of length seqLen
     .-> cat (Dim 2) -- | <nBatches,nHeads,seqLen,dimQK>
     .-> transpose (Dim 1) (Dim 2) -- | <nBatches,seqLen,nHeads,dimQK>
     .-> reshape [nBatches,seqLen,nHeads*dimQK]-- | <nBatches,seqLen,nHeads*dimQK=dimModel>
-}

positionwiseFeedForward :: MLPParams -- ^ 
  -> Device -- ^ device
  -> Int    -- ^ dimFF (of the hidden layer of MLP)
  -> Tensor -- ^ input <nBatches,seqLen,dimModel>
  -> Tensor -- ^ output <nBatches,seqLen,dimModel>
positionwiseFeedForward mlpParams dev dimFF input = 
  mlpLayer mlpParams $ input

-- | Layer normalization over the last dimension: gamma * (x - mean) / sqrt (var + eps) + beta
normalize :: LayerNormParams
  -> Tensor         -- ^ input  <nBatches,seqLen,dimModel>
  -> Tensor         -- ^ output <nBatches,seqLen,dimModel>
normalize LayerNormParams{..} input =
  layer_norm input [last $ shape input] (toDependent gamma) (toDependent beta) 1e-5 False

positionalEncoding :: Device -- ^ dev
  -> Int -- ^ seqLen
  -> Int    -- ^ dimModel
  -> Tensor -- ^ denom * numer2
  -- -> Tensor -- ^ input tensor <seqLen,dimModel>
  -> Tensor -- ^ output tensor <seqLen,dimModel>
positionalEncoding dev seqLen dimModel denomNumerP = unsafePerformIO $ do
  let position = ((map fromIntegral [0..seqLen-1])::[Float]) -- | [0..seqLen-1]::[Float]
                 .-> asTensor'' dev          -- | <seqLen>
                 .-> unsqueeze (Dim 1)       -- | <seqLen,1>
                 .-> (* exp (denomNumerP))   -- | <seqLen,dimModel/2> = <5,3>
  return $ [sin position,cos position]       -- | [<seqLen,dimModel/2>] of length 2
           .-> map flattenAll                -- | [<seqLen * dimModel/2>] of length 2
           .-> map (unsqueeze (Dim 1))       -- | [<seqLen * dimModel/2, 1>] of length 2
           .-> cat (Dim 1)                   -- | <seqLen*dimModel/2, 2>
           .-> reshape [seqLen,dimModel]     -- | <seqLen,dimModel>

encoder :: TransformerParams
  -> Device -- ^ dev
  -> Int    -- ^ nHeads
  -> Int    -- ^ dimQK
  -> Double -- ^ dropoutProb
  -> Bool   -- ^ isTraining (dropout is applied only if True)
  -> PositionEncoding
  -> Maybe Tensor -- ^ attention mask <nBatches|1,seqLen|1,seqLen> (query,key), True where the key is visible
  -> Tensor -- ^ input tensor  <nBatches,seqLen,dimInput>
  -> Tensor -- ^ output tensor <nBatches,seqLen,dimModel
encoder TransformerParams{..} dev nHeads dimQK dropoutProb isTraining posEnc mask input = unsafePerformIO $ do
  let [_,seqLen,_] = shape input
      addPosition x = case posEnc of
        Sinusoidal -> x + positionalEncoding dev seqLen (nHeads*dimQK) denomNumerP
        Rotary -> x                                                                 -- | given in each attention layer
      rope = case posEnc of
        Sinusoidal -> Nothing
        Rotary -> Just $ rotaryAngles dev seqLen dimQK                              -- | (<seqLen,dimQK/2>,<seqLen,dimQK/2>)
      embedLayer = input
                   .-> linearLayer inputEmbeddingParams                             -- | <nBatches,seqLen,dimModel>
                   .-> addPosition                                                  -- | <nBatches,seqLen,dimModel>
                   .-> dropoutLayer dropoutProb isTraining                          -- | <nBatches,seqLen,dimModel>
  return $ normalize finalNormParams $
           foldl' (\x layer -> layer x) -- | foldl' :: (b -> a -> b) -> b -> [a] -> b2
                  embedLayer
                  [attentionLayer attentionParam dev nHeads dimQK dropoutProb isTraining rope mask | attentionParam <- encoderParamsStack]


