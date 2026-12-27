{-# LANGUAGE OverloadedStrings, RecordWildCards #-}

-- | [AI code] Train a small masked language model.
--
-- > DEVICE=cpu stack run mlm -- corpus.txt out steps=2000 layers=2
--
-- The options and their default values are in 'defaults'.
-- The losses are written to out/loss.csv, and the parameters to out/mlm.model.
module Main where

import Control.Monad      (foldM,forM,forM_,when)          --base
import Data.IORef         (newIORef,readIORef,writeIORef) --base
import System.Directory   (createDirectoryIfMissing)      --directory
import System.Environment (getArgs)                       --base
import System.FilePath    ((</>))                         --filepath
import System.IO          (hSetBuffering,hSetEncoding,stdout,utf8,BufferMode(..)) --base
import System.Mem         (performGC)                     --base
import Text.Printf        (printf)                        --base
import Text.Read          (readMaybe)                     --base
import Data.Time.Clock    (getCurrentTime,diffUTCTime)    --time
import qualified Data.ByteString as B                     --bytestring
import qualified Data.Map.Strict as M                     --containers
import qualified Data.Text as T                           --text
import qualified Data.Text.IO as T                        --text
import qualified Data.Text.Encoding as T                  --text
import qualified Data.Text.Encoding.Error as T            --text
--hasktorch
import Torch.Tensor     (asValue,reshape,shape)
import Torch.Device     (Device)
import Torch.DType      (DType(..))
import Torch.Functional (Dim(..),embedding',topK,softmax,toDType)
import Torch.NN         (sample,flattenParameters)
import Torch.Autograd   (toDependent)
import Torch.Optim      (mkAdamW)
import Torch.Internal.Managed.Type.Context (manual_seed_L) --libtorch-ffi
--hasktorch-tools
import Torch.Device.Env   (getDevice)
import Torch.LangModel.MLM
import Torch.Tensor.TensorFactories (asTensor'',randintIO')
import Torch.Train        (update,saveParams)

defaults :: M.Map String Double
defaults = M.fromList [
  ("steps",2000), ("batch",64), ("seqLen",64), ("vocab",10000)
  , ("layers",4), ("heads",4), ("dimQK",64), ("dimFF",1024), ("dropout",0.1)
  , ("lr",3e-4), ("warmup",500), ("weightDecay",0.01)
  , ("evalEvery",200), ("evalBatches",10), ("seed",42)
  , ("maxDocs",0) -- 0: all the documents
  , ("rope",0) -- 1: RoPE, 0: the sinusoidal encoding
  ]

main :: IO ()
main = do
  hSetBuffering stdout LineBuffering
  hSetEncoding stdout utf8
  args <- getArgs
  case args of
    (corpus:outDir:rest) -> do
      options <- foldM readOption defaults rest
      train corpus outDir options
    _ -> ioError $ userError "usage: mlm <corpus.txt> <output directory> [option=value ...]"

readOption :: M.Map String Double -> String -> IO (M.Map String Double)
readOption options arg = case break (== '=') arg of
  (name,'=':value) | name `M.member` options, Just v <- readMaybe value -> return $ M.insert name v options
  _ -> ioError $ userError $ "unknown option: " ++ arg ++ "\navailable: " ++ unwords (M.keys options)

train :: FilePath -> FilePath -> M.Map String Double -> IO ()
train corpus outDir options = do
  dev <- getDevice
  manual_seed_L $ fromIntegral $ int "seed"
  createDirectoryIfMissing True outDir
  putStrLn $ unwords [k ++ "=" ++ show v | (k,v) <- M.toList options]
  -- data: the last 5% of the documents are held out
  text <- T.decodeUtf8With T.lenientDecode <$> B.readFile corpus
  let limit = if int "maxDocs" > 0 then take (int "maxDocs") else id
      docs = map tokenize $ limit $ splitDocuments text
      nValid = max 1 $ length docs `div` 20
      (trainDocs,validDocs) = splitAt (length docs - nValid) docs
      vocab = buildVocab (int "vocab") trainDocs
      vSize = vocabSize vocab
      sequences = concatMap (toSequences seqLen 8 . encodeWords vocab)
      (trainSeqs,validSeqs) = (sequences trainDocs,sequences validDocs)
      unknown = let ids = filter (/= padId) $ concat validSeqs
                in 100 * fromIntegral (length $ filter (== unkId) ids) / fromIntegral (max 1 $ length ids) :: Double
  when (null trainSeqs || null validSeqs) $ ioError $ userError "The corpus is too small."
  T.writeFile (outDir </> "vocab.txt") $ T.unlines $ map (decodeId vocab) [0..vSize-1]
  let trainData = idTensor dev trainSeqs
      validData = idTensor dev validSeqs
      unigram = unigramLogProbs dev vSize trainSeqs
  printf "documents: %d + %d, sequences: %d + %d, vocabulary: %d, unknown words: %.2f%%\n"
    (length trainDocs) (length validDocs) (length trainSeqs) (length validSeqs) vSize unknown
  -- the held-out words to be restored are fixed, so that the losses are comparable
  validBatches <- fmap (filter hasTarget) $ forM [1..int "evalBatches"] $ \_ ->
    maskTokens dev vSize 0.15 =<< randomBatch dev validData
  when (null validBatches) $ ioError $ userError "No word to be restored in the held-out data."
  let nTargets = sum $ map (product . shape . targets) validBatches
      average f = sum [f b * fromIntegral (product $ shape $ targets b) | b <- validBatches] / fromIntegral nTargets :: Float
      baseline = average $ unigramLoss unigram
  printf "held-out words to be restored: %d, loss by the frequency alone: %.4f, by the uniform distribution: %.4f\n"
    nTargets baseline (log $ fromIntegral $ vSize - numSpecials :: Float)
  -- model
  let hyp = MLMHypParams dev vSize (int "dimQK") (int "heads") (int "dimFF") (int "layers") (options M.! "dropout")
                (if options M.! "rope" > 0 then Rotary else Sinusoidal)
  model0 <- sample hyp
  printf "parameters: %d\n" $ sum $ map (product . shape . toDependent) $ flattenParameters model0
  let optimizer0 = mkAdamW 0 0.9 0.999 (float "weightDecay") (flattenParameters model0)
      evaluate model = do
        results <- forM validBatches $ \b -> do
          let logits = mlmLogitsAt hyp model False b
              n = product $ shape $ targets b
              loss = asValue (mlmLoss b logits) * fromIntegral n :: Float
              correct = mlmAccuracy b logits
          loss `seq` correct `seq` return (loss,correct)
        performGC -- let libtorch free the tensors
        return (sum (map fst results) / fromIntegral nTargets,
                100 * fromIntegral (sum $ map snd results) / fromIntegral nTargets) :: IO (Float,Float)
      logFile = outDir </> "loss.csv"
      report start step trainLoss model = do -- the training loss is given as a string, empty at the beginning
        (loss,accuracy) <- evaluate model
        now <- getCurrentTime
        let seconds = realToFrac $ diffUTCTime now start :: Double
        printf "step %6d  train %s  valid %.4f  accuracy %5.2f%%  %.0f s\n" (step::Int) (trainLoss::String) loss accuracy seconds
        appendFile logFile $ printf "%d,%s,%.4f,%.2f,%.1f\n" step trainLoss loss accuracy seconds
  writeFile logFile "step,train_loss,valid_loss,valid_accuracy,seconds\n"
  start <- getCurrentTime
  report start (0::Int) ("" :: String) model0
  sums <- newIORef (0::Float,0::Int)
  (model,_) <- (\f -> foldM f (model0,optimizer0) [1..int "steps"]) $ \(m,opt) step -> do
    batch <- maskTokens dev vSize 0.15 =<< randomBatch dev trainData
    if not (hasTarget batch) then return (m,opt) else do
      let loss = mlmLoss batch $ mlmLogitsAt hyp m True batch
          lossValue = asValue loss :: Float
      when (isNaN lossValue) $ ioError $ userError $ "The loss is NaN at step " ++ show step
      next <- update m opt loss $ asTensor'' dev $ learningRate step
      (total,count) <- readIORef sums
      let total' = total + lossValue
      total' `seq` writeIORef sums (total',count+1)
      when (step `mod` 20 == 0) performGC
      when (step `mod` int "evalEvery" == 0 || step == int "steps") $ do
        report start step (printf "%.4f" $ total' / fromIntegral (count+1)) (fst next)
        writeIORef sums (0,0)
      return next
  saveParams model $ outDir </> "mlm.model"
  forM_ examples $ guess dev hyp vocab model
  where
    int name = round $ options M.! name :: Int
    float name = realToFrac $ options M.! name :: Float
    seqLen = int "seqLen"
    hasTarget b = product (shape $ targets b) > 0
    -- sequences chosen at random, with replacement
    randomBatch dev dataset = do
      indices <- toDType Int64 <$> randintIO' dev 0 (head $ shape dataset) [int "batch"]
      return $ embedding' dataset indices
    -- linear warm-up, and then linear decay to 0
    learningRate :: Int -> Float
    learningRate step =
      let s = fromIntegral step; w = max 1 $ float "warmup"; n = float "steps"
      in float "lr" * min (s / w) (max 0 $ (n - s + 1) / max 1 (n - w + 1))

-- | Print the best guesses for the words written as [MASK].
guess :: Device -> MLMHypParams -> Vocab -> MLMParams -> [T.Text] -> IO ()
guess dev hyp vocab model sentence = do
  let ids = map (\w -> if w == "[MASK]" then maskId else head $ encodeWords vocab [w]) sentence
      hidden = mlmHidden hyp model False $ idTensor dev [ids]
      place = length $ takeWhile (/= maskId) ids
      vector = embedding' (reshape [length ids,-1] hidden) $ idTensor dev [place]
      (probs,best) = topK 5 (Dim 1) True True $ softmax (Dim 1) $ mlmLogits model vector
      answers = zip (asValue (reshape [-1] best) :: [Int]) (asValue (reshape [-1] probs) :: [Float])
  T.putStrLn $ T.unwords sentence
  putStrLn $ "  " ++ unwords [T.unpack (decodeId vocab i) ++ printf " (%.2f)" p | (i,p) <- answers]

examples :: [[T.Text]]
examples = map T.words [
  "once upon a [MASK] , there was a little girl named lily ."
  , "she liked to play with her [MASK] in the park ."
  , "the dog was very [MASK] and wagged his tail ."
  , "tom and his [MASK] went to the store to buy some food ."
  , "\" thank you , mom ! \" [MASK] the boy ."
  ]
