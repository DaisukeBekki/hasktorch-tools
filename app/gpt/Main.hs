{-# LANGUAGE OverloadedStrings, RecordWildCards #-}

-- | [AI code] Train a small GPT-like model, and generate texts with it.
--
-- > DEVICE=cuda:0 stack run gpt -- train corpus.txt out steps=30000
-- > DEVICE=cpu    stack run gpt -- generate out "Once upon a time" temperature=0.8
-- > DEVICE=cuda:0 stack run gpt -- length out corpus.txt maxLen=512
--
-- The options and their default values are in 'trainDefaults' and 'generateDefaults'.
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
import qualified Data.Vector as V                         --vector
--hasktorch
import Torch.Tensor     (Tensor,asValue,shape,size,toDevice,reshape,sliceDim)
import Torch.Device     (Device(..),DeviceType(..))
import Torch.DType      (DType(..))
import Torch.Functional (Dim(..),KeepDim(..),embedding',toDType,logSoftmax,ge,flattenAll,sumDim)
import Torch.NN         (sample,flattenParameters,replaceParameters)
import Torch.Autograd   (toDependent,makeIndependent)
import Torch.Optim      (mkAdamW)
import Torch.Serialize  (save,load)
import Torch.Internal.Managed.Type.Context (manual_seed_L) --libtorch-ffi
--hasktorch-tools
import Torch.Device.Env   (getDevice)
import Torch.LangModel.GPT
import Torch.LangModel.GPTText
import Torch.LangModel.MLM (Vocab(..),tokenize,splitDocuments,vocabSize,encodeWords,decodeId,idTensor,unkId,numSpecials)
import Torch.Tensor.TensorFactories (asTensor'',randintIO')
import Torch.Train        (update)

type Options = M.Map String Double

trainDefaults, generateDefaults, lengthDefaults :: Options
trainDefaults = M.fromList [
  ("steps",30000), ("batch",64), ("seqLen",128), ("vocab",10000)
  , ("layers",4), ("heads",4), ("dimQK",64), ("dimFF",1024), ("dropout",0.1)
  , ("lr",3e-4), ("warmup",500), ("weightDecay",0.01)
  , ("evalEvery",1000), ("evalBatches",10), ("seed",42)
  , ("maxDocs",0) -- 0: all the documents
  , ("rope",0) -- 1: RoPE, 0: the sinusoidal encoding
  ]
generateDefaults = M.fromList [
  ("temperature",0.8) -- 0: always the most probable word
  , ("candidates",40), ("maxWords",200), ("samples",3), ("seed",1)
  ]
lengthDefaults = M.fromList [("maxLen",512), ("batch",8), ("bucket",64)]

main :: IO ()
main = do
  hSetBuffering stdout LineBuffering
  hSetEncoding stdout utf8
  args <- getArgs
  case args of
    ("train":corpus:outDir:rest) -> train corpus outDir =<< foldM readOption trainDefaults rest
    ("generate":outDir:beginning:rest) -> continue outDir (T.pack beginning) =<< foldM readOption generateDefaults rest
    ("length":outDir:corpus:rest) -> lengths outDir corpus =<< foldM readOption lengthDefaults rest
    _ -> ioError $ userError $ unlines [
      "usage: gpt train <corpus.txt> <output directory> [option=value ...]"
      , "       gpt generate <output directory> <beginning of a text> [option=value ...]"
      , "       gpt length <output directory> <corpus.txt> [option=value ...]"]

readOption :: Options -> String -> IO Options
readOption options arg = case break (== '=') arg of
  (name,'=':value) | name `M.member` options, Just v <- readMaybe value -> return $ M.insert name v options
  _ -> ioError $ userError $ "unknown option: " ++ arg ++ "\navailable: " ++ unwords (M.keys options)

int :: Options -> String -> Int
int options name = round $ options M.! name

float :: Options -> String -> Float
float options name = realToFrac $ options M.! name

hypParams :: Device -> Int -> Options -> GPTHypParams
hypParams dev vSize o =
  GPTHypParams dev vSize (int o "dimQK") (int o "heads") (int o "dimFF") (int o "layers") (o M.! "dropout")
  (if M.findWithDefault 0 "rope" o > 0 then Rotary else Sinusoidal)

train :: FilePath -> FilePath -> Options -> IO ()
train corpus outDir o = do
  dev <- getDevice
  manual_seed_L $ fromIntegral $ int o "seed"
  createDirectoryIfMissing True outDir
  putStrLn $ unwords [k ++ "=" ++ show v | (k,v) <- M.toList o]
  -- data: the last 5% of the documents are held out
  text <- T.decodeUtf8With T.lenientDecode <$> B.readFile corpus
  let limit = if int o "maxDocs" > 0 then take (int o "maxDocs") else id
      docs = map tokenize $ limit $ splitDocuments text
      nValid = max 1 $ length docs `div` 20
      (trainDocs,validDocs) = splitAt (length docs - nValid) docs
      vocab = buildGPTVocab (int o "vocab") trainDocs
      vSize = vocabSize vocab
      sequences = concatMap (nextWordSequences (int o "seqLen") . encodeDocument vocab)
      (trainSeqs,validSeqs) = (sequences trainDocs,sequences validDocs)
  when (null trainSeqs || null validSeqs) $ ioError $ userError "The corpus is too small."
  writeFile (outDir </> "options.txt") $ show o
  T.writeFile (outDir </> "vocab.txt") $ T.intercalate "\n" $ V.toList $ idToWord vocab
  let trainData = idTensor dev trainSeqs
      validData = idTensor dev validSeqs
      randomBatch dataset = do -- sequences chosen at random, with replacement
        indices <- toDType Int64 <$> randintIO' dev 0 (size 0 dataset) [int o "batch"]
        return $ nextWordBatch dev $ embedding' dataset indices
      count b = product $ shape $ answers b
  printf "documents: %d + %d, sequences: %d + %d, vocabulary: %d\n"
    (length trainDocs) (length validDocs) (length trainSeqs) (length validSeqs) vSize
  validBatches <- fmap (filter ((> 0) . count)) $ forM [1..int o "evalBatches"] $ \_ -> randomBatch validData
  when (null validBatches) $ ioError $ userError "No word to be predicted in the held-out data."
  let nAnswers = sum $ map count validBatches
      average f = sum [f b * fromIntegral (count b) | b <- validBatches] / fromIntegral nAnswers :: Double
      bigram = countBigrams vSize trainSeqs
      -- the best weight for the held-out data itself, in favor of the baseline
      (bigramBest,weight) = minimum [(average $ bigramLoss bigram w,w) | w <- [0.5,0.6,0.7,0.8,0.9,0.95]]
  printf "held-out words to be predicted: %d\n" nAnswers
  printf "loss by the uniform distribution: %.4f, by the frequency alone: %.4f, by the last word alone: %.4f (weight %.2f)\n"
    (log $ fromIntegral $ vSize - numSpecials :: Double) (average $ bigramLoss bigram 0) bigramBest weight
  -- model
  let hyp = hypParams dev vSize o
  model0 <- sample hyp
  printf "parameters: %d\n" $ sum $ map (product . shape . toDependent) $ flattenParameters model0
  let optimizer0 = mkAdamW 0 0.9 0.999 (float o "weightDecay") (flattenParameters model0)
      evaluate model = do
        results <- forM validBatches $ \b -> do
          let logits = gptLogitsAt hyp model False b
              loss = asValue (gptLoss b logits) * fromIntegral (count b) :: Float
              correct = gptAccuracy b logits
          loss `seq` correct `seq` return (loss,correct)
        performGC -- let libtorch free the tensors
        return (sum (map fst results) / fromIntegral nAnswers,
                100 * fromIntegral (sum $ map snd results) / fromIntegral nAnswers) :: IO (Float,Float)
      logFile = outDir </> "loss.csv"
      -- the training loss is given as a string, empty at the beginning
      report start step trainLoss model = do
        (loss,accuracy) <- evaluate model
        now <- getCurrentTime
        let seconds = realToFrac $ diffUTCTime now start :: Double
        printf "step %6d  train %s  valid %.4f  accuracy %5.2f%%  %.0f s\n" step trainLoss loss accuracy seconds
        appendFile logFile $ printf "%d,%s,%.4f,%.2f,%.1f\n" (step::Int) (trainLoss::String) loss accuracy seconds
      show' model = do -- a short greedy continuation, to see the progress
        ids <- generate hyp model Greedy (int o "seqLen") (eosId vocab) 40 $ encodeWords vocab $ tokenize "Once upon a time"
        T.putStrLn $ "  once upon a time | " <> detokenize (map (decodeId vocab) ids)
  writeFile logFile "step,train_loss,valid_loss,valid_accuracy,seconds\n"
  start <- getCurrentTime
  report start 0 "" model0
  show' model0
  sums <- newIORef (0::Float,0::Int)
  (model,_) <- (\f -> foldM f (model0,optimizer0) [1..int o "steps"]) $ \(m,opt) step -> do
    batch <- randomBatch trainData
    if count batch == 0 then return (m,opt) else do
      let loss = gptLoss batch $ gptLogitsAt hyp m True batch
          lossValue = asValue loss :: Float
      when (isNaN lossValue) $ ioError $ userError $ "The loss is NaN at step " ++ show step
      next <- update m opt loss $ asTensor'' dev $ learningRate step
      (total,n) <- readIORef sums
      let total' = total + lossValue
      total' `seq` writeIORef sums (total',n+1)
      when (step `mod` 20 == 0) performGC
      when (step `mod` int o "evalEvery" == 0 || step == int o "steps") $ do
        report start step (printf "%.4f" $ total' / fromIntegral (n+1)) (fst next)
        show' (fst next)
        writeIORef sums (0,0)
      return next
  -- saved as tensors on the CPU, to be read on any machine
  save (map (toDevice (Device CPU 0) . toDependent) $ flattenParameters model) $ outDir </> "gpt.model"
  where
    -- linear warm-up, and then linear decay to 0
    learningRate :: Int -> Float
    learningRate step =
      let s = fromIntegral step; w = max 1 $ float o "warmup"; n = float o "steps"
      in float o "lr" * min (s / w) (max 0 $ (n - s + 1) / max 1 (n - w + 1))

-- | The options, the vocabulary and the model saved by 'train'
loadModel :: Device -> FilePath -> IO (Options,Vocab,GPTHypParams,GPTParams)
loadModel dev outDir = do
  o <- read <$> readFile (outDir </> "options.txt")
  entries <- T.splitOn "\n" . T.decodeUtf8With T.lenientDecode <$> B.readFile (outDir </> "vocab.txt")
  let vocab = Vocab (M.fromList $ zip entries [0..]) (V.fromList entries)
      hyp = hypParams dev (vocabSize vocab) o
  model0 <- sample hyp
  tensors <- load $ outDir </> "gpt.model"
  model <- replaceParameters model0 <$> mapM (makeIndependent . toDevice dev) tensors
  return (o,vocab,hyp,model)

continue :: FilePath -> T.Text -> Options -> IO ()
continue outDir beginning g = do
  dev <- getDevice
  manual_seed_L $ fromIntegral $ int g "seed"
  (o,vocab,hyp,model) <- loadModel dev outDir
  let ws = tokenize beginning
      ids = encodeWords vocab ws
      unknown = [w | (w,i) <- zip ws ids, i == unkId]
      strategy = if float g "temperature" <= 0 then Greedy else Sampling (float g "temperature") (int g "candidates")
  when (null ids) $ ioError $ userError "The beginning is empty."
  when (not $ null unknown) $ T.putStrLn $ "(unknown words: " <> T.unwords unknown <> ")"
  forM_ [1..if strategy == Greedy then 1 else int g "samples"] $ \_ -> do
    new <- generate hyp model strategy (int o "seqLen") (eosId vocab) (int g "maxWords") ids
    T.putStrLn $ detokenize (ws ++ map (decodeId vocab) new) <> (if length new < int g "maxWords" then "" else " ...") <> "\n"

-- | The loss by the position in the held-out documents longer than maxLen words, read
-- (a) as a whole, up to maxLen words, and (b) cut into pieces of seqLen words as in training.
-- Beyond seqLen, (a) shows how the model works on longer contexts than in training.
lengths :: FilePath -> FilePath -> Options -> IO ()
lengths outDir corpus g = do
  dev <- getDevice
  (o,vocab,hyp,model) <- loadModel dev outDir
  text <- T.decodeUtf8With T.lenientDecode <$> B.readFile corpus
  let limit = if int o "maxDocs" > 0 then take (int o "maxDocs") else id
      docs = map tokenize $ limit $ splitDocuments text
      validDocs = drop (length docs - max 1 (length docs `div` 20)) docs -- as in 'train'
      trained = int o "seqLen"
      maxLen = int g "maxLen"
      bucket = int g "bucket"
      long = [take (maxLen+1) ids | ids <- map (encodeDocument vocab) validDocs, length ids > maxLen]
      vSize = gptVocabSize hyp
      -- the losses and the flags of the asked words <n,len>, for the inputs and the answers <n,len>
      losses :: Tensor -> Tensor -> (Tensor,Tensor)
      losses inputs answers' =
        let [n,len] = shape inputs
            logProbs = logSoftmax (Dim 1) $ gptLogits model $ reshape [n*len,-1] $ gptHidden hyp model False inputs
            picked = embedding' (reshape [-1,1] logProbs) (idTensor dev [i * vSize | i <- [0..n*len-1]] + flattenAll answers')
            asked = toDType Float $ answers' `ge` idTensor dev numSpecials
        in (negate (reshape [n,len] picked) * asked, asked)
      perPosition t = asValue (sumDim (Dim 0) RemoveDim Float t) :: [Float]
  when (maxLen `mod` trained /= 0) $ ioError $ userError "maxLen must be a multiple of seqLen."
  when (null long) $ ioError $ userError "No document is that long."
  printf "trained on %d words, %d held-out documents longer than %d words, %s\n"
    trained (length long) maxLen (show $ gptPosition hyp)
  sums <- forM (chunksOf (int g "batch") long) $ \rows -> do
    let n = length rows
        ids = idTensor dev rows                     -- <n,maxLen+1>
        inputs = sliceDim 1 0 maxLen 1 ids
        answers' = sliceDim 1 1 (maxLen+1) 1 ids
        pieces = maxLen `div` trained
        (whole,asked) = losses inputs answers'
        (cut,_) = losses (reshape [n*pieces,trained] inputs) (reshape [n*pieces,trained] answers')
        result = (perPosition whole, perPosition (reshape [n,maxLen] cut), perPosition asked)
    result `seq` performGC
    let (a,b,c) = result in sum a `seq` sum b `seq` sum c `seq` return result
  let add = foldr1 (zipWith (+))
      (whole,cut,asked) = (add [a | (a,_,_) <- sums], add [b | (_,b,_) <- sums], add [c | (_,_,c) <- sums])
      range from to xs = sum $ take (to-from+1) $ drop (from-1) xs
  printf "%-12s %8s %8s %8s\n" ("positions"::String) ("whole"::String) ("cut"::String) ("words"::String)
  forM_ [1,1+bucket..maxLen] $ \from -> do
    let to = from + bucket - 1
        n = range from to asked
    printf "%4d - %4d   %8.4f %8.4f %8.0f\n" from to (range from to whole / n) (range from to cut / n) n
  where
    chunksOf k xs = if null xs then [] else take k xs : chunksOf k (drop k xs)
