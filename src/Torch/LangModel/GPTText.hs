{-# LANGUAGE OverloadedStrings #-}

-- | [AI code] Texts for "Torch.LangModel.GPT": the end of a document, sequences for predicting
-- the next word, and turning generated words back into a text.
-- The tokenizer and the vocabulary are those of "Torch.LangModel.MLM".
module Torch.LangModel.GPTText (
  eosWord
  , buildGPTVocab
  , eosId
  , encodeDocument
  , nextWordSequences
  , detokenize
  ) where

import qualified Data.Map.Strict as M             --containers
import qualified Data.Text as T                   --text
--hasktorch-tools
import Torch.LangModel.MLM (Vocab(..),buildVocab,encodeWords,padId)

-- | The word put at the end of each document. No text has it, since 'tokenize' splits the brackets.
eosWord :: T.Text
eosWord = "[EOS]"

-- | The vocabulary with 'eosWord'
buildGPTVocab :: Int -- ^ maximal size, including the special tokens
  -> [[T.Text]]
  -> Vocab
buildGPTVocab maxSize docs = buildVocab maxSize $ map (++ [eosWord]) docs

eosId :: Vocab -> Int
eosId Vocab{..} = M.findWithDefault (error "The vocabulary does not have [EOS].") eosWord wordToId

-- | Token ids of a document, with [EOS] at the end
encodeDocument :: Vocab -> [T.Text] -> [Int]
encodeDocument vocab ws = encodeWords vocab $ ws ++ [eosWord]

-- | Cut a document into sequences of seqLen + 1 words: the first seqLen words are the input, and
-- the last seqLen words are the answers. Two successive sequences share one word, so that every
-- word but the first is an answer exactly once.
--
-- >>> nextWordSequences 3 [3,4,5,6,7,8]
-- [[3,4,5,6],[6,7,8,0]]
nextWordSequences :: Int -> [Int] -> [[Int]]
nextWordSequences seqLen ids = case ids of
  (_:_:_) -> take (seqLen+1) (ids ++ replicate seqLen padId) : nextWordSequences seqLen (drop seqLen ids)
  _ -> []

-- | Put the words together, without spaces before punctuation marks and inside quotation marks.
--
-- >>> detokenize ["\"","hi",",","tom","!","\"","she","said","."]
-- "\"hi, tom!\" she said."
detokenize :: [T.Text] -> T.Text
detokenize = T.concat . go False True
  where
    -- inside: in a quotation, glued: no space before the next word
    go _ _ [] = []
    go inside glued (w:ws)
      | w == "\"" && inside       = w : go False False ws
      | w == "\""                 = space glued : w : go True True ws
      | w `elem` closing          = w : go inside False ws
      | otherwise                 = space glued : w : go inside (w == "(") ws
    space glued = if glued then "" else " "
    closing = [".",",","!","?",";",":",")"]
