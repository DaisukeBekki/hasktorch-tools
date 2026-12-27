-- | [AI code] Choose the device at run time by the environment variable @DEVICE@.
--
-- > DEVICE=cpu    stack run xor-mlp
-- > DEVICE=cuda:0 stack run xor-mlp
--
-- The names follow the examples of hasktorch: @cpu@, @cuda@ (= @cuda:0@), @cuda:N@, @mps@.
-- If @DEVICE@ is not set, the first GPU is used when there is one, and the CPU otherwise.
-- To choose among the GPUs of a shared machine, set @CUDA_VISIBLE_DEVICES@;
-- the chosen GPU is then seen as @cuda:0@.
module Torch.Device.Env (
  getDevice,
  parseDevice,
  chooseDevice
  ) where

import Data.Char          (isDigit,toLower)          --base
import Data.List          (find)                     --base
import Data.Maybe         (fromMaybe)                --base
import System.Environment (lookupEnv)                --base
import System.IO          (hPutStrLn,stderr)         --base
--hasktorch
import Torch.Device       (Device(..),DeviceType(..))
--libtorch-ffi
import Torch.Internal.Managed.Type.Context (getNumGPUs,hasMPS)

-- | Read @DEVICE@, report the device in use to stderr, and return it.
-- Fails when @DEVICE@ is ill-formed or the device is not available,
-- instead of silently falling back to the CPU.
getDevice :: IO Device
getDevice = do
  value <- lookupEnv "DEVICE"
  available <- availableDevices
  case chooseDevice available value of
    Left message -> ioError $ userError message
    Right device -> do
      hPutStrLn stderr $ "Device: " ++ showDevice device ++ maybe " (DEVICE is not set)" (const "") value
      return device

-- | The CPU, the GPUs visible to this process, and MPS if any.
availableDevices :: IO [Device]
availableDevices = do
  numGPUs <- getNumGPUs
  mps <- hasMPS
  return $ [Device CPU 0]
    ++ [Device CUDA (fromIntegral i) | i <- takeWhile (< numGPUs) [0..]]
    ++ [Device MPS 0 | mps /= 0]

-- | Choose a device from the available ones, given the value of @DEVICE@.
chooseDevice :: [Device] -> Maybe String -> Either String Device
chooseDevice available Nothing =
  Right $ fromMaybe (Device CPU 0) $ find ((== CUDA) . deviceType) available
chooseDevice available (Just value) =
  case parseDevice value of
    Nothing -> Left $ "DEVICE=" ++ value ++ " is ill-formed. Use cpu, cuda, cuda:N or mps."
    Just device
      | device `elem` available -> Right device
      | otherwise -> Left $ "DEVICE=" ++ value ++ " is not available. Available: "
                            ++ unwords (map showDevice available)

-- | >>> parseDevice "cuda:1"
-- Just (Device {deviceType = CUDA, deviceIndex = 1})
parseDevice :: String -> Maybe Device
parseDevice value = case break (== ':') (map toLower value) of
  ("cpu","")  -> Just $ Device CPU 0
  ("mps","")  -> Just $ Device MPS 0
  ("cuda","") -> Just $ Device CUDA 0
  ("cuda",':':index)
    | not (null index) && all isDigit index && length index <= 3 -> Just $ Device CUDA (read index)
  _ -> Nothing

showDevice :: Device -> String
showDevice (Device CPU _)      = "cpu"
showDevice (Device CUDA index) = "cuda:" ++ show index
showDevice (Device MPS _)      = "mps"
