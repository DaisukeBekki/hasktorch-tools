-- | GPU の動作確認。行列積・逆伝播・畳み込み（cuDNN）を CPU の結果と比べる。
module Main where

import Control.Monad (forM_, unless)
import System.CPUTime (getCPUTime)
import System.Exit (exitFailure)
import Torch hiding (linear)

-- | 相対誤差：max|a-b| / max|a|。勾配のように値が小さいものでも意味を持つ
relDiff :: Tensor -> Tensor -> Float
relDiff a b = top (toCPU a - toCPU b) / top (toCPU a)
  where top = asValue . toDType Float . Torch.max . Torch.abs

main :: IO ()
main = do
  let cpu = Device CPU 0
      gpu = Device CUDA 0
      onGpu = _toDevice gpu
  a <- randnIO' [512, 512]
  b <- randnIO' [512, 512]
  let cMat = matmul a b
      gMat = matmul (onGpu a) (onGpu b)
  putStrLn $ "device of result: " ++ show (device gMat)

  let gradOn dev = do
        w <- makeIndependent (_toDevice dev a)
        let loss = mean (Torch.tanh (matmul (toDependent w) (_toDevice dev b)))
        return $ head (grad loss [w])
  gCpu <- gradOn cpu
  gGpu <- gradOn gpu

  img <- randnIO' [8, 3, 64, 64]
  ker <- randnIO' [16, 3, 3, 3]
  let bias = zeros' [16]
      conv f = conv2d' (f ker) (f bias) (1, 1) (1, 1) (f img)

  let results =
        [ ("matmul", relDiff cMat gMat, 1e-4)
        , ("backprop", relDiff gCpu gGpu, 1e-3)
        , ("conv2d (cuDNN)", relDiff (conv id) (conv onGpu), 1e-4)
        ]
  forM_ results $ \(n, d, tol) ->
    putStrLn $ n ++ ": relative error = " ++ show d ++ (if d < tol then "  OK" else "  NG")

  -- 大きめの行列積を繰り返し、GPU が実際に使われることを見る
  big <- _toDevice gpu <$> randnIO' [8192, 8192]
  t0 <- getCPUTime
  let step x = matmul x big / 100
      r = iterate step big !! 30
  putStrLn $ "8192x8192 matmul x30, finite: " ++ show (not (isNaN (asValue (mean r) :: Float)))
  t1 <- getCPUTime
  putStrLn $ "cpu time (s): " ++ show (fromIntegral (t1 - t0) / 1e12 :: Double)
  unless (Prelude.all (\(_, d, tol) -> d < tol) results) exitFailure
