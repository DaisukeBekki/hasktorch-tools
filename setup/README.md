# hasktorch / hasktorch-tools の動く組み合わせ

2026-12-27 に確かめたもの。共通：hasktorch `85b64dce`、GHC 9.8.4（lts-23.28）、PyTorch（libtorch）2.9.1。

| | gsv バイナリ版 | gsv ソース版 | ABCI 3.0 バイナリ版 |
|---|---|---|---|
| OS / glibc | Ubuntu 24.04 / 2.39 | 同左 | RHEL 9.4 / 2.34 |
| GPU | RTX PRO 6000 Blackwell（sm_120） | 同左 | H200（sm_90） |
| ドライバ | 610.57.04 | 同左 | 610.57.04 |
| GCC | 13.3.0（既定） | 13.3.0（既定） | 13.2.0（`module load gcc/13.2.0`） |
| CUDA | 12.8（libtorch に同梱） | 12.8.1（`/opt/cuda/12.8.1`） | 12.8（libtorch に同梱） |
| cuDNN | 9（libtorch に同梱） | 9.8.0.87（ホームに展開） | 9（libtorch に同梱） |
| stack | 3.11.1 | 3.11.1 | 2.15.5 |
| 手順 | `gsv/build-binary.sh`、`gsv/build-tools.sh` | `gsv/build-source.sh`、`gsv/build-tools-source.sh` | `abci/build.sh`、`abci/check-gpu.sh` |

確かめたこと：`check-gpu.hs`（行列積・逆伝播・畳み込みが CPU と一致）、`run-checks.sh`（サンプル 3 つと `rnnTest`・`lstmTest`、CPU と GPU）。
`first-tensor` はサンプル自体の次元の誤りで止まるので、含めていない。

## MacBook（Apple Silicon、CPU 版）

GitHub Actions の macOS 15.8.3（arm64、Xcode 16.4）で、`stack-macos.yaml` によるビルド、`xor-mlp`、`rnnTest`・`lstmTest` が通った（2026-12-27、`.github/workflows/macos.yml`）。
実機の MacBook と MPS は未確認。Intel の Mac は libtorch 2.9.1 の配布が無い。

- `brew install haskell-stack libomp` が要る。libomp が無いと `hasktorch` のビルドが `dlopen` で止まる
- `LIBTORCH_CUDA_VERSION=cpu`、`STACK_YAML=stack-macos.yaml` にする
- `-ld_classic` は非推奨の警告が出る。将来の Xcode で使えなくなる可能性がある

## 版の選び方

1. GPU の世代で CUDA の下限が決まる。Blackwell（sm_120）は CUDA 12.8 以降でビルドした torch が要る
2. ドライバが対応する CUDA の上限（`nvidia-smi` の右上）を超えない版を選ぶ
3. hasktorch が既定にしている libtorch の版（今は 2.9.1）で、その CUDA 版が配布されているものを選ぶ（2.9.1 は cu128・cu130 があり、cu132 は無い）
4. cuDNN は、バイナリ版なら同梱。ソース版は公式のビルドと同じ版（2.9.1+cu128 は 9.8.0.87）にする

## つまずいた点

- `libc10.so: cannot open shared object file`：実行ファイルを動的リンクにする（`stack.yaml` の `configure-options`）。
  `LD_LIBRARY_PATH` は、ほかの torch（lightblue の環境など）と衝突しうるので使わない
- `LIBTORCH_*` の環境変数を変えても stack は気づかず、前に作った `libtorch-ffi` を使い回す。ソース版は `build-tools-source.sh` のように hasktorch をパスで指定する
- ABCI で `libtorch-ffi` のコンパイル中に `atomic_base.h: error:` と多数出るが、ビルドは成功する
