# hasktorch-tools

Tools for deep learning in Haskell on top of [hasktorch](https://github.com/hasktorch/hasktorch):
layers (linear, MLP, RNN, LSTM, Transformer), training utilities, and small language models.

## Deep learning in Haskell

### Deep learning libraries

Implementing automatic differentiation by oneself is laborious, and so is optimizing it.
Fortunately, many deep learning libraries, such as TensorFlow, Theano, Torch and DyNet, have been developed,
and we can leave automatic differentiation and the optimization of matrix computation to them.

Most of these libraries provide interfaces for several programming languages, and the most popular one is the Python interface,
for example, PyTorch for Torch and Keras for TensorFlow.

Python has many advantages as a language for deep learning, with NumPy, a powerful library for matrix computation,
and many other libraries for machine learning.
On the other hand, there must be many occasions when one would like to use an advanced functional language,
rather than Python, in the development of deep learning techniques,
and especially to benefit from the static typing and the monads of Haskell.

### hasktorch

**hasktorch** is the Haskell interface to Torch, developed by volunteers
([GitHub](https://github.com/hasktorch/hasktorch)).
With hasktorch, one can write deep learning programs in Haskell alone.
As of December 2026, hasktorch is built on libtorch (the C++ library of PyTorch) 2.9.1,
and it is updated following the releases of PyTorch.

One of the advantages of Torch, the backend of hasktorch, is that it can use GPUs.
The combinations of versions below are known to work on both CPUs and GPUs.

## Tested environments

Common to all: hasktorch `85b64dce`, GHC 9.8.4 (Stackage lts-23.28), libtorch 2.9.1 (checked in December 2026).

| Environment | GPU | libtorch | Stack configuration |
|---|---|---|---|
| Ubuntu 24.04, GCC 13.3 | NVIDIA RTX PRO 6000 Blackwell | 2.9.1 cu128 | `stack.yaml` |
| ABCI 3.0 (RHEL 9.4), GCC 13.2 | NVIDIA H200 | 2.9.1 cu128 | `stack.yaml.abci` |
| macOS 15 (Apple Silicon), CI only | none (CPU) | 2.9.1 cpu | `stack-macos.yaml` |

Building libtorch from the source (CUDA 12.8.1, cuDNN 9.8.0.87) also works.
The installation procedures, the scripts, and the troubles we met are in [`setup/`](setup/README.md) (in Japanese).

## Build and test

After installing libtorch as in `setup/`:

```shell
stack build
stack test
stack run xor-mlp
```

The device is chosen at run time by the environment variable `DEVICE` (`Torch.Device.Env`):

```shell
DEVICE=cpu    stack run xor-mlp
DEVICE=cuda:0 stack run xor-mlp
```

Without `DEVICE`, the first GPU is used if there is one, and the CPU otherwise.
On a shared machine, choose a GPU by `CUDA_VISIBLE_DEVICES`; the chosen GPU is then `cuda:0`.

## Modules

| Module | Contents |
|---|---|
| `Torch.Layer.Linear`, `Torch.Layer.MLP`, `Torch.Layer.NonLinear` | linear layers, multi-layer perceptrons, activation functions |
| `Torch.Layer.RNN`, `Torch.Layer.LSTM`, `Torch.Layer.SimpleLSTM` | recurrent layers |
| `Torch.Layer.ProtoType.Transformer` | Transformer encoder (pre-LN, multi-head attention, attention masks, sinusoidal encoding or RoPE) |
| `Torch.Layer.ProtoType.RoPE` | rotary position embedding |
| `Torch.LangModel.MLM` | masked language model (BERT-style) |
| `Torch.LangModel.GPT`, `Torch.LangModel.GPTText` | GPT-like language model and text generation |
| `Torch.Train`, `Torch.Control` | one step of optimization (`update`), loops for training (`trainLoop`, `foldLoop`) |
| `Torch.Tensor.TensorFactories`, `Torch.Tensor.Initializers`, `Torch.Tensor.Util` | creating, initializing and splitting tensors |
| `Torch.Device.Env` | choosing the device by `DEVICE` |

## Sample programs

| Program | Contents |
|---|---|
| `xor-mlp` | a first example of training: an MLP learns XOR |
| `first-tensor` | first steps with tensors |
| `lstmSample`, `transformerSample` | shapes of the outputs of the LSTM and Transformer layers |
| [`mlm`](app/mlm/README.md) | a masked language model trained on TinyStories |
| [`gpt`](app/gpt/README.md) | a GPT-like model trained on TinyStories, with a comparison of the sinusoidal encoding and RoPE |

The READMEs of `mlm` and `gpt` include the results of training on a GPU.
The tests are `rnnTest`, `lstmTest`, `mlmTest`, `gptTest` and `ropeTest`.
The other directories in `app/` are older programs that are not built (commented out in `package.yaml`).

## Using with other projects

To use hasktorch-tools in another stack project, add hasktorch and hasktorch-tools to its `extra-deps`,
with the same resolver and the same `configure-options` as in this repository's `stack.yaml`:

```yaml
resolver: lts-23.28
flags:
  libtorch-ffi:
    cuda: true             # false for the CPU version of libtorch
extra-deps:
- git: https://github.com/hasktorch/hasktorch
  commit: 85b64dce80948b60e9b541a39b2065dc33a027be
  subdirs: [codegen, libtorch-ffi, libtorch-ffi-helper, hasktorch]
- git: https://github.com/DaisukeBekki/hasktorch-tools
  commit: <a commit of this repository>
allow-newer: true
configure-options:         # link dynamically, so that libtorch is found at run time
  $targets:
  - --enable-executable-dynamic
  - --enable-shared
```

A project that uses both [lightblue](https://github.com/DaisukeBekki/lightblue) and hasktorch-tools
takes both of them in this way; see
[lightblue#224](https://github.com/DaisukeBekki/lightblue/pull/224#issuecomment-8124596553) for a tested configuration.

## Human code and AI code

Modules and programs written by an AI (Claude) are marked `[AI code]` at the top of the file.
The other modules are written by hand.
