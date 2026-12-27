# gpt：小さな GPT 型の言語モデル（AI code）

`Torch.Layer.ProtoType.Transformer` の encoder に「先の単語を隠す mask」を渡し、前の単語から次の単語を当てる学習をする。
学習したモデルで、文の続きを生成できる。部品は `Torch.LangModel.GPT`（モデル・生成）と `Torch.LangModel.GPTText`（[EOS] と系列）。

```shell
curl -L -o TinyStories-valid.txt https://huggingface.co/datasets/roneneldan/TinyStories/resolve/main/TinyStories-valid.txt
DEVICE=cuda:0 stack run gpt -- train TinyStories-valid.txt out steps=30000
DEVICE=cpu    stack run gpt -- generate out "Once upon a time" temperature=0.8
```

- 設定は `名前=値` で変える。名前と既定値は `Main.hs` の `trainDefaults`・`generateDefaults`
- `temperature=0` で、いちばん確率の高い単語を選び続ける。それ以外では、上位 `candidates` 語から確率に従って選ぶ
- 出力：`out/loss.csv`、`out/gpt.model`（CPU のテンソルとして保存）、`out/vocab.txt`、`out/options.txt`
- 単語は小文字にして分けるので、生成文もすべて小文字になる
- CPU で学習させるときは、共用の計算機では `OMP_NUM_THREADS` で使う CPU の数を必ず抑える

## 結果（2026-12-27、gsv の GPU 1 枚）

4 層、4 head、dimModel 256、dimFF 1024、文の長さ 128、バッチ 64、約 836 万パラメータ、学習率 3e-4、30,000 回（6.9 分）。
検証データの 118,271 語について、次の単語を当てた値。loss は自然対数の cross entropy。

| | 検証 loss | 正解率 |
|---|---|---|
| 一様に当てる | 9.21 | |
| 単語の頻度だけで当てる | 5.74 | |
| 直前の 1 語だけで当てる（bigram） | 4.01 | |
| このモデル | 2.45 | 46.4% |

bigram の混ぜ方の重みは検証データ自身で選んだ（比較の相手に有利な選び方）。それでもモデルが大きく下回るので、2 語以上前も使えている。
学習データの loss は 2.00 で、検証との差が開き始めている。検証 loss は最後まで下がり続けた。

`temperature=0` での生成例：

> the little bird was sad because he had lost his toy. he looked everywhere but couldn't find it. he looked everywhere but he couldn't find it. he was very sad and wished he had been more careful. he wished he had been more careful and never went back to the store again.

文法はほぼ正しく、話の終わりで自分から止まる。一方、同じ文の繰り返しや、登場人物の取り違え（tom の話に急に lily が出る）、筋の通らない文も多い。
MLM（`app/mlm`）とは当てる条件が違うので、loss どうしは比べられない。

## sinusoidal と RoPE の比較（2026-12-27、gsv の GPU 1 枚に 4 本を同時に）

上と同じ設定で、`rope=0`（sinusoidal）と `rope=1`（RoPE）を、乱数の種 1・2 で 30,000 回ずつ学習させた。
同じ種どうしは検証に使う文が同じなので、そのまま比べられる。

| 回数 | sinusoidal（種 1, 2） | RoPE（種 1, 2） |
|---|---|---|
| 1,000 | 3.71, 3.70 | 3.46, 3.46 |
| 5,000 | 2.80, 2.82 | 2.71, 2.74 |
| 30,000 | 2.416, 2.417 | **2.367, 2.391** |
| 正解率（30,000 回） | 46.9%, 47.0% | 47.6%, 47.4% |

RoPE のほうが、どの時点でも、どちらの種でも検証 loss が低い。差は序盤で大きく（1,000 回で 0.25）、最後は 0.03〜0.05。
学習 loss との差は RoPE がやや大きい（0.45〜0.47 と 0.42）。
