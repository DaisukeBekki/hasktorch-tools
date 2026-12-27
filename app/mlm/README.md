# mlm：小さな masked language model（AI code）

`Torch.Layer.ProtoType.Transformer` の encoder を使い、隠した単語を当てる学習をする。

```shell
curl -L -o TinyStories-valid.txt https://huggingface.co/datasets/roneneldan/TinyStories/resolve/main/TinyStories-valid.txt
OMP_NUM_THREADS=16 DEVICE=cpu stack run mlm -- TinyStories-valid.txt out steps=6000
```

- 設定は `名前=値` で変える。名前と既定値は `Main.hs` の `defaults`
- 出力：`out/loss.csv`（loss の記録）、`out/mlm.model`（パラメータ）、`out/vocab.txt`（語彙）
- 共用の計算機では、`OMP_NUM_THREADS` で使う CPU の数を必ず抑える
- TinyStories は GPT が書いた物語（CDLA-Sharing-1.0）。コーパスはリポジトリに入れない

## 結果（2026-12-27、gsv の CPU 16 スレッド）

4 層、4 head、dimModel 256、dimFF 1024、文の長さ 64、バッチ 64、約 836 万パラメータ、6000 回（約 19 分）。
検証データで隠した 10,854 語についての値。loss は自然対数の cross entropy。

| | 検証 loss | 正解率 |
|---|---|---|
| 一様に当てる | 9.21 | |
| 単語の頻度だけで当てる | 5.77 | |
| lr=1e-3 | 4.50 | 24.5% |
| lr=3e-4（既定） | 3.39 | 40.3% |

学習率は最後に 0 まで下げるので、終わりの方で loss が平らになるのは、収束したことの証拠にはならない。

## 結果（2026-12-27、gsv の GPU 1 枚、RTX PRO 6000 Blackwell）

上の既定の設定（lr=3e-4）で、回数だけを増やした。1 回 0.007〜0.016 秒（2 本を同時に走らせたときの値）。

| 回数 | 学習 loss | 検証 loss | 正解率 | 時間 |
|---|---|---|---|---|
| 30,000 | 1.94 | 2.10 | 57.5% | 7.7 分 |
| 100,000 | 1.35 | 1.59 | 65.7% | 15.7 分 |

検証 loss は最後まで下がり続け、上がる（過学習に転じる）ことはなかった。
回数を増やすとまだ良くなるので、完全に収束したとは言えない。100,000 回の最後の 10,000 回で下がったのは 0.02。
