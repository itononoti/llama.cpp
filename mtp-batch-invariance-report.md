# Gemma-4-12B-it: MTP (Multi-Token Prediction) 有効/無効時のlogit差 調査レポート

## 0. エグゼクティブサマリー（全体を通した結論）

本調査は当初「MTP有効/無効でlogitがどれだけズレるか」を出力レベルで測ることから始まったが、最終的には **llama.cppのCUDAカーネルディスパッチが、検証バッチサイズBに応じてどこでどう非決定的になるか** を、ソースコードレベルで4層にわたって特定するところまで踏み込んだ。到達した結論は以下の通り。

1. **MTP自体（ドラフトモデルの良し悪し）の問題ではない。** テキスト生成の分岐（3〜6/17文）として観測されていた現象は、実際には「ターゲットモデルが検証時に複数トークンをバッチ処理する」こと自体がllama.cppのカーネル選択を変化させることに起因していた（ドラフトの質は無関係）。
2. **原因は4層に分解できた。** うち3層（FlashAttentionのncols1切替、MMVQ↔MMQファミリー切替、MMVQ内部のnwarps切替）は特定・固定に成功し、**B=1〜10という広い範囲で生logitが完全にbit-exactになることを実証した**。これは「量子化モデルはバッチを変えると数値が不可避にズレる」という当初の前提を覆す結果である。
3. **B≥11ではFlashAttentionのstream-k動的グリッドサイジング（GPU occupancy最適化のための整数除算ロジック）に起因する第4の誤差源が残った。** この層は「KV分割数の比率を揃える」だけでは解消せず、グリッド次元の絶対値まで揃える必要があることが分かったところで、本ラウンドの調査を一区切りとした。
   **【後日追記】この第4の誤差源はその後29章で完全に解決した。** `GGML_FA_FORCE_SPLIT_S=8`
   （このモデル/GPU構成の`ntiles_KV=8`という「B≤10で自然に成立していたKV分割数」に
   一致させる）ことで、B=1〜16の全域・17プロンプト全1283位置でbit-exactを達成した。
   詳細は29章参照。当初の「グリッド絶対値の統一が必要」という13.3の推測は誤りだった
   ことも判明した（29章）。
4. 副産物として、**GPUピン留めの設定ミス**（CUDA_VISIBLE_DEVICESの順序問題）、**MMVQの物理的なバッチサイズ上限が実は撤去可能**であること、**MMVQがB=4以降ではMMQよりむしろ遅い**ことなど、実用上のチューニングにも直結する複数の知見が得られた。

以下、Part Iで最初のend-to-endなMTP実験（サーバー経由）、Part IIでteacher-forcingベースの精密なカーネルレベル原因調査を記す。

---

# Part I: End-to-end MTP実験（llama-server経由）

## 1. 背景・目的

`unsloth/gemma-4-12b-it-GGUF` の MTP (Multi-Token Prediction) ヘッドは、投機的デコーディング (speculative decoding) のドラフトとして llama.cpp に実装されている。MTP は論理的にはターゲットモデルの出力を変えないはずだが、実装上は以下の理由で **bit-exact ではない** と予想された:

- MTP 無効時: ターゲットモデルは常にバッチサイズ1（トークン単体）で逐次デコードする。
- MTP 有効時: MTP ヘッドが提案した複数トークンをターゲットモデルが**まとめて1バッチで検証**する。バッチサイズが変わることで GEMM / attention カーネルの選択や浮動小数点の縮約順序が変わり、同じ入力・同じ重みでも logit が完全には一致しない可能性がある。

本調査では、temperature=0 (greedy) の条件下で、MTP 有効/無効・ドラフト先読み長 (`--spec-draft-n-max`) の違いによる raw logit の差を定量的に確認した。

## 2. 環境・手法

### 2.1 ビルド

- 既存のインストール済み `/usr/local/bin/llama-server`（`llama-swap` 経由でサービス化済み、ポート1234）とは**別に**、`build-mtp-test/` に新規ビルドディレクトリを作成。
- `cmake -B build-mtp-test -DGGML_CUDA=ON -DCMAKE_CUDA_ARCHITECTURES=86 -DCMAKE_BUILD_TYPE=Release`
- サーバ実行時は `CUDA_VISIBLE_DEVICES=0` を指定し、GPU1枚のみに固定して実行。
- 実験用サーバは既存サービスと別ポート（8090系）で起動し、既存の `llama-swap` / `ollama` とは無関係に動作。

> **注記（GPUピン留めについて）**: 当初 `CUDA_VISIBLE_DEVICES=0` は3枚中 RTX3060(index 0, PCIバスID順) を指しているつもりだったが、検証の結果、実際に使われていたのは **RTX3090** だったことが判明した。原因は CUDA ランタイムのデフォルトのデバイス順序が「性能順（FASTEST_FIRST）」であり、`nvidia-smi` の表示順（PCIバスID順）と食い違っていたため。`CUDA_DEVICE_ORDER=PCI_BUS_ID` を追加で指定すれば nvidia-smi のindex 0（RTX3060）に固定できることを確認済みだが、本調査では「同一GPUに一貫して固定されていること」が目的であったため、**全実験を通じて一貫してRTX3090（compute capability 8.6）に固定された状態**で計測している。以降のVRAM・tok/secの数値もRTX3090のものである。

### 2.2 モデル

- ターゲット: `gemma-4-12b-it-Q4_K_M.gguf` (約6.7GB)
- MTPヘッド: `mtp-gemma-4-12b-it-Q8_0.gguf` (約444MB)
- いずれも `/media/keiji/data/models/` に配置（`unsloth/gemma-4-12b-it-GGUF` から取得）。

### 2.3 logit計測のための実装

llama.cpp の `common/sampling.cpp` の `common_sampler_sample()` は、通常デコード・MTP検証デコードの**両方が通る唯一の共通箇所**であることを確認。ここに、環境変数 `LLAMA_DUMP_TOPLOGITS` で指定したファイルへ、raw logit（softmax前の値）の **top-10** を1呼び出しごとにJSONL形式で追記する処理を追加した。

```cpp
// common/sampling.cpp: gsmpl->set_logits(ctx, idx); の直後に追加
common_dump_top_logits(ctx, idx, cur_p);
```

`llama_get_ctx_other(ctx)` というAPI（MTP用に元々存在する内部API。ドラフト側 context には検証対象のターゲット context へのポインタが設定されている）を使い、ログ行を `"role":"TGT"`（ターゲットモデルの検証/通常デコード）と `"role":"DFT"`（MTPヘッド自身のドラフト提案）に自動判別してタグ付けした。これにより:

- baseline（MTP無効）実行では TGT のみが記録される。
- MTP有効実行では TGT（採用された実際の出力トークンのlogit）と DFT（MTPヘッドの提案）が両方記録され、`role` で分離できる。

### 2.4 実験ハーネス

- 日英混在・短文/中文/長文を織り交ぜた**17プロンプト**を用意（`prompts.json`）。
- 各設定ごとに `llama-server` を起動し、`/v1/chat/completions` に `temperature=0, top_k=1, cache_prompt=false, chat_template_kwargs.enable_thinking=false` で送信。
- 各プロンプトを**2回ずつ**実行し、同一設定内での再現性も同時に確認。
- 生成トークン数は基本 `max_tokens=48`（短い自然停止の文はそれより短い）。

## 3. 結果

### 3.1 再現性（同一設定内）

baseline（MTP無効）・MTP有効（デフォルト先読み長、および n=1,2,4,6,8 全て）のいずれの設定でも、**17プロンプト全てで2回の実行が完全一致**（トークン列・top-10 logit値とも発散なし）。同一設定内では bit-exact に再現することを確認した。

### 3.2 MTP 有効 vs 無効（baseline）のlogit差

デフォルト設定（`--spec-draft-n-max` 未指定）で比較：

- **17文全てで、生成2トークン目（idx=1）には既に有意なlogit差が発生**（top1トークンのraw logit差: 最小0.004〜最大0.82、平均約0.14）。
- トークン列自体が最後まで一致した文でも、裏側のraw logit値は常にズレていた。
- **17文中3文（約18%）で実際に生成トークンが変化**（argmaxが反転）し、後続の文章が完全に分岐する事例も観測：

| id | 内容 | 発散位置 | baseline出力 | MTP出力 |
|---|---|---|---|---|
| 10 | ヘッドホンレビュー(英) | 4トークン目 | "impressive... rich and balanced" | "incredible... crisp with deep bass" |
| 12 | 気候変動(英) | 40トークン目(後半) | "...degrade local ecosystems..." | "...destroy local ecosystems..." |
| 14 | 小説冒頭(英) | 10トークン目 | "a constant, low-frequency thrum..." | "a constant, mechanical heartbeat..." |

### 3.3 `--spec-draft-n-max` (ドラフト先読み長) を 1,2,4,6,8 で変化させた場合

baseline との比較：

| n(先読み数) | トークン発散数/17文 | 発散前のmax\|Δlogit\| | 平均\|Δlogit\| |
|---|---|---|---|
| 1 | 2 | 0.875 | 0.083 |
| 2 | 3 | 0.817 | 0.140 |
| 4 | 3 | 1.242 | 0.136 |
| 6 | 3 | 1.242 | 0.135 |
| 8 | 6 | 1.969 | 0.230 |

- 先読み数を増やすほど logit 差・発散頻度が拡大する傾向。n=8では発散文が6/17（35%）まで急増。
- n=1でも既にbaselineとの差・発散が発生しており、**最小構成（先読み1・検証バッチサイズ2）でもbit-exactにならない**ことを確認。
- n=4とn=6はほぼ同一の結果（後述3.5でこの理由を検証）。
- いずれの n でも同一設定内の再現性は100%維持（決定性は崩れない）。

### 3.4 draft-window の大きさ自体がlogitに影響するか（n同士の直接比較）

「MTP有無」ではなく「MTPの先読み長の違い」だけでlogitが変わるかを、既存ダンプの直接比較で検証：

| 比較 | トークン発散数/17 | 一致区間でのmean\|Δlogit\| |
|---|---|---|
| n=1 vs n=2 | 4 | 0.136 |
| n=2 vs n=4 | 1 | 0.149 |
| **n=4 vs n=6** | **0** | **0.001**（ほぼ完全一致） |
| n=6 vs n=8 | 7 | 0.247 |
| n=2 vs n=8 | 7 | 0.251 |

**結論**: n=2 と n=8 を直接比較すると、まだトークン列が一致しているはずの区間でも top1 logit に平均0.25、最大約1.5の差があり、7/17文で実際にトークンが変化した。**「どこまで先を予測するか」ではなく「検証時のバッチサイズが変わること自体」がlogitのズレの直接原因である**ことを、この比較で確認した。

### 3.5 acceptance rate（採用率）の分析

n=1,2,4,6,8 全ての値で、short/medium/long 別に集計。

**accepted/draft_n（ドラフト提案の的中率）**

| n | short | medium | long |
|---|---|---|---|
| 1 | 0.802 | 0.675 | 0.641 |
| 2 | 0.760 | 0.552 | 0.607 |
| 4 | 0.588 | 0.378 | 0.435 |
| 6 | 0.469 | 0.307 | 0.328 |
| 8 | 0.431 | 0.270 | 0.247 |

**accepted/predicted_n（出力トークンに占める採用比率＝実利）**

| n | short | medium | long |
|---|---|---|---|
| 1 | 0.421 | 0.388 | 0.375 |
| 2 | 0.587 | 0.500 | 0.525 |
| 4 | 0.695 | 0.571 | 0.596 |
| 6 | 0.756 | 0.604 | 0.617 |
| 8 | 0.767 | 0.629 | 0.608 |

**平均採用トークン数（絶対数、1リクエストあたり）**

| n | short | medium | long |
|---|---|---|---|
| 1 | 9.1 | 18.6 | 18.0 |
| 2 | 12.3 | 24.0 | 25.2 |
| 4 | 14.9 | 27.4 | 28.6 |
| 6 | 16.0 | 29.0 | 29.6 |
| 8 | 16.4 | 30.2 | 29.2（long微減） |

- 提案的中率（accepted/draft_n）は長文ほど・nが大きいほど低下（想定通り：先まで提案するほど当たらなくなる）。
- 一方、最終出力に占める「実際にMTPで当たった」トークンの割合（accepted/predicted_n）や採用トークンの絶対数はnを上げるほど上昇するが、**その伸び幅（限界効用）はn=4付近で大きく鈍化する**：
  - n=1→2: 実利 +0.11〜0.17（急増）
  - n=2→4: 実利 +0.07〜0.11（まだ増加）
  - n=4→6: 実利 +0.02〜0.03（急に鈍化）
  - n=6→8: 実利 +0.01〜0.02（ほぼ横ばい）。long区分は採用トークン絶対数がむしろ29.6→29.2とわずかに減少。
- 「先読みを増やす投資対効果」はn=4付近で大きく減衰し、n=6・n=8はほぼ純粋なオーバーヘッド（的中率だけ下がって実利はほぼ増えない）になっている。これは3.3〜3.4で確認した「n=4とn=6でlogit・出力がほぼ変わらない」結果とも整合的であり、**このモデル・このテストセットでは `--spec-draft-n-max=4` 前後が実用上の落とし所**と考えられる。

### 3.6 n=4とn=6は本当に同じ計算経路か（ラウンド構造の直接検証）

ダンプ済みJSONLの `idx`（検証バッチ内での位置）から、実際に発生した検証ラウンドのバッチサイズ系列を再構築し、n=4とn=6で直接比較。

- **17文中14文でラウンド構造（実際のバッチサイズの並び）自体が異なっていた**（同一だったのは3文のみ）。
  - 例（id=2）: n=4は `[1, 5, 5]`、n=6は `[1, 7, 3]`（バッチサイズ7のラウンドが発生）→ それでもlogit差は0.000000。
  - id=12でもn=6側でサイズ7のラウンドが発生するが、logit差は0.000000。
- 一方、実際にlogit差が出たid=15, 16では、n=6側でサイズ6・7のラウンドが発生している箇所と、差が生じた位置がおおむね一致。
- **結論**: 「n=4とn=6が同じ計算経路を通っているためlogitが一致する」という仮説は**否定された**（ラウンド構造は多くの場合で明確に異なる）。にもかかわらず大半のケースでlogitが一致したという事実は、「バッチサイズが変われば必ずlogitが変わる」わけではなく、GEMM/attentionカーネルの選択に何らかの閾値がある可能性を示唆するが、id=12とid=15/16の結果が整合しないため、単純なサイズ閾値では説明しきれず、**明確な境界は未特定**。

### 3.7 VRAM使用量・生成速度（tok/sec）

各設定でサーバ起動直後（モデルロード完了・アイドル時）と17プロンプト実行中ピークのVRAM使用量、および生成速度（`predicted_per_second`、greedy・温度0）を計測。GPUはRTX3090（2.1節の注記参照）。

| 設定 | VRAM(ロード直後) | VRAM(ピーク) | tok/sec: short | tok/sec: medium | tok/sec: long | tok/sec: 全体平均 |
|---|---|---|---|---|---|---|
| baseline（MTP無効） | 8,778 MiB | 8,790 MiB | 84.8 | 86.3 | 86.1 | 85.6 |
| n=1 | 9,290 MiB | 9,302 MiB | 118.4 | 114.6 | 111.1 | 115.2 |
| n=2 | 9,290 MiB | 9,302 MiB | 123.8 | 108.8 | 115.8 | 117.1 |
| n=4 | 9,290 MiB | 9,302 MiB | 109.7 | 92.5 | 99.6 | 101.7 |
| n=6 | 9,290 MiB | 9,302 MiB | 93.0 | 79.4 | 82.1 | 85.8 |
| n=8 | 9,290 MiB | 9,306 MiB | 133.6 | 104.6 | 100.1 | 115.2 |

- **VRAM**: MTPヘッド（Q8_0、約444MB）を読み込む分、baseline比で常に約+512MB（8,778→9,290 MiB）増加。`--spec-draft-n-max` の値による差はほぼ無し（先読み長はKVキャッシュ/計算バッファサイズに大きな影響を与えていない）。
- **tok/sec**: MTP有効化で全体的にbaselineより高速（n=1で+34%、n=2で+37%）だが、**nを上げても単調には伸びず、n=6でbaseline並みまで落ち込み、n=8で再び上昇する非単調な挙動**が見られた。単発計測のためばらつきの可能性はあるが、3.5節で見た「n=4以降は実利の伸びが鈍化する」傾向とも符合し、**速度面でも`--spec-draft-n-max`を無闇に大きくする恩恵は乏しい**ことがわかる。特にn=6は「的中率も実利も速度もすべて中途半端」というこの実験内では最も割に合わない設定だった。

## 4. 総括

1. **MTPは論理的な精度劣化はなくとも、実装上raw logitはbit-exactではない**ことを定量的に確認した。多くの場合は僅かな差（0.1〜0.2程度）でargmaxは変わらないが、無視できない頻度（今回の17文中3〜6文、条件により18〜35%）で実際に生成トークンが変化し、後続の文章が分岐する。
2. logitのズレは「MTPが先を読んでいるかどうか」ではなく、**検証時にターゲットモデルへ渡すバッチサイズが変わること自体**に起因する（n=2 vs n=8の直接比較で確認）。
3. ドラフト先読み長（`--spec-draft-n-max`）を大きくするほど、①採用トークンの絶対量は増える一方で提案的中率は下がる、②logitのズレ・発散頻度も増加する、というトレードオフがある。
4. acceptanceの実利（accepted/predicted_n、採用トークン絶対数）はn=1→2→4で大きく伸びるが、**n=4以降は限界効用が急激に鈍化**し、n=6・n=8はほぼ純粋なオーバーヘッドになる（long区分では採用トークン絶対数がn=6→8でわずかに減少する場面すらあった）。3.3〜3.4のlogit比較（n=4とn=6でほぼ一致）と合わせると、**このモデル・このテストセットでは`--spec-draft-n-max=4`前後が実用上の落とし所**と言える。
5. 「n=4とn=6の結果がほぼ一致する」現象は、実際の検証バッチサイズ系列が同一だからではなく（実際には多くの場合で異なる）、より複雑な・未特定の要因による。カーネル選択の閾値を疑うなら `GGML_CUDA_FORCE_MMQ` / `GGML_CUDA_FORCE_CUBLAS` 等でカーネル選択を固定した追加実験が次の一手となる。
6. VRAM使用量はMTPヘッド分（約+512MB）が先読み長によらず一定なのに対し、生成速度（tok/sec）は先読み長に対して**非単調**（n=1,2で加速、n=6で失速、n=8で再加速）だった。4.と合わせて見ると、速度・的中率・logit安定性のいずれの観点からも`--spec-draft-n-max`を大きくし続ける明確なメリットは無く、**n=4前後が総合的な落とし所**という結論を補強している。
7. 本調査を通じ、`CUDA_VISIBLE_DEVICES=0` がCUDAランタイムの「性能順」デバイス順序とnvidia-smiの「PCIバスID順」の食い違いにより、意図と異なるGPU（RTX3090。当初の想定はRTX3060）を指していたことが判明した（2.1節の注記）。ユーザー確認の上、「同一GPUへの一貫した固定」が目的だったため測定はそのまま継続したが、複数GPU環境では `CUDA_DEVICE_ORDER=PCI_BUS_ID` を明示しない限り `CUDA_VISIBLE_DEVICES` の番号がnvidia-smiの表示番号と一致しない場合がある点は、一般的な注意点として記録しておく。

## 5. 使用したコード変更・成果物

- `common/sampling.cpp`: raw logit dump 用のデバッグフック（`LLAMA_DUMP_TOPLOGITS` 環境変数でON、`llama_get_ctx_other()` でTGT/DFT判別）。
- `build-mtp-test/`: CUDA (compute 8.6) 向けの実験専用ビルド（既存インストール済みバイナリとは独立）。
- 実験用スクリプト一式（`/tmp/.../scratchpad/mtp_experiment/`）:
  - `prompts.json` — テスト用17プロンプト
  - `run_experiment.py` — baseline / MTP各設定でのサーバ起動・リクエスト送信・logitダンプ回収
  - `analyze.py` — 設定間のlogit比較・発散検出
  - `get_acceptance.py` — acceptance rate計測
  - `round_shapes.py` — 検証バッチサイズ系列の再構築・比較
  - `measure_perf.py` — VRAM使用量・tok/sec計測（プロセスIDベースでGPUを特定、2.1節の注記参照）
  - `results.json` / `acceptance.json` / `perf.json` — 集計結果

---

# Part II: Teacher-Forcing によるカーネルレベル原因調査

## 6. 方法論の転換

Part Iの「MTP有効/無効での文章分岐」という観測は、**(a) MTP検証によるターゲットモデルの数値誤差** と **(b) ドラフト（MTPヘッド）の予測精度** という2つの要因が混ざっている。後者を排除し前者だけを測るため、以下の設計に切り替えた。

> **baselineが生成したtoken列 `y_1..y_T` を保存し、その同じtoken列を「ドラフトモデルなしで」異なる検証バッチサイズBで強制的にteacher forcingする。** Speculative decodingは本来ターゲットの出力分布を変えないことが要件なので、baseline（B=1、逐次デコード）を参照値とするのは自然。これにより `f_{B=1}(x)` vs `f_{B=n+1}(x)` を純粋に比較できる。

### 6.1 実装（`tools/perplexity/perplexity.cpp` の改造）

`llama-perplexity` はteacher-forcing評価に最適なツールだが、標準では以下の制約があり、そのままでは使えない：

- `first = n_ctx/2`（後半のみ評価。前半はスコアしない）
- `tokens.size() >= 2*n_ctx` という長文専用の必須要件

いずれも `LLAMA_DUMP_PPL_TOPLOGITS` 環境変数が設定されている時だけ緩和するようにパッチした（全トークンを評価対象にし、短い teacher-forced シーケンスでも動くように）。

追加した主なデバッグフック（すべて環境変数でON/OFFする、本番ビルドには影響しない）：

| 環境変数 | 場所 | 機能 |
|---|---|---|
| `LLAMA_DUMP_PPL_TOPLOGITS=<path>` | `tools/perplexity/perplexity.cpp` | 各token位置のtop-20 raw logit + 厳密なfull-vocab log-sum-exp(`log_z`)をJSONLで保存 |
| `LLAMA_DUMP_PPL_TIMING=<path>` | 同上 | `llama_decode()`呼び出し単位のwall-clock latency |
| `LLAMA_PPL_REAL_BATCH` / `LLAMA_PPL_PAD_TO` | 同上 | 実トークン数と物理実行バッチサイズを分離（dummy tokenでpadding、別seq_idでKVを汚染しないよう分離） |
| `LLAMA_DUMP_TENSORS=<path>` + `LLAMA_DUMP_TENSORS_NAMES` | 同上（`cb_eval`経由） | 指定した名前のテンソル（例: `attn_norm-0`, `Qcur-0`, `kqv_out-5`）の生データを全行dump |
| `GGML_LOG_MATMUL_DISPATCH` | `ggml/src/ggml-cuda/ggml-cuda.cu` | `ggml_cuda_mul_mat`がmmvf/mmvq/mmq/cublasのどれを選んだかログ |
| `GGML_FORCE_SKIP_MMVQ` | 同上 | MMVQ判定を無条件でスキップしMMQへ強制 |
| `GGML_MMVQ_MAX_BATCH=<N>` | 同上 | `MMVQ_MAX_BATCH_SIZE`(既定8)をランタイムで上書き |
| `GGML_FORCE_FA_NCOLS1=<N>` | `ggml/src/ggml-cuda/fattn.cu` | FlashAttentionのncols1テンプレート選択を固定 |
| `LLAMA_LOG_FA_DISPATCH` | 同上 | 実際に選ばれた(DKQ,DV,ncols1,ncols2,q_ne1)をログ |
| `GGML_MMVQ_FORCE_NWARPS4` | `ggml/src/ggml-cuda/mmvq.cu` | 4列以下のchunkに分割して呼び出し、nwarps=4に固定 |
| `LLAMA_DUMP_MMVQ_STAGES` / `LLAMA_DUMP_MMVQ_TENSOR` | 同上 | 指定した重みテンソルについて、FP activation・q8_1量子化後バッファ・MMVQ出力の3段階をdump |
| `LLAMA_LOG_FA_GRID` | `ggml/src/ggml-cuda/fattn-common.cuh` | stream-kのグリッドサイジング決定（ntiles_dst, blocks_num.x等）をログ |
| `GGML_FA_FORCE_SPLIT_S=<s>` | 同上 | KV分割数の比率 `s=blocks_num.x/ntiles_dst` を固定値に強制 |
| mmvq.cu: switch文をcase 9〜16まで拡張 | 同上 | MMVQの物理的な `ncols_dst<=8` 制限を撤去（後述） |

いずれも環境変数が未設定なら分岐は素通りし、通常ビルドと完全に同じ挙動になる。

### 6.2 実験プロンプトとteacher-forcedテキストの再構成

- `prompts.json`の17プロンプトそれぞれについて、`/apply-template`エンドポイントでテンプレート適用後の正確なプロンプト文字列を取得し、baseline（B=1）が実際に生成した続き（`baseline/pXX_run1.txt`）と連結。
- `llama-perplexity`自身のトークナイザで再トークン化し、実トークン数を確定（サーバの`/tokenize`とはBPE境界の扱いで若干異なることを確認済み、常にperplexity側の値を正とした）。
- 各プロンプトの「プロンプト部分のトークン数」も別途確定し、以降の集計では**completion（実際に生成された）部分のみ**を評価対象にした（プロンプト部分は生成の正誤に関係しないノイズになるため）。

## 7. 初回の4指標測定（n=1,2,4,6,8相当）

teacher-forcing方式に切り替えた初回測定。B=2,3,5,7,9（それぞれ`--spec-draft-n-max`=1,2,4,6,8に相当する検証バッチサイズ）でB=1を参照値として測定。

| B(検証バッチ) | 対応n | N | Argmax flip rate | mean\|Δm\|/m(margin正規化誤差) | mean KL | mean JS |
|---:|---|---:|---:|---:|---:|---:|
| 2 | n=1 | 607 | 1.153% | 0.195 | 0.00196 | 0.00043 |
| 3 | n=2 | 607 | 2.306% | 0.251 | 0.00209 | 0.00046 |
| 5 | n=4 | 607 | 2.142% | 0.223 | 0.00275 | 0.00064 |
| 7 | n=6 | 607 | 2.142% | 0.222 | 0.00273 | 0.00063 |
| 9 | n=8 | 607 | 3.130% | 0.522 | 0.00935 | 0.00221 |

指標の定義：
- **Argmax flip rate**: `P(argmax z^{B=1} ≠ argmax z^{B})` — greedy decodingの実際の精度劣化。
- **margin正規化誤差**: baselineのtop1-top2差(`m`)に対し、batch側でtop1トークンのlogitがどれだけ動いたか(`|Δm|/m`)。0に近いほど安全、1に近いほどtop1反転寸前。
- **KL/JS**: top-20の合併集合＋厳密な`log_z`から求めた"OTHER"バケツ込みの近似分布間ダイバージェンス。

Survival curve（k token以内に一度もbaselineから外れない確率）もn=8で15トークン以内に半数のプロンプトが既に発散するなど、明確な悪化傾向を確認した（詳細は初期ログ参照）。

## 8. Dense sweep（B=1〜16）とverification latency

B=1〜16全域で同様の4指標＋`llama_decode()`単位のlatencyを測定。

### 8.1 数値指標

| B | flip率 | mean\|Δm\|/m |
|---:|---:|---:|
| 5〜8 | 2.14〜2.22%（プラトー） | 0.22前後 |
| **8→9** | **2.22%→3.13%（+41%）** | **0.22→0.52（+135%）** |
| 9〜16 | 2.8〜3.1%（プラトー） | 0.50〜0.52 |

### 8.2 Verification latency（1コールあたり、warmup除く）

| B | mean latency | ms/token |
|---:|---:|---:|
| 1 | 11.24ms | 11.24 |
| 8 | 31.00ms | 3.87 |
| **9** | **20.86ms**（絶対値が下がる） | **2.32** |
| 16 | 24.03ms | 1.50 |

数値指標・latencyの両方が**全く同じB=8→9で不連続**（latencyは処理量が増えたのに絶対値が下がるという、単純な線形コスト増では説明できない挙動）。これが「実装上のカーネル切替の証拠」だと判断し、原因調査に着手した。

## 9. 誤差源①: MMVQ↔MMQ ファミリー切替（B=8/9境界）

### 9.1 ソースコード上の閾値

`ggml/src/ggml-cuda/mmvq.cuh`:
```cpp
#define MMVQ_MAX_BATCH_SIZE 8 // Max. batch size for which to use MMVQ kernels.
```
`ggml_cuda_mul_mat()`（`ggml-cuda.cu`）のディスパッチ順序：
```
if (should_use_mmvf(...))  { mmvf;  return; }
if (should_use_mmf(...))   { mmf;   return; }
if (should_use_mmvq(...))  { mmvq;  return; }  // ne11 <= 8 ならここで確定
if (should_use_mmq(...))   { mmq;   return; }
cublas;
```
NVIDIA(非CDNA)では `should_use_mmvq` は `ne11 <= MMVQ_MAX_BATCH_SIZE` を返すのみ。B≤8はMMVQ（ベクトル型カーネル）、B≥9はMMQ（タイル型GEMM）に必ず切り替わる。

### 9.2 決定実験（forced MMQ vs normal）

`GGML_FORCE_SKIP_MMVQ=1`でB=5〜8を強制的にMMQ実行し、通常(MMVQ)実行と比較：

| B | normal(MMVQ)flip | forced MMQ flip | normal margin | MMQ margin | MMVQ↔MMQ直接比較flip |
|---:|---:|---:|---:|---:|---:|
| 5〜8 | 2.142%（一定） | **2.801%（一定）** | 0.222 | **0.512** | 2.636%（Bによらず一定） |

forced MMQのflip率・marginは、genuine B=9〜16の実測値とほぼ完全一致。**B=8/9境界の正体はMMVQ↔MMQのカーネルファミリー切替そのもの**であることを確定した。副産物として、forced MMQはnormal(MMVQ)よりB=5〜8全域で明確に高速（21.6〜31.1ms→17.9〜18.8ms）であることも判明した。

## 10. 誤差源②: FlashAttention の ncols1 specialization

### 10.1 B=1 vs B=2 の二分探索

B=1とB=2は共にMMVQを使うにも関わらず、最終logitで既に差が生じる（flip 1.153%）。名前付きテンソル（`cb(tensor, "name", il)` → `"name-{il}"`形式）を`LLAMA_DUMP_TENSORS`でdumpし、layer 0から二分探索：

| チェック点 | 結果 |
|---|---|
| `attn_norm-0` 〜 `l_out-4`（層0〜4の全出力） | **bit-exact** |
| `l_out-5` | position 10で最初の差異 |
| `attn_norm-5`, `Qcur-5`, `Kcur-5`, `Vcur-5`（MMVQ入出力） | **bit-exact**（MMVQは無罪） |
| `kqv_out-5`（softmax(QK^T)V の出力、o_proj**前**、既存の`cb()`名を利用） | **position 2で既に差異**（1.9e-6、極小） |

gemma4の`layer_types`でlayer 5は`full_attention`（DKQ=512）。sliding_attention層（DKQ=256、layer 0〜4）は無事だったが、full_attention層で最初にFlashAttentionの生の出力が非exactになることが判明。

### 10.2 fattn.cu のディスパッチ機構

`ggml_cuda_flash_attn_ext_mma_f16_switch_ncols1<DKQ,DV,ncols2>`（`fattn.cu`）が、クエリ本数 `Q->ne[1]` に応じて `ncols1 ∈ {8/ncols2, 16/ncols2, 32/ncols2, 64/ncols2}` のいずれかを選び、**別々にコンパイルされたCUDAカーネルテンプレート**を呼び分けている（ビルド時に大量の`fattn-mma-f16-instance-ncols1_*-ncols2_*.cu`が生成されていたのはこのため）。

実測ログ（`LLAMA_LOG_FA_DISPATCH`）：

| DKQ/DV | ncols2 | B=1 (q_ne1=1) | B=2 (q_ne1=2) |
|---|---|---|---|
| 256（sliding_attention） | 2 | ncols1=4 | ncols1=4（**一致**） |
| **512**（full_attention） | 8 | ncols1=**1** | ncols1=**2**（**不一致**） |

layer 0〜4がbit-exactだったのは単にsliding_attention層でncols1が偶然一致していたため。

### 10.3 決定実験

`GGML_FORCE_FA_NCOLS1=1`でB=1・B=2双方のncols1を1に強制統一 → `kqv_out-5`が **101/101、max_diff=0.000e+00 で完全bit-exact** に。

> B依存の数値差は、FlashAttentionのncols1 specialization切替によるもの、と確定。

## 11. 両fix適用（FA固定 + MMVQ/MMQ crossover最適化）でのB=1〜16再測定

Fix A（`GGML_FORCE_FA_NCOLS1=1`）と、Fix B（B=1〜4のMMVQ/MMQ latency crossoverを実測し、B<=3→MMVQ／B>=4→MMQに固定する`GGML_MMVQ_MAX_BATCH=3`）を両方適用し、B=1を基準にB=1〜16を再teacher-forcing。

| B | flip(before) | flip(after) | 備考 |
|---:|---:|---:|---|
| 1 | 0.000% | 0.000% | |
| **2** | 1.153% | **0.000%** | |
| **3** | 2.306% | **0.000%** | |
| 4 | 2.306% | 2.965% | Fix Bの閾値でMMQに切替わる境目 |
| 5〜16 | 段階的に2.14〜3.13%まで増加 | **2.8〜3.8%でほぼ横ばい** | |

B=1〜3は完全bit-exact化に成功。B≥4の残差は「未知の第三要因」ではなく、**既に特定済みのMMVQ↔MMQの恒常的な差そのもの**（段階的増加が「一定値」に均された）と解釈できることを確認した。速度面でもB=4以降は全域で高速化（最大-40%）。

## 12. 誤差源③: MMVQ内部の nwarps 切替

### 12.1 MMVQのハードリミット撤去

`GGML_MMVQ_MAX_BATCH`をB=16まで強制しようとしたところ、`GGML_ASSERT(ncols_dst <= MMVQ_MAX_BATCH_SIZE)`（`mmvq.cu`）でクラッシュ。調査の結果、`mul_mat_vec_q_switch_ncols_dst`のswitch文が **case 1〜8までしか書かれておらず**、`calc_nwarps`/`calc_rows_per_block`など内部のルックアップテーブルは既に`ncols_dst>8`用の`default`ケースを持つ、**汎用的に書かれたテンプレートを単に呼び出していなかっただけ**と判明。case 9〜16を追加しassertを16まで緩和したところ、クラッシュせず正常なPPL値で動作した（＝ハードリミットではなく、単なる未実装だった）。

### 12.2 all-MMQ / all-MMVQ（拡張版）実験

B=1を基準に、全B(1〜16)を「常にMMQ」「常にMMVQ（拡張版）」で強制した場合：

| | B=1 | B=2〜4 | B=5以降 |
|---|---|---|---|
| all-MMQ | exact | **~3.13%（既にジャンプ）** | 横ばい |
| all-MMVQ（拡張） | exact | **exact** | **~1.3〜1.8%（ジャンプ）** |

同一ファミリーに統一してもB=1直後で非exactになった。原因は`calc_nwarps`テーブル（ncols_dst 1〜4→nwarps=4、5〜8→nwarps=2、9以上→nwarps=1）——**MMVQ自身の内部で、warp数構成がncols_dstに応じて切り替わっている**ことだった。

### 12.3 決定実験：4列以下へのchunk化

`ggml_cuda_mul_mat_vec_q`内で、`GGML_MMVQ_FORCE_NWARPS4`環境変数が設定されている場合、列（token）を4個以下のグループに分割し、既存のcase 1〜4（すべてnwarps=4）だけを繰り返し呼ぶよう改造（activationのq8_1量子化バッファ・出力バッファへのポインタオフセットで実装）。

結果（B=1基準）：

| B | flip率 | n_exact/N |
|---:|---:|---:|
| **1〜10** | **0.000%** | **607/607(全て)** |
| 11〜16 | 0.5〜1.8%（不規則） | — |

**B=1〜10という広い範囲で生logitが完全にbit-exactになった。** 「量子化モデルはバッチサイズを変えると数値が不可避にズレる」という前提を覆す、最も強い実証結果。

## 13. 誤差源④: FlashAttention の stream-k グリッドサイジング（B≥11の残差）

**【後日追記】本章末尾（13.3）の結論は誤りで、29章で訂正・解決している。**
ただし正確には「仮説が外れた」のではなく、**測定側のjoinバグ（13.3.1節）
によって誤った否定的結果が観測されていた**ことが後日判明した。最終的な
理解は、以下の3段階に整理すると綺麗に説明できる：

1. **一般論**: `blocks_num.x = s * ntiles_dst` で固定整数sを使えば、
   タイル内の相対的なKV境界 `floor(i · ntiles_KV / s)` はBに依存しない
   （29.1・29.5節で数式証明）。
2. **実験確認**: s=6でもB=10/11/13は827,392要素すべてexact
   （13.3.1節。当初「非exact」としていたのは、B間でchunk境界の刻み幅が
   異なることを考慮せずcall順で突き合わせた測定バグだった）。
3. **baseline保存の特殊解**: `s=ntiles_KV=8`にすると、B≤10でstockが
   自然に使っていたpartitionそのものになるため、B=1 baselineまで含めて
   exactになる（29.2・29.3節）。

13.3節は、この訂正に至る過程（誤った解釈→再検証→測定バグの発見）を
そのまま記録として残す。29章を先に読むと結論を先取りできる。

### 13.1 犯人の再特定

B=10とB=11/13で`blk.0.ffn_gate.weight`・`blk.5.attn_q.weight`のFP activation・q8_1量子化バッファ・MMVQ出力を3段階で比較 → **全て完全一致**。MMVQ/量子化は無罪。一方`kqv_out-5`（FlashAttention出力）を直接比較すると、`GGML_FORCE_FA_NCOLS1=1`で全B同一のncols1(=1)テンプレートを使っているにも関わらず **非exact**（B10 vs B11: max_diff=32.3、B10 vs B13: max_diff=28.7）。同一カーネルテンプレートの中に、まだBに依存する何かがある。

### 13.2 原因の特定：stream-k動的グリッドサイジング

`ggml/src/ggml-cuda/fattn-common.cuh`の`launch_fattn`（`stream_k=true`固定で呼ばれる）に、GPU occupancy最適化のための動的分割ロジックが存在：

```cpp
const int max_blocks = max_blocks_per_sm * nsm;              // RTX3090: 2*82=164
const int tiles_nwaves = (ntiles_dst + max_blocks - 1) / max_blocks;
const int tiles_efficiency_percent = 100 * ntiles_dst / (max_blocks*tiles_nwaves);
const bool use_stream_k = cc >= ADA_LOVELACE || amd_wmma_available(cc) || tiles_efficiency_percent < 75;
...
const int nblocks_stream_k_raw = std::min(max_blocks, ntiles_KV*ntiles_dst);
const int nblocks_stream_k_rounded = (nblocks_stream_k_raw / ntiles_dst) * ntiles_dst; // ntiles_dst の倍数に丸める
... efficiency_loss <= 5% なら丸めた値、そうでなければ丸めない値を採用 ...
blocks_num.x = nblocks_stream_k;
```

`ntiles_dst`はQuery数（`Q->ne[1]`、ncols1=1なら`q_ne1`と同じ）に比例するため、**`ntiles_dst`が`max_blocks=164`にどれだけきれいに割り切れるかで、KV次元の分割数（=部分和をいくつ合成するか）が非連続に変わる**：

| q_ne1 | ntiles_dst | blocks_num.x | KV分割数(blocks_num.x/ntiles_dst) |
|---:|---:|---:|---:|
| 10 | 20 | 160 | **8**（きれいに割れる） |
| 11 | 22 | 164 | **164/22≈7.45**（割り切れず丸め失敗→未丸めの164のまま） |
| 13 | 26 | 156 | **6**（きれいに割れる） |

KV分割数が変われば、softmax/weighted-sumの部分和を合成する順序が変わるため、浮動小数点結果が変わる。MMVQのnwarpsテーブルと全く同型の「occupancy最適化のための離散的分岐」が、FlashAttentionのグリッドサイジング側にも存在した。

### 13.3 「比率固定」では不十分（negative result）— 【訂正済み、29章参照】

`GGML_FA_FORCE_SPLIT_S=<s>`を追加し、`blocks_num.x = s * ntiles_dst`（KV分割数の**比率**を固定）を実装。s=6でB=10/11/13を再検証したところ、**ディスパッチログでは狙い通りs=6が統一されたが（blocks_num.x=48,120,132,156）、`kqv_out-5`はそれでも非exactのままだった**（max_diff≈32、ほぼ変化なし）。

当初はこの結果を「原因は、stream-kの実際のブロック↔KV範囲割り当てが
`kbc = blockIdx.x * total_work / gridDim.x` という**グローバルな整数除算**
（`fattn-mma-f16.cuh`）で決まっており、KV分割数の**比率**(s)を揃えても
`gridDim.x`（=blocks_num.x）の**絶対値**がB=10(120)とB=11(132)で異なる限り
丸め方が変わる」と解釈したが、**この解釈は数学的に誤りだった**（29章で訂正）。
`blocks_num.x = s * ntiles_dst`と固定した場合、
`kbc = floor(blockIdx.x * ntiles_KV * ntiles_dst / (s * ntiles_dst)) = floor(blockIdx.x * ntiles_KV / s)`
となり、`ntiles_dst`は式から消える。つまりsを固定すれば`kbc`の計算はBに
依存しないはずで、「grid絶対値がBごとに違うから丸めが変わる」という説明は
成立しない。

**本当の原因は、s=6という値の選択そのものが間違っていたこと**だった
（29章）。このモデル/GPU構成では`ntiles_KV=8`であり、B≤10の自然な
（`GGML_FA_FORCE_SPLIT_S`未指定の）状態では「1 KV tile ≒ 1 CUDA block」
すなわち**s=8**が成立していた。s=6は、B≤10のbaseline自体とも異なる
（未検証の）別のpartitionスキームを強制していただけであり、「stream-kの
比率固定では原理的に不十分」ことの証明にはなっていなかった。29章で
s=8を使うと完全にbit-exactになることを確認した。

### 13.3.1 【さらに後日追記】s=6実験の生ログを再解析 — 元の「非exact」判定自体がバグだった

本節冒頭の「s=6でもB=10/11/13は非exactのまま（max_diff≈32）」という
記述そのものが、実は誤った比較の産物だったことが後日判明した。当時の
生ログ（`/tmp/kqv_s6_b10.jsonl` / `_b11` / `_b13`、`kqv_out-5`の全行dump）が
残っていたため、`call`（decode呼び出し番号）だけで素朴に突き合わせた
ところ確かにmax_diff≈32.3〜32.3と出るが、これは**§25.2で後に発見された
のと全く同じ「call/list順ではなく絶対トークン位置でjoinしなければ
ならない」という整列バグ**そのものだった——B=10/11/13では検証バッチ
サイズが異なるため、同じ`call`番号でも指しているKV/クエリのチャンク
境界がB=10:10トークン刻み、B=11:11トークン刻み、B=13:13トークン刻みと
ズレており、単純比較は無関係な位置同士を比べていた。

`絶対位置 = call × B + row` で正しく再整列して比較し直すと：

| 比較 | 結果 |
|---|---|
| B=10 vs B=11（s=6） | **101/101位置、827,392/827,392要素、max_diff=0.0** |
| B=10 vs B=13（s=6） | **101/101位置、827,392/827,392要素、max_diff=0.0** |
| B=11 vs B=13（s=6） | **101/101位置、827,392/827,392要素、max_diff=0.0** |

**s=6でもB=10/11/13は相互に完全bit-exactだった。** 元の13.3節の否定的
結論（グリッド絶対値の丸め、という数学的にも誤りだった説明）は、説明
だけでなく実験データの解釈自体も誤りだったことになる。s=6は
「B≤10のstock baselineとは異なる（が内部的には自己無矛盾な）
partitionスキーム」を全B共通で強制していたに過ぎず、それ自体は
「stream-kの比率固定は原理的に機能する」ことを裏付ける結果だった。
詳しくは29.5節の一般証明を参照。

## 14. Part II 総括

| 誤差源 | 内容 | 状態 |
|---|---|---|
| ① MMVQ↔MMQ ファミリー切替 | `MMVQ_MAX_BATCH_SIZE=8`のハードコード閾値 | **固定（解消）** — B<=3→MMVQ, B>=4→MMQに最適化して統一可能、かつ速度面でも有利 |
| ② FlashAttention ncols1 specialization | クエリ数に応じ異なるコンパイル済みカーネルテンプレートを選択 | **固定（解消）** — `GGML_FORCE_FA_NCOLS1`で統一、bit-exact確認済み |
| ③ MMVQ内部 nwarps 切替 | `calc_nwarps`テーブル(1-4/5-8/9+で4/2/1 warps) | **固定（解消）** — 4列以下へのchunk化で吸収、**B=1〜10で完全bit-exact達成** |
| ④ FlashAttention stream-k グリッドサイジング | occupancy最適化のための`blocks_num.x`の整数除算丸め | **固定（解消）** — 29章参照。`GGML_FA_FORCE_SPLIT_S=8`（ntiles_KV=8に一致）で**B=1〜16の全域でbit-exact達成** |

**最終結論（29章の結果を反映して更新）**: 「量子化モデルではバッチサイズを変えると数値が不可避にズレる」という当初の前提は誤りだった。**FlashAttentionとMMVQ/MMQの計算構造（カーネルテンプレート選択・内部warp構成・stream-kグリッドサイジング）をBによらず統一すれば、B=1〜16という広い範囲で完全なbatch invarianceを実現できる**ことを実証した。B≥11の残差は、GPU occupancy最適化のためのstream-k動的スケジューリングという、より深い層の離散的分岐に起因していたが、原因は「グリッド絶対値の不統一」ではなく単に「KV分割数sの選択がB≤10のbaselineと異なっていたこと」であり、正しいsの値（このモデル/GPU構成ではntiles_KV=8に一致するs=8）を使うことで完全に解消した（29章）。

## 15. Part II で使用したコード変更・成果物

**コード変更（実験専用、`GGML_*`/`LLAMA_DUMP_*`環境変数が未設定なら通常ビルドと同一挙動）**:
- `tools/perplexity/perplexity.cpp`: teacher-forcing計測パス一式（top-20 logit dump、latency dump、real-batch/pad分離、cb_eval経由の任意テンソルdump）
- `ggml/src/ggml-cuda/ggml-cuda.cu`: matmul dispatchログ、MMVQ強制スキップ、MMVQ閾値のランタイム上書き
- `ggml/src/ggml-cuda/mmvq.cu`: switch文をcase 9〜16まで拡張（ハードリミット撤去）、nwarps=4固定のための列chunking、3段階（FP活性化/q8_1/MMVQ出力）ダンプ
- `ggml/src/ggml-cuda/fattn.cu`: FAディスパッチログ、ncols1固定オーバーライド
- `ggml/src/ggml-cuda/fattn-common.cuh`: stream-kグリッドサイジングログ、KV分割比率(s)固定オーバーライド
- `src/models/gemma4.cpp`: `attn_raw`チェックポイント追加（o_proj前後の切り分け用）

**成果物（`/tmp/.../scratchpad/mtp_experiment/`）**:
- `prepare_teacher_forced.py` / `teacher_forced/` — teacher-forcing用テキスト・トークン数manifest
- `run_teacher_forced.py` / `tf_dumps/` / `tf_timing/` — B=1〜16 dense sweep
- `analyze_teacher_forced.py` — 4指標・survival curve集計
- `run_forced_mmq.py` / `mmq_dumps/` / `mmq_timing/` — normal vs forced-MMQ比較
- `run_teacher_forced_fixed.py` / `fixed_dumps/` / `fixed_timing/` — 両fix適用後の再sweep
- `run_all_mmq.py` / `allmmq_dumps/`、`run_all_mmvq.py` / `allmmvq_dumps/` — ファミリー統一実験
- `run_mmvq_nwarps4.py` / `nwarps4_dumps/` — nwarps=4固定sweep
- `analyze_kernel_pinned.py` / `analyze_fixed.py` / `analyze_padding.py` — 各種比較解析
- 各種一時ログ（`/tmp/stages_*.jsonl`, `/tmp/fagrid_*.jsonl`, `/tmp/kqv_*.jsonl`等）— 二分探索の中間証跡

---

# Part III: bit-exact化後の高速化検討（現在の断面）

## 16. 目的の再設定

Part IIで確立した bit-exact 構成（FA ncols1固定 + MMVQ固定 + nwarps=4維持）を
実際のMTP speculative decodingに適用し、

1. MTP OFF（B=1逐次decode）とraw logitsまでbit-exact
2. その条件を維持したままMTPを高速化

を目指す段階に移行した。canonical baselineはstock llama.cppの
B=1・Q4_K_M・MMVQ・MMVQ内部`nwarps=4`である。

## 17. 現在のbit-exact構成（確定）

B=1〜10について、以下の4点を維持することでbaselineとbit-exactになることを再確認した。

1. FlashAttention `ncols1` specializationをcanonicalに固定
2. MMQへ切り替えずMMVQを使用（stockのB<=8/B>=9切替を採用しない）
3. MMVQを最大4列chunkに分割（B=5→4+1、B=7→4+3、B=10→4+4+2 等）
4. 各chunkでbaselineと同じ`nwarps=4` reduction topologyを維持

`nwarps=4`はB=1のstock baselineがそうだから採用しているだけで、数学的な必然性はない
（canonicalとして採用しているのはbaselineとのbit-exact性を保つため）。

## 18. End-to-end MTP検証（bit-exact版）

bit-exact版を実際のllama-server/MTPへ適用し、n=1,2,4,6,8,9で検証。

- token sequence: 全設定17/17 prompt完全一致
- raw logits: 全設定641/641位置bit-exact

n=9時点の実verification batch分布（B=1:41%, B=2:17%, B=3:16%, B=4:9%, B=5:5%,
B=6:3%, B=7:3%, B=8:2%, B=9:2%, B=10:2%）から、実際に踏む全Bが
bit-exact確認済み範囲（B<=10）に収まっていることを確認した。

## 19. bit-exact版の速度とトレードオフ

| n | tok/s | baseline比 | accepted/round |
|---|---:|---:|---:|
| OFF | 78.5 | — | — |
| 1 | 108.7 | +38.5% | 0.68 |
| 2 | 112.8 | +43.7% | 1.16 |
| 4 | 79.6 | +1.4% | 1.66 |
| 6 | 72.5 | -7.6% | 1.90 |
| 8 | 59.3 | -24.5% | 2.06 |
| 9 | 56.8 | -27.6% | 2.11 |

現時点の最高点は **n=2（baseline比+43.7%）で完全bit-exact**。n=3は未測定
（最大B=4でchunking不要なため測定価値が高い）。

大きいnで遅くなる理由：acceptance自体は増えるが、bit-exact版はB>4を
4列以下のMMVQ呼び出しに分解するため、MMQのようなlarge-batch向け高速kernelを
利用できない。加えてnを増やすほどdraft head自体の実行コストも増えるため、
追加draft/verificationコストが追加acceptedトークンの限界効用を上回る。

## 20. 試して効果がなかった高速化: single-launch grouped MMVQ

4列chunkをhost側loopで複数kernel launchする代わりに、single-launch grouped MMVQ
（現在の作業ツリーの`GGML_MMVQ_GROUPED`：`blockIdx.z`を`(sample_dst, column-group)`に
再解釈し、1回のlaunchで`ceil(ncols_dst/4)`個の列グループをカバーする方式）を実装した。

- bit-exact性: B=1〜10でchunk loop版と完全一致（副産物として確認）
- 速度: ほぼ改善なし

| B | loop | grouped |
|---|---:|---:|
| 1 | 12.3ms | 15.7ms |
| 4 | 19.6ms | 19.8ms |
| 8 | 35.9ms | 35.6ms |
| 10 | 46.0ms | 50.0ms |
| 16 | 65.5ms | 64.5ms |

→ 問題はkernel launch overheadではなく、「4列単位の小さい計算を繰り返すこと自体」がコスト。

## 21. 次の高速化案: column間でのweight load/decode reuse

本命は、baselineと同じ4-warp reduction orderを維持しながら、複数column間で
Q4_K weight load/decodeをreuseするMMVQ kernel。現状のchunk方式は概念的に
「4 cols分のweight処理→次の4 cols分でも同じweight処理を再度」という形になっており、
狙いは「weightをload/decodeするのを一度だけにし、col0〜col9すべてで使い回す」こと。

各columnのK方向の積和/reduction順序をbaseline MMVQ nwarps=4と完全に同一に保てば、
理論上bit-exact・weight reuse・B<=10の高速化を両立できる可能性がある。
register pressure / occupancy低下が最大の懸念。

### 21.1 前提確認（着手前にまず必要）

現行Q4_K MMVQで、複数column処理時にweight load/decodeが本当にcolumnごとに
繰り返されているかを確認する必要がある。コンパイラが既にhoist/reuseしているなら、
この案の旨味は小さい。

繰り返されているなら、Q4_K_M専用PoCとして、
`nwarps=4`固定・reduction order完全保存・weight load/decodeのみcolumn間共有・
B=2〜10程度・non-fusion MMVQ path限定のmulti-column kernelを作る方針。

評価順：①baselineとのraw-logit bit-exactness　②kernel単体latency B=1〜10
③register数/occupancy/memory traffic　④実MTP tok/s　⑤n=2,3,4,6等でend-to-end比較。

目標はn=2の+43.7%を維持しつつ、n=4以上でもaccepted/round増加を速度向上へ
変換できるようにすること。

## 22. 前提確認の結果：weight load/decodeの重複は「部分的」

PoC着手前の前提確認（21.1節）として、`build-mtp-test/`に残っていた既存ビルドの
`mmvq.cu.o`から`cuobjdump --dump-sass`で実際のQ4_K `mul_mat_vec_q`カーネルの
SASSを抽出し、`ncols_dst`（列数）ごとの命令数を比較した。

前回ラウンド（13章参照）はncu(Nsight Compute)のパフォーマンスカウンタ権限が
無く(`ERR_NVGPUCTRPERM`)、SASS目視だけでは`kbx`ループのunrollと列(j)の重複を
判別できず未確定のまま終わっていた。今回は`calc_rows_per_block`が
`ncols_dst=1`ではrows_per_cuda_block=1、`ncols_dst=2〜4`では2になる点を先に
確認し、rows数を揃えたncols_dst=2,3,4の3点で命令カテゴリ別に比較することで
一段階踏み込んだ。

| 命令種別 | 意味 | n=2 | n=3 | n=4 | 傾向 |
|---|---|---:|---:|---:|---|
| `IDP.4A`（内積計算） | weight×activationの実計算 | 24 | 36 | 48 | 完全に列数に比例（12n）— 原理的に共有不可能 |
| `LOP3.LUT`（nibble展開等のdecode） | weightのbit展開処理 | 61 | 87 | 113 | 一定部分(≈9) + 列数比例(26n)の混在 |
| `LDG`合計 | メモリロード | 30 | 38 | 44 | 非線形・predication混在で静的カウントのみでは判定困難 |

**結論**: 完全に重複しているわけでも、完全に共有されているわけでもなく、
**コンパイラ（nvcc/ptxas）が既に部分的にCSE（共通部分式除去）でweight関連の
ロード/decode命令の一部を列間で共有している**ことが分かった。ただし
`LOP3.LUT`の傾き26/列という大きな列依存項が残っており、decode処理の大部分は
まだ列ごとに再実行されている。`IDP.4A`（実際の内積計算）は原理的に
列ごとに必ず必要（weightは共有できてもweight・activation積和の結果自体は
列ごとに異なるため）であり、これは狙っているPoCでも削減不可能な部分。

**含意**: 「weight reuse kernel」の旨味はゼロではないが、コンパイラが既に
一部を先取りしている分、ナイーブな「4倍の重複が完全に残っている」という
想定よりは小さい可能性がある。静的命令数はSMでの動的実行コスト（LSU圧、
レジスタ圧、実際のメモリ帯域）と厳密には対応しないため、`ncu`権限問題が
未解決の現状ではこれ以上の定量化は難しい。次のステップとしては、
PoCをフルスクラッチで書く前に、まず小さいマイクロベンチマーク
（decode-once vs decode-per-columnを直接レイテンシ比較する最小カーネル）で
実際に効果があるかを先に測ることが望ましい。

## 23. マイクロベンチマーク実測：decode-once vs decode-per-column

21〜22節の前提確認を受け、実際にマイクロベンチマークを実装・実行した
（`bench-decode-reuse-mmvq.cu`、リポジトリ直下に保存）。

### 23.1 実装

`vecdotq.cuh`の`vec_dot_q4_K_q8_1`を2つに分割し、同一の
`vec_dot_q4_K_q8_1_impl_vmmq()`（実際の内積計算本体）を共有する形で
2種類のカーネルを実装：

- **decode-per-column**（現行相当）: 列jごとに`vec_dot_q4_K_q8_1()`をフル呼び出し
  （weight decodeを含む）。現在の`mmvq.cu`のソースレベル構造をそのまま再現。
- **decode-once**: weight decode（`v[]`, `scales`, `dm`）を行ローカルに1回だけ
  計算し、列ループでは activation gather + `vec_dot_q4_K_q8_1_impl_vmmq()`
  呼び出しのみ繰り返す。

両カーネルとも`nwarps=4`固定・`rows_per_cuda_block`テーブル（n=1→1, n=2〜4→2）・
shared memoryでのwarp間reduction構造まで、実際の`mul_mat_vec_q`テンプレートと
同一のlaunch configuration/reduction構造で統一し、差分は列ループの構造のみに
限定した。テスト対象は`n_embd=8192`相当（blocks_per_row=32）、nrows=8192の
Q4_K行列、200回反復・cudaEvent計測、RTX3090（sm_86）。

### 23.2 結果

| ncols_dst | rows_per_block | decode-per-column | decode-once | speedup | 出力差(max\|diff\|) |
|---:|---:|---:|---:|---:|---:|
| 1 | 1 | 0.111ms | 0.111ms | 1.00x | 0（自明） |
| 2 | 2 | 0.115ms | 0.112ms | 1.03x | **0.000e+00** |
| 3 | 2 | 0.154ms | 0.125ms | **1.23x** | **0.000e+00** |
| 4 | 2 | 0.203ms | 0.155ms | **1.31x** | **0.000e+00** |

3回の再実行でも速度差は再現（誤差2%未満）。

**重要**: decode-per-columnとdecode-onceの出力は全ncolsで**完全にbit-exact一致**
（max|diff|=0）。同じ`vec_dot_q4_K_q8_1_impl_vmmq()`を呼んでいる以上当然だが、
これはこの高速化が**精度を一切犠牲にしないbit-exact維持のまま**得られる
ことを実測で裏付けている（既存のbit-exact構成: FA固定+MMVQ固定+nwarps=4維持、
と両立可能）。

### 23.3 22節（静的SASS解析）との整合性

n=2ではわずかな差（+3%）しかない一方、n=3〜4では明確な差（+23〜31%）が
出ており、22節で見た「コンパイラが一部だけCSEしている」という静的解析の
読みと定性的に整合する。ただし実測の効果（B=4で+31%）は、静的命令数の
比較だけから予想したよりも大きく出ており、動的実行コスト（レジスタ圧・
LSUスループット）まで含めると、コンパイラの自動最適化では拾いきれない
実質的な高速化余地がある、という結論を実測で確認した。

### 23.4 結論・次のステップ

- **weight-reuse PoCへの投資は正当化される**: B=4だけでも31%のカーネル単体
  高速化がbit-exactを維持したまま得られることを実証した。
- ただしこれはMMVQカーネル単体のマイクロベンチマークであり、
  `quantize_row_q8_1_cuda`のオーバーヘッド・カーネル起動オーバーヘッド・
  モデル全体の他レイヤー計算は含まれていない。実MTPのtok/sへの反映は
  Amdahlの法則により部分的になる点に注意（19節の実測ではMMVQは
  decode全体の一部）。
- 今回のベンチマークはncols_dst=1〜4（nwarps=4のcanonical regime）のみ。
  B=5〜10（本来nwarps=2のregimeだが、bit-exact維持のため4列chunkに
  分解している範囲）についても同様のdecode-once化で追加の高速化余地が
  ある可能性が高く、次の検証対象。
- 次の実装ステップ: 今回のマイクロベンチマークの`bench_q4k<NCOLS,ROWS,true>`
  カーネル構造を、実際の`mul_mat_vec_q`テンプレート（`mmvq.cu`）に
  `DECODE_ONCE`相当のバリアントとして統合し、①teacher-forcingでのbaseline
  B=1とのbit-exactness再確認、②実際のB=1〜10 latency測定、③実MTPでの
  end-to-end tok/s計測（n=2,3,4等）という評価順に進める。

## 24. 実mmvq.cuへの統合（Stage 1: 本番カーネル + 統合bit-exact検証）

23節のマイクロベンチマークで有望性が確認できたため、実際の`mmvq.cu`に
decode-onceを統合した。

### 24.1 実装

`ggml/src/ggml-cuda/mmvq.cu`に以下を追加：

- `Q4KWeightDecoded`構造体、`q4k_decode_weight()`（weight-onlyの前段：
  int quantペア・6-bit scale/minニブル・dm）、`q4k_dot_column()`
  （activation-onlyの後段：`vec_dot_q4_K_q8_1_impl_vmmq()`を共有）
- `mul_mat_vec_q4_K_decode_once<ncols_dst>`カーネル：既存の
  `mul_mat_vec_q<GGML_TYPE_Q4_K, ncols_dst, false, false>`と全く同じ
  `nwarps=4`・`rows_per_cuda_block`テーブル・shared memory reduction構造を
  保ったまま、列ループの内側だけを「weight decodeを行ごとに1回→列方向に
  再利用」という構造に変更（ids/fusionは非対応、MTP検証パスには不要）
- `ggml_cuda_mul_mat_vec_q()`に`GGML_MMVQ_Q4K_DECODE_ONCE`環境変数での
  分岐を追加。`!ids && src0->type==GGML_TYPE_Q4_K`のとき、既存の
  `GGML_MMVQ_FORCE_NWARPS4`と同じ4列chunk方式でこの新カーネルを呼ぶ
  （bit-exact topologyを変えない設計を踏襲）

### 24.2 検証方法と結果：実GGMLグラフでの統合テスト

マイクロベンチ（23節）はカーネルを直接呼ぶ自作ハーネスだったため、今回は
一段階強い検証として、`ggml_mul_mat()`→`ggml_cuda_mul_mat()`→
`should_use_mmvq()`→`ggml_cuda_mul_mat_vec_q()`という**実際の本番ディスパッチ
経路**を丸ごと通すテストプログラム（`verify_decode_once.cpp`）を作成した。
`ggml_quantize_chunk()`で実際にQ4_K量子化した重み（n_embd=8192,
n_out=4096の乱数行列）を使い、`GGML_MMVQ_Q4K_DECODE_ONCE`のON/OFFで
同一graphを実行し出力を比較。

| ncols_dst | 出力 | stock latency | decode-once latency | speedup |
|---:|---|---:|---:|---:|
| 1 | **BIT-EXACT**（4096/4096要素） | 0.0312ms | 0.0308ms | 1.01x |
| 2 | **BIT-EXACT**（8192/8192要素） | 0.0338ms | 0.0314ms | 1.08x |
| 3 | **BIT-EXACT**（12288/12288要素） | 0.0385ms | 0.0330ms | 1.17x |
| 4 | **BIT-EXACT**（16384/16384要素） | 0.0457ms | 0.0387ms | **1.18x** |

全ncols_dstでmax|diff|=0（bit-exact）を確認。速度面では、量子化
オーバーヘッド（`quantize_row_q8_1_cuda`）やkernel launch/graph traversal
オーバーヘッドまで含めた「実際にモデルが辿るのと同じ経路」での計測になる
ため、23節のカーネル単体ベンチ（B=4で1.31x）より控えめな数値（B=4で1.18x）
になっているが、依然として明確な高速化が実測できている。

**Stage 1（MMVQ単体 bit-exact、old MMVQ vs decode-once、B=1〜4で全要素exact）
は達成**。次はStage 2（teacher-forcing full modelでのbit-exact維持確認、
`gemma-4-12b-it-Q4_K_M.gguf`使用）に進む。

## 25. Stage 2: teacher-forcing full modelでのbit-exact維持確認

実モデル（`gemma-4-12b-it-Q4_K_M.gguf`）でのteacher-forcing評価。Part II §12.3
で使われた既存の17プロンプト分のteacher-forced継続テキスト
（`teacher_forced/pX.txt`、tokenレベルmanifest済み）とcanonicalなbit-exact
構成（`GGML_FORCE_FA_NCOLS1=1` + `GGML_MMVQ_MAX_BATCH=16`）をそのまま流用し、
新たに`GGML_MMVQ_Q4K_DECODE_ONCE=1`を追加したB=1〜10のdense sweepを実行、
既存の`nwarps4_dumps/`（decode-once導入前の、Part IIで検証済みのcanonical
bit-exact結果）と突き合わせた。

### 25.1 一つ目のはまりどころ：非Q4_Kテンソルのnwarps

最初の実行では`GGML_MMVQ_FORCE_NWARPS4=1`を付け忘れ、B=5以降で大量の不一致が
発生した。原因は、Gemma-4-12B-it Q4_K_M量子化では一部のテンソル
（embedding/output等）がQ4_K以外の量子化型（Q6_K等）になっており、
`GGML_MMVQ_Q4K_DECODE_ONCE`の分岐は`src0->type==GGML_TYPE_Q4_K`のみを
インターセプトするため、それ以外の量子化テンソルはB>4で従来通り
バッチサイズ依存のnwarps（5〜8列→nwarps=2）にフォールバックしてしまう
ため。`GGML_MMVQ_FORCE_NWARPS4=1`を併用（Q4_K以外のテンソルにnwarps=4
chunkingを強制）したところ解消した。decode-oneのバグではなく検証設定の
不備だったが、混在量子化モデルでこの手のfixを導入する際の実務上の
注意点として記録しておく。

### 25.2 比較方法

異なるB間ではteacher-forcingの物理バッチ境界により、スコアリングされる
絶対トークン位置の集合が僅かにズレる場合がある（`real_batch=1`特有の
chunk境界アーティファクト）ため、リスト順ではなくJSONLの`"pos"`
（絶対トークン位置）でjoinしてから比較する必要があった（最初リスト順で
比較して大量の偽陽性divergenceを検出し、原因を特定して修正）。

### 25.3 結果

17プロンプト・全1283スコアリング位置（トークン）で、B=2〜10の全てにおいて
decode-once有効時の出力（true_tok・top1トークンID・top1 logit・true_logit）が
baseline B=1と**1283/1283、完全bit-exact**。旧nwarps4（decode-once無効）との
クロスチェックも同様に1283/1283 exactで、Part II §12.3の結果を再現・確認した。

| B | 出力 | old(ms) | new(ms) | speedup |
|---:|---|---:|---:|---:|
| 2 | BIT-EXACT (1283/1283) | 13.77 | 12.84 | 1.07x |
| 3 | BIT-EXACT (1283/1283) | 16.42 | 14.61 | 1.12x |
| 4 | BIT-EXACT (1283/1283) | 19.60 | 16.93 | 1.16x |
| 5 | BIT-EXACT (1283/1283) | 28.97 | 26.24 | 1.10x |
| 6 | BIT-EXACT (1283/1283) | 30.77 | 27.14 | 1.13x |
| 7 | BIT-EXACT (1283/1283) | 33.69 | 29.33 | 1.15x |
| 8 | BIT-EXACT (1283/1283) | 36.14 | 31.09 | 1.16x |
| 9 | BIT-EXACT (1283/1283) | 45.63 | 40.53 | 1.13x |
| 10 | BIT-EXACT (1283/1283) | 46.62 | 40.55 | 1.15x |

（B=1は old 12.28ms / new 10.33ms / 1.19xだが、これはB=1では理論上decode-once
のメリットが無い（列が1本しかなくreuseできない）ため、単純な測定ノイズ
（GPUクロック/熱状態の違いによる別時刻計測間のブレ）と解釈するのが妥当。
Stage 1の単一カーネルレベルの計測ではB=1は1.00x前後だった。）

B=5〜10では、chunk構造上（例: B=9→4+4+1）末尾に生じるncols_dst=1の
remainder chunkがreuseの恩恵を受けないため、B=4単体（1.16x）よりやや
低めの速度向上（1.10〜1.16x）になっている。

**Stage 2達成**: B=1〜10の全域でtoken列・raw logitsとも完全bit-exactを
維持したまま、実モデルのverificationレイテンシが7〜19%短縮されることを
実モデル・実プロンプトで確認した。次はStage 3（今回のtiming計測で実質
兼ねている）・Stage 4（実MTP end-to-end、特にn=3のsweet spot検証）。

## 26. Stage 4: 実MTP end-to-endでは、n>=4で逆に悪化した（重要・未解決）

Stage 1・2の結果を受け、実際の`llama-server` MTP speculative decoding
（`-md mtp-gemma-4-12b-it-Q8_0.gguf --spec-type draft-mtp`）で
n=1,2,3,4,6,8,9をエンドツーエンド計測した。canonical bit-exact構成
（`GGML_FORCE_FA_NCOLS1=1` + `GGML_MMVQ_MAX_BATCH=16` +
`GGML_MMVQ_FORCE_NWARPS4=1`）に`GGML_MMVQ_Q4K_DECODE_ONCE=1`を追加。

### 26.1 結果：Stage 1・2と正反対

同一セッション内・直後に新旧設定を交互に実行するcontrolledなA/B比較
（17プロンプト平均、`--seed 42 --temp 0`で決定論的）：

| n | OLD（decode-once無し, bit-exact） | NEW（decode-once有り） | 比 |
|---:|---:|---:|---:|
| 1 | 109.69 tok/s | 111.63 tok/s | 1.018x |
| 2 | 114.07 tok/s | 114.67 tok/s | 1.005x |
| 3 | 107.60 tok/s | 103.75 tok/s | 0.964x |
| 4 | 81.39 tok/s | 72.19 tok/s | **0.887x** |
| 8 | 60.40 tok/s | 47.94 tok/s | **0.794x** |

**n=1,2はほぼ横ばい（誤差範囲）、n=3でわずかに悪化、n>=4では明確に悪化**
（n=8で-20.6%）。これはStage 1（カーネル単体+実GGMLパスで最大+31%/+18%）・
Stage 2（teacher-forcingのdecode()単体タイミングでB=4:+16%, B=8:+16%）と
**正反対の結果**であり、「n=3がsweet spotになるのでは」という仮説は
実データでは支持されなかった。むしろn=1〜2という既存の推奨（Part III §19）
が変わらず最良のままで、decode-oneはそこに何も追加しない上に、
n>=4では明確な逆効果になっている。

### 26.2 反証した仮説：レジスタ圧迫によるoccupancy低下

「実運用の並行ワークロード下ではdecode-oneのレジスタ使用量が多く
occupancyを圧迫するのでは」という仮説を`nvcc -Xptxas -v`のコンパイル時
レジスタレポートで検証（`ncu`権限問題を回避できる、実行時プロファイル
不要な確認方法）：

| ncols_dst | 汎用kernel（旧） | decode-once（新） |
|---:|---:|---:|
| 1 | 38 registers | 40 registers（ほぼ同等） |
| 4 | **91 registers** | **80 registers（新の方が少ない）** |

decode-onceの方がレジスタ使用量は同等以下（ncols_dst=4ではむしろ12%少ない）
であり、shared memory使用量も同一（3072 bytes）。**レジスタ圧迫による
occupancy低下という仮説は棄却**された。

### 26.3 未解決：何がe2eで悪化を引き起こしているか

Stage 2（llama-perplexityでのteacher-forcing、`-b B -ub B`固定バッチ）では
speedupが一貫して観測されたのに対し、Stage 4（llama-server実MTP、
verification batchがround毎に1〜n_max+1で変動、draft head実行・
サンプリング・KVキャッシュ管理を含む）では悪化する、という食い違いの
根本原因は特定できていない。候補として：

- CUDA Graph captureとの相互作用（verification batch形状がround毎に
  変わるMTP特有の状況で、専用kernelの追加がgraph再capture頻度や
  カーネル選択の一貫性に影響している可能性）
- 実運用では多数の異なるQ4_Kテンソル（各層のQ/K/V/O・gate/up/down）が
  1 round内で連続して呼ばれるため、単一テンソルの反復ベンチマーク
  （Stage 1・2はどちらも同種の繰り返し計測）では見えない、テンソル間の
  何らかのスケジューリング特性の違い
- 若しくは、より単純に、Stage 2のteacher-forcing測定条件
  （固定バッチサイズを全roundで強制、`-b B -ub B`）が実際のMTP実行時の
  混合バッチサイズパターンと構造的に異なり、Stage 2の速度改善自体が
  「実運用のバッチサイズ分布」を正しく代表していなかった可能性

`ncu`のパフォーマンスカウンタ権限問題（root権限要、Part I §13.1参照）が
未解決のため、これ以上の動的プロファイリングによる特定はこの環境では
困難。

### 26.4 【訂正】この結論は誤りだった — 原因はfusion引数の欠落バグ

27章のround-level time decompositionでこの節の結論は覆った。26章で
観測された「end-to-endでn>=3以降悪化する」という現象は、decode-one
自体の設計・性能上の問題ではなく、**実装バグ（Gemma4のSwiGLU FFN
fusion引数を渡し忘れていた）による生成テキストの破壊**が原因だった。
正しい結論は「decode-oneは実際にend-to-endでも一貫して高速化する」
に置き換わる。以下は誤った結論として**撤回**。詳細は27章参照。

~~- decode-oneをこのまま実運用（MTP end-to-end）に投入することは推奨しない~~
~~- 既存の推奨（Part III §19: n=2、+43.7%）はdecode-one無しのままがベスト~~

## 27. Round-level time decomposition — バグ発見と修正、正しい結論

26章の「n>=4でend-to-end悪化」という結果を受け、「MMVQ kernel内部を
これ以上削るより、まずMTPラウンドを完全に時間分解すべき」との方針転換で、
①ラウンドごとのdraft生成/verification decode/accept時間の内訳、②
verification batch sizeごとの発生回数・合計msをsource of truthとして
実測する仕組みを実装した。

### 27.1 実装：`LLAMA_DUMP_MTP_ROUNDS`

`tools/server/server-context.cpp`に、getenv gated JSONL dumpを3箇所追加：

- `common_speculative_draft()`呼び出し（draft-gen、round開始点） —
  `{"phase":"draft","round":R,"ms":X,"n1":n_draft_total,"n2":n_slots}`
- `llama_decode(ctx_tgt, batch_view)`呼び出し（verify decode） —
  `{"phase":"verify","round":R,"ms":X,"n1":batch_n_tokens,"n2":0}`
- `common_sampler_sample_and_accept_n()`呼び出し（accept/reject） —
  `{"phase":"accept","round":R,"ms":X,"n1":n_draft,"n2":n_accepted}`

`round`はfile-staticなカウンタで、drafting tickごとに1つ進み、同一tick内の
draft/verify/acceptが同じroundとして相関付けられる。

**一つ目のはまりどころ**: 最初の実装では、複数プロンプトを連続送信する
ベンチマークで、2件目以降のプロンプトの**prompt prefillバッチ**（B=14〜47
相当の巨大バッチ）が誤って"verify"としてダンプされ、集計を汚染していた
（prefillとMTP verificationは同じ`decode()`コードパスを共有するため）。
`g_mtp_tick_is_verify`フラグ（drafting tickの間だけtrueにする）を追加して
prefillを除外し、解消した。

### 27.2 決定的な発見：ラウンド数自体が違う → 出力破壊を検知

修正後のクリーンな計測で見えたのは、「1回あたりの処理が遅い」ではなく
**decode-one有効時のラウンド数そのものが増えている**という異常だった
（n=1で365→477、n=4で242→352ラウンド）。48トークン生成に必要な
ラウンド数が増えるのはaccept率が下がっている証拠であり、これはbaseline
とbit-exactなはずのverificationが実際には違う判断をしていることを意味する。

生成テキストを直接比較したところ、decode-one有効時は完全に破壊されていた：

```
OLD: 富士山の標高は3,776メートルです。
NEW: It seems like you're looking for a specific type of content or...
```

**MTPを完全にOFFにした素のB=1逐次デコードですら壊れていた**
（`ItlSor Bil Bil Bil Bil == == ==...`という文字化け状の出力）。これは
Stage 1（`ggml_mul_mat`直接呼び出し）・Stage 2（`llama-perplexity`
teacher-forcing）の両方でbit-exactと確認していたにも関わらず、
実際のllama-serverでは壊れているという深刻な矛盾だった。

### 27.3 原因調査：CUDA Graph・n_parallel・chunk数を順に反証

- **CUDA Graph仮説**: `GGML_CUDA_DISABLE_GRAPHS=1`で無効化しても再現 → 棄却
- **n_parallel仮説**: サーバのデフォルト`n_parallel`が4（`kv_unified=true`、
  `llama-perplexity`の1とは異なる）ことを発見し疑ったが、`--parallel 1`
  を明示指定しても再現 → 棄却
- **多チャンクprefill仮説**: `llama-perplexity`で`-b 30 -ub 30`
  （8チャンク相当）のteacher-forcingを直接実行したところ103/103 bit-exact
  → 棄却

### 27.4 根本原因の特定：fusion引数の欠落

`ggml_cuda_mul_mat_vec_q()`内の既存コードには、Gemma4のSwiGLU FFN
（gate_proj+up_projを1回のmul_mat_vec_qにfuseする最適化、
`ggml_cuda_should_fuse_mul_mat_vec_q()`で判定）用の`fusion_local`
（gate/bias/scaleポインタ）を渡す仕組みが既にあった。しかし
`GGML_MMVQ_Q4K_DECODE_ONCE`の分岐（24章で追加）は**この`fusion_local`を
一切自分のkernelに渡していなかった**。llama-serverの呼び出しパターンで
この融合が有効化されるケースがあり、その場合decode-oneは黙って
「融合なし（gate側の掛け算・活性化を無視した）」誤った計算をしていた。
FFNは全layer毎回通るため、1トークン目から出力全体が破壊されていた。

`ggml_mul_mat`を直接呼ぶStage 1のテストや`llama-perplexity`ベースの
Stage 2がbit-exactだったのは、これらの経路でたまたまこの融合パスを
踏んでいなかったため（perplexity/直接テストのgraph構築が、server decode
と同じ融合最適化を必ずしもトリガーしない）。

### 27.5 修正

```cpp
const bool mmvq_q4k_has_fusion = fusion_local.gate != nullptr || fusion_local.x_bias != nullptr ||
    fusion_local.gate_bias != nullptr || fusion_local.x_scale != nullptr || fusion_local.gate_scale != nullptr;
if (!ids && !mmvq_q4k_has_fusion && src0->type == GGML_TYPE_Q4_K && getenv("GGML_MMVQ_Q4K_DECODE_ONCE")) {
    ...
}
```

fusionが必要なケースでは既存の（fusion対応済みの）パスに自動フォール
バックするようにしただけで、decode-one本体のロジックは無変更。

### 27.6 修正後の結果：round数が完全一致、正しい高速化を確認

修正後、old（decode-one無し）とnew（decode-one有り）の**ラウンド数が
全く同じ**（n=1:365, n=2:292, n=3:260, n=4:242）になり、生成テキストも
全プロンプトで正しい内容に復帰した。フェーズ別の内訳（17プロンプト
合計、controlled A/B）：

| n | phase | old total(ms) | new total(ms) | delta |
|---:|---|---:|---:|---:|
| 1 | draft  | 407.2 | 406.4 | -0.2% |
| 1 | verify | 5072.4 | 4723.1 | **-6.9%** |
| 1 | accept | 117.3 | 117.9 | +0.5% |
| 2 | draft  | 649.6 | 650.3 | +0.1% |
| 2 | verify | 4784.5 | 4264.7 | **-10.9%** |
| 2 | accept | 120.3 | 119.2 | -0.9% |
| 3 | draft  | 864.7 | 866.5 | +0.2% |
| 3 | verify | 5050.8 | 4400.9 | **-12.9%** |
| 3 | accept | 122.2 | 120.4 | -1.5% |
| 4 | draft  | 1089.8 | 1088.5 | -0.1% |
| 4 | verify | 6924.4 | 6301.4 | **-9.0%** |
| 4 | accept | 121.5 | 120.9 | -0.5% |

**draft・acceptフェーズはdecode-oneの影響を受けず（想定通り、draft headは
Q8_0で対象外）、verifyフェーズだけが一貫して6.9〜12.9%短縮**。n=3の
verifyが最も改善幅が大きい（-12.9%、B=4単体・chunkingなし）。n=4
（B=5、4+1のchunking）はn=3よりやや改善幅が小さい（-9.0%）ものの、
それでも明確にプラス。

verification batch-size別（n=4、new設定）：B=5（4+1 chunk、n=4の支配的
batch）が226/242ラウンドを占め、avg_ms=29.43→26.79（-9.0%）。B=2〜4
（chunkingなしで完結する少数ラウンド）も-8〜11%程度で一貫して改善。
**これにより「n=2→3でどこから損し始めるのか」という問いには「損は
発生していない」、「n=4でchunkingがどれだけ効いているか」には
「chunking無しのn=3の-12.9%に対しn=4は-9.0%と、多少薄まるが依然プラス」
と、推測ではなく数字で回答できる。**

end-to-end tok/s（17プロンプト平均、controlled A/B、baseline
（MTP off）= 79.55 tok/s）：

| n | old(tok/s) | new(tok/s) | speedup | vs baseline |
|---:|---:|---:|---:|---:|
| 1 | 109.94 | 117.28 | 1.067x | +47.4% |
| 2 | 114.50 | **125.94** | 1.100x | **+58.3%** |
| 3 | 107.98 | 120.85 | 1.119x | +51.9% |
| 4 | 80.50 | 87.16 | 1.083x | +9.6% |

**n=2が引き続きsweet spotだが、decode-oneにより+43.7%（Part III時点）
から+58.3%へさらに改善**。n=1,2,3,4の全域で一貫して正の効果を確認。

### 27.7 教訓・現時点の結論

- **今回の一番の教訓は「end-to-end round accountingをsource of truthに
  すべき」という方針転換そのものが正しかったこと**。kernel latencyだけを
  見ていたら「n>=4で悪化」という誤った結論のまま次のPoCに進んでいた
  可能性が高い。round-level accountingでラウンド数の異常という
  一次情報に到達できたことで、バグそのものを発見できた。
- Stage 1・2（isolated kernel bench、teacher-forcing）はどちらも
  「fusionを踏まない」テスト経路だったため、fusion関連のバグを
  原理的に検出できなかった。**bit-exact検証は、実際のデプロイ経路
  （fusionを含む）を通したテストでなければ不十分**という一般的な教訓。
- **現時点の結論（訂正版）**: decode-oneはbit-exactを維持したまま、
  n=1〜4の全域でverificationレイテンシを一貫して6.9〜12.9%短縮し、
  end-to-endでもn=2で+58.3%（旧ベストの+43.7%から更新）を達成する、
  **実用に足る高速化**である。
- 残タスク: fusionガードの追加により今回は「安全側にフォールバック」
  という形で対処したが、fusion対応版のdecode-oneカーネル
  （gate側の重みも同様にdecode-once化する）を実装すれば、fusionが
  かかるテンソルでも高速化を得られる可能性があり、次のPoC候補となる。

### 27.8 クリーンな再計測（n=1〜9、round-accounting計装オフ）

27.6節の数値は`LLAMA_DUMP_MTP_ROUNDS`計装（ラウンド毎に3回のfopen/fprintf/
fclose）を有効にしたまま計測しており、その分のI/Oオーバーヘッドが絶対値に
乗っていた可能性がある。計装を完全にオフにした状態で、n=1,2,3,4,6,8,9の
全域を2回ずつ（計装なし・controlled A/B）で再計測し、再現性を確認した。

| n | old(tok/s) | new(tok/s) | speedup | vs baseline(78.77) |
|---:|---:|---:|---:|---:|
| 1 | 110.09 | 117.48 | 1.067x | +49.1% |
| 2 | 113.95 | **125.59** | 1.102x | **+59.4%** |
| 3 | 107.40 | 120.01 | 1.117x | +52.4% |
| 4 | 80.17 | 86.86 | 1.083x | +10.3% |
| 6 | 72.60 | 81.27 | 1.119x | +3.2% |
| 8 | 59.63 | 65.72 | 1.102x | -16.6% |
| 9 | 57.30 | 64.13 | 1.119x | -18.6% |

各n・各設定で2回ずつ実行し、runs間の差は最大でも0.3%程度と極めて
安定していた（例: n=2 new は125.54/125.64）。

**結論**: decode-oneはn=1〜9の**全域で一貫して+6.7%〜+11.9%の高速化**を
実現する（バグ修正前の27.6節の数値ともほぼ整合）。ただしn=6以降は
そもそもMTP自体がbaselineを下回る領域（Part III §19で既に確認済みの
「n=4以降は追加のverificationコストが上回る」現象）であり、decode-one
はその領域を「多少マシにする」だけで、n自体をbaseline超えまで押し戻す
ほどの効果はない。**総合的なsweet spotは引き続きn=2**（125.59 tok/s、
baseline比+59.4%、bit-exact確認済み）。

## 28. Tree MTPの理論上限：draft accuracyボトルネックかverification bandwidthボトルネックか

「MMVQ kernel内部をこれ以上削るより、まずMTPラウンドを完全に時間分解し、
tree実装に入る前に理論上限を計算すべき」との方針で、n=1,2,3,4,6,8,9の
round accountingデータ（decode-one込み、bit-exact）から、draft time /
verify time / candidate数 / accepted数を横断的に分解し、Tree MTPの
採算ラインを計算した。

### 28.1 verify cost C(B)：chunk境界に階段状のジャンプがある

全n構成のround accountingデータをpoolして、実際の検証batch size Bごとの
平均verify時間を求めた：

| B | avg_ms | 増分（vs B-1） |
|---:|---:|---:|
| 2 | 13.00 | — |
| 3 | 14.73 | +1.73 |
| 4 | 17.08 | +2.35 |
| **5** | **26.81** | **+9.73（急増）** |
| 6 | 27.79 | +0.99 |
| 7 | 28.96 | +1.16 |
| **8** | **32.31** | +3.35 |
| **9** | **40.97** | **+8.66（急増）** |
| 10 | 41.81 | +0.84 |

B=4→5、B=8→9で明確な階段状ジャンプがあり、これはdecode-oneの4列chunk
境界（21〜27章参照）を1つ跨ぐたびにコストが跳ねているため。滑らかな
線形コストではなく、**離散的なverification bandwidth制約が実在する**
ことの直接的な構造的証拠。

draft cost D(n)はほぼ線形（n=1:1.11ms〜n=9:10.28ms、約1.1ms/token）で、
verify costに比べて小さく、chunk境界のような非連続性もない。

### 28.2 draft accuracyの減衰（n=9データからのsurvival curve）

S(k)=P(accepted>=k)を、最も深いn=9のround（220ラウンド）から算出：

| k | S(k) | p_k（直前位置通過後の継続確率） |
|---:|---:|---:|
| 1 | 0.636 | 0.636 |
| 2 | 0.455 | 0.714 |
| 4 | 0.186 | 0.651 |
| 6 | 0.091 | 0.714 |
| 9 | 0.018 | 0.500 |

position 1時点で既に36%は最初の候補で外れる。draft accuracy自体も
決して高くない（tree的なhedgeの原理的な余地はある）ことを示す。

### 28.3 Break-even分析：ブランチが採算ラインを超えるのに必要な救済確率

100%救済（1位が外れたら2位が必ず当たる）という非現実的な上限では、
ほぼ常にbranchが勝ってしまい意味のある判定にならなかったため
（S(0)=1という無条件確率と、長いchainの条件付き確率を比較する形になり
数学的にほぼ自明にbranch有利になるだけの人工物）、より実用的な指標として
「現状最良のn=2構成（cost_per_token=14.98ms/token）に追いつくために
必要な救済確率」を計算した：

| ブランチ追加位置 | 追加verifyコスト | 必要なP(rescue) |
|---|---:|---:|
| n=2構成に追加（verify B: 3→4、chunk内） | +2.35ms | **15.7%** |
| n=3構成に追加（verify B: 4→5、chunk境界跨ぎ） | +9.73ms | **64.9%**（非現実的） |
| n=4構成に追加（verify B: 5→6、chunk内） | +0.99ms | **6.6%**（かなり緩い） |

### 28.4 結論・判定

**「verification bandwidth」ボトルネック説を支持する構造的証拠
（chunk境界のコスト階段）は強いが、「treeは常に悪化する」とは断定
できない。** 鍵はブランチの挿入位置：

- MMVQのchunk境界（4列）を跨ぐ位置にブランチを挿入すると、
  64.9%という非現実的に高い救済確率が要求され実質詰み。
- chunk内に収まる位置（例: B=5→6）なら、わずか6.6%の救済確率で
  採算ラインを超える。draft head自体の位置別accuracy（28.2節）を
  踏まえれば、6.6〜15.7%というハードルは決して非現実的な水準
  ではない。

**次の一手（tree実装より先にやるべき、最も安いステップ）**: MTPヘッドの
実際のtop-2 draft accuracy（1位候補が外れた時に2位候補が正解する頻度）
を測定すること。これはtree MTP本体の実装よりずっと安価な実験であり、
6.6〜15.7%のレンジに収まるかどうかだけで着手可否を判定できる。
理論上限の計算だけでは「切れる」ほど悲観的ではなかったため、次段階は
このtop-2精度測定に進むのが合理的。

## 29. 誤差源④の完全解決：`GGML_FA_FORCE_SPLIT_S=8` でB=1〜16が完全bit-exact

13.3節の「比率固定（s=6）では不十分」というnegative resultについて、
数学的に成立しないはずの解釈（「グリッド絶対値がBごとに違うから整数除算の
丸めが変わる」）で片付けていた点を指摘され、再検証した。

### 29.1 13.3の解釈の誤りを数式で確認

`blocks_num.x = s * ntiles_dst`と固定した場合の`kbc`計算（`fattn-mma-f16.cuh`）：

```
kbc = floor(blockIdx.x * (ntiles_KV * ntiles_dst) / gridDim.x)
    = floor(blockIdx.x * (ntiles_KV * ntiles_dst) / (s * ntiles_dst))
    = floor(blockIdx.x * ntiles_KV / s)
```

`ntiles_dst`が約分されて消えるため、sを固定すれば`kbc`（ブロック↔KV範囲の
割り当て）はBに数学的に依存しないはずである。したがって13.3の「grid絶対値
の不統一が原因」という説明は、s=6のnegative resultの正しい説明になって
いなかった。

### 29.2 仮説：s=6ではなくs=8が正しい値だった

このモデル/GPU構成（RTX3090, Gemma4-12B, full_attention層）では
`ntiles_KV=8`（`LLAMA_LOG_FA_GRID`のログで確認済み、13.2節）。B≤10の
自然な（`GGML_FA_FORCE_SPLIT_S`未指定の）状態でのblocks_num.xを`ntiles_dst`
で割ると：

| q_ne1(=B) | ntiles_dst | 自然なblocks_num.x | 割合(=s) |
|---:|---:|---:|---:|
| 10 | 20 | 160 | **8**（ちょうど割り切れる） |
| 11 | 22 | 164（occupancy capにヒット） | 164/22≈7.45（sが割り切れず変化） |
| 13 | 26 | 156（capから26の倍数に丸め） | **6**（ちょうど割り切れる） |

つまりB≤10のbaseline自体が暗黙に**s=8**で動いていた。13.3で試したs=6は、
このbaselineとは**別のpartitionスキーム**を強制していただけであり、
「stream-kの比率固定は原理的に効かない」ことの反証にはなっていなかった
（baselineと違うsを使えば当然baselineとは一致しない、というだけの話）。

### 29.3 検証：`GGML_FA_FORCE_SPLIT_S=8`

`GGML_FORCE_FA_NCOLS1=1` + `GGML_MMVQ_MAX_BATCH=16` + `GGML_MMVQ_FORCE_NWARPS4=1`
（既存のbit-exact構成）に`GGML_FA_FORCE_SPLIT_S=8`を追加し、`kqv_out-5`
（FlashAttention出力そのもの、13.1節の犯人特定ポイント）をB=1基準で比較。

まず1プロンプト（p9、105トークン）でB=1 vs B=10/11/13/14/15/16：

| 比較 | 結果 |
|---|---|
| B=1 vs B=10 | **105/105 exact**, max_diff=0.0 |
| B=1 vs B=11 | **105/105 exact**, max_diff=0.0 |
| B=1 vs B=13 | **105/105 exact**, max_diff=0.0 |
| B=1 vs B=14/15/16 | **105/105 exact**, max_diff=0.0 |

`LLAMA_LOG_FA_GRID`でblocks_num_xが`8*ntiles_dst`（64, 80, 96, ...）に
統一されていることも確認した。

続いて17プロンプト全体・raw logits（top-20 + true_logit）レベルで
B=1 vs B=11、B=1 vs B=16を検証：

| 比較 | 結果 |
|---|---|
| B=1 vs B=11（17プロンプト、全1283位置） | **1283/1283 exact** |
| B=1 vs B=16（17プロンプト、全1283位置） | **1283/1283 exact** |

**誤差源④は完全に解決した。** 13.3で「未達」としていたB≥11の残差は、
「グリッド絶対値の統一」という複雑な対応（dummy query paddingなど）を
必要とせず、単に`GGML_FA_FORCE_SPLIT_S`に正しい値（このモデル/GPU構成
では8、`ntiles_KV`と一致する値）を渡すだけで解決した。**これにより、
Part IIで確立したbit-exact構成（FA ncols1固定 + MMVQ family固定 +
nwarps4 chunking + stream-k split-s固定）は、少なくともB=1〜16の全域で
完全なbatch invarianceを達成することが実証された**（従来はB≤10まで）。

### 29.4 一般化に関する注記【訂正版】

初版では「`ntiles_KV`はKV長・KVヘッド構成から決まる」と書いたが、これは
不正確だった。現行実装（`ggml/src/ggml-cuda/fattn-common.cuh`）に厳密に
即すと：

```cpp
// :1091
const int ntiles_dst = ntiles_x * ntiles_z_gqa * K->ne[2] * Q->ne[3];
// :1119
const int ntiles_KV  = (K->ne[1] + nbatch_fa - 1) / nbatch_fa;
```

`ntiles_KV = ceil(K->ne[1] / nbatch_fa)` であり、**KV長（`K->ne[1]`、
コンテキスト長）と`nbatch_fa`（FAカーネルのタイルサイズ。specialization/
GPUアーキテクチャ等で決まる定数で、B・KVヘッド数とは無関係）だけ**で
決まる。KVヘッド数（`K->ne[2]`）は`ntiles_KV`ではなく`ntiles_dst`側に
入っている。「KV長・KVヘッド構成から決まる」という初版の記述は、
KVヘッド数を誤って`ntiles_KV`に含めていた点で不正確だった。

したがって一般化する際は、`s`という比率パラメータを経由して「対象構成の
`ntiles_KV`と一致する`s`を選ぶ」という手順を踏むよりも、**`blocks_num.x
= ntiles_KV * ntiles_dst`（= `total_work`そのもの）を直接指定する**方が
本質的である。これはoccupancy最適化による分割・丸めを完全に無効化し
（1 KV-tile = 1 CUDA blockという最も単純な1:1割り当てに固定し）、
`s`の値が`ntiles_KV`と一致しているかどうかを確認・同期させる手間自体を
なくす。実運用でこの固定を導入する場合は、`GGML_FA_FORCE_SPLIT_S=<定数>`
のような決め打ちではなく、コード側で`blocks_num.x = ntiles_KV *
ntiles_dst`を直接計算して常に使う実装にするのが正しい一般化である。

**この本質を一言で抽象化すると**：

> stock CUDA FAはoccupancy効率のためにgrid sizeをB依存で変更し、その結果
> stream-kのreduction topologyが変化していた。full logical grid
> （`blocks_num.x = ntiles_KV * ntiles_dst`）を維持するとこのB依存性が
> 消え、stock baselineの演算順序を保存できる。

`s=8`という具体的な値そのものはこの一般則の**特殊解**（このモデル/GPU
構成でたまたま`ntiles_KV=8`だった場合の`s=ntiles_KV`）に過ぎず、本質は
マジックナンバーではなく「occupancy最適化によるgrid repartitionを発生
させず、full logical gridをそのままlaunchすること」にある。

### 29.5 一般化した数式証明：stream-k partition由来のB依存性が、なぜ任意の固定sで消えるのか

**スコープの明示**: 本節が証明するのは、あくまで**FlashAttentionの
stream-kグリッドサイジング（誤差源④）に起因するB依存性**が、固定sで
消えることである。「固定sを使えばモデル出力全体がbatch invariantになる」
という意味では**ない**。モデル出力全体でB間batch invarianceを得るには、
Part IIで特定した他の3層——① MMVQ↔MMQファミリー切替、② FlashAttentionの
ncols1 specialization、③ MMVQ内部のnwarps切替——も合わせて固定する必要が
ある（14章の一覧参照）。29章はあくまで④単体の解決を扱っている。

13.3.1節の再解析結果（s=6でもB=10/11/13が相互に完全bit-exactだった）を
一般的に説明する。

`GGML_FA_FORCE_SPLIT_S=s`を設定すると`blocks_num.x = s * ntiles_dst`と
なり、これは常に`ntiles_dst`（=出力タイル数、Bに比例）の**厳密な整数倍**
になるよう構成されている。したがって各出力タイルt（0 ≤ t < ntiles_dst）に
割り当てられるブロックは常にちょうどs個、連続するブロック番号
`blockIdx.x = s·t, s·t+1, ..., s·t+(s-1)` になる（タイル間で端数が出ない）。

このときタイルt内のi番目ブロック（i = 0..s-1）が担当するグローバルな
`kbc`（9.1節参照。`kbc = floor(blockIdx.x · total_work / gridDim.x)`、
`total_work = ntiles_KV · ntiles_dst`）は：

```
kbc(t, i) = floor((s·t + i) · ntiles_KV · ntiles_dst / (s · ntiles_dst))
          = floor((s·t + i) · ntiles_KV / s)
          = t · ntiles_KV + floor(i · ntiles_KV / s)      ∵ t·ntiles_KV は整数なので floor の外に出せる
```

**タイル内の相対的な分割境界 `floor(i · ntiles_KV / s)`（i = 0..s-1）は、
タイル番号tにも`ntiles_dst`（＝B）にも一切依存しない。** つまりBが変わって
`ntiles_dst`（タイル総数）が変わっても、個々の出力タイルが受け取る
KV分割パターン自体は完全に同一になる。これが「固定sであれば、Bをまたいでも
相互にbit-exactになる」ことの一般証明であり、29.1節で示した「`kbc`の式に
`ntiles_dst`が現れない」という結果を一歩進め、「タイル単位の構造そのものが
Bによらず不変であること」まで示している。

s=8=ntiles_KVの場合、`floor(i·8/8) = i`（i=0..7）となり、各タイルはちょうど
8個のブロックにそれぞれ1つのkbが1:1・重複なしで割り当てられる、最も単純な
（＝B≤10の自然なstock baselineと一致する）ケースになる。s=6の場合は
`floor(i·8/6) = [0,1,2,4,5,6]`（i=0..5、8個のkbが不均等に6ブロックへ、
2箇所だけ2個ずつ）という分割になるが、この不均等パターン自体がどのタイルでも
同一に繰り返されるため、依然として全タイル間・全B間で一貫している——
13.3.1節の実測（max_diff=0.0）はこの証明と正確に整合する。

**結論**: 「B間で相互にbit-exact」は任意の固定sで成り立つ、より基本的な
構造的性質である。一方「B≤10のstock baseline（B=1を含む）と一致する」
という性質は`s=ntiles_KV`という特定の値でのみ成り立つ、より強い条件で
ある。29章がs=8で達成したのは後者（baseline適合）であり、13.3のs=6実験は
（再解析の結果）実は前者（相互適合）を達成していたが後者ではなかった、
という位置づけが正確な整理になる。

## 30. 本体PR向けの実装：per-context opt-in化と、そこで見つかった第5の誤差源

29章までで確立したbit-exact構成を、本体（ggml-org/llama.cpp）へのPRとして
出せる最小差分に絞り込む過程で、新たに1件のバグを発見・修正し、もう1件を
未解決のまま持ち越した。

### 30.1 設計：`GGML_CUDA_BATCH_INVARIANT`環境変数からper-context APIへ

最初の実装は既存の個別デバッグ環境変数（`GGML_FORCE_FA_NCOLS1`,
`GGML_MMVQ_FORCE_NWARPS4`, `GGML_MMVQ_MAX_BATCH`, `GGML_FA_FORCE_SPLIT_S`）を
統合した単一の`GGML_CUDA_BATCH_INVARIANT`環境変数で①②③④全てを一括制御する
形にした。しかしこれはプロセス全体に効くグローバルフラグであり、有効化すると
**prefill（プロンプト処理の一括バッチ）まで巻き込んで**遅くなってしまう
（本来bit-exactにしたいのはMTP検証decodeだけで、prefillは元の効率的な
ルートのままでよい）。

そこで`llama_set_abort_callback`/`llama_set_n_threads`と同型の設計に変更：

- `ggml_backend_cuda_context`に`bool batch_invariant`フィールドを追加
- `ggml_backend_set_batch_invariant(backend, bool)`を`ggml_backend_reg_get_proc_address()`
  経由のバックエンド固有関数として公開（`ggml-backend.h`に型定義を追加するのみ、
  vtable本体は変更しない、既存の`get_proc_address`拡張機構を利用）
- `llama_set_batch_invariant(llama_context*, bool)`を`llama.h`の公開APIとして追加
- `tools/server/server-context.cpp`の`decode()`が、`server_batch::token::is_prompt`
  （既存のプロンプト/生成判別フィールド）を見て、**バッチ内の全トークンが
  non-promptの場合だけ**`llama_set_batch_invariant(ctx_tgt, true)`で挟む
- サーバー側にも`--spec-batch-invariant`（デフォルトOFF）フラグを追加し、
  ユーザーが明示的に有効化しない限り既存の（bit-exactでない、しかし速い）
  挙動のまま動く設計にした

これにより「prefillは元のルート、MTP検証decodeだけbit-exactルート」を、
環境変数なしで実現した。マルチスロット時に同一物理バッチにprefillトークンと
生成トークンが混在するケースでは、安全側に倒して（`is_prompt`が1つでも
trueなら）invariant化しない設計にしている。

### 30.2 発見：誤差源④に第5の穴があった（`use_stream_k`判定自体のB依存性）

上記のper-context化を検証する過程で、B=1とB=9で約1000トークンの
teacher-forcingを行ったところ、**position 63から乖離する**ことを発見した
（29章までの検証はいずれもB≤10・短い文脈のみで、1000トークン級の長い
teacher-forcingは未実施だった）。

一時的なグリッドサイジングログ（`launch_fattn`内に`ntiles_KV`,
`ntiles_dst`, `use_stream_k`, `blocks_num.x`を出力）を仕込んで確認したところ、
**B=9側で同一の`ntiles_dst`（=24）に対して`use_stream_k`が0と1の両方の値を
取っていた**ことが判明した：

```
(DKQ=256, ntiles_KV=8, ntiles_dst=24, use_stream_k=0, blocks_num.x=24)  2394件
(DKQ=256, ntiles_KV=8, ntiles_dst=24, use_stream_k=1, blocks_num.x=192) 2646件
```

29章までの修正（`GGML_FA_FORCE_SPLIT_S`ないし`blocks_num.x = ntiles_KV *
ntiles_dst`）は、いずれも`if (use_stream_k) { ... }`の**内側**でしか
`blocks_num.x`を固定していなかった。`use_stream_k`という**判定そのもの**
（stream-k分割方式を使うか、1タイル1ブロックの分割なし方式を使うかという
選択）は、Ada Lovelace未満・AMD wmma非対応のGPUでは
`tiles_efficiency_percent`（`ntiles_dst`に依存）だけで決まっており、これは
一切固定していなかった。B=1のbaselineは`ntiles_dst`が常に小さい
（sliding層で8、full_attention層で2）ため`use_stream_k`は常にtrueだが、
B=9のように`ntiles_dst`が大きくなるバッチでは、SM occupancy計算の結果次第で
`use_stream_k`がfalseになることがあり、その場合は「1タイル1ブロックで
KV全域を単一ブロック内ループで処理する」という、stream-k分割+fixup合成とは
**全く異なる縮約順序**のコードパスに落ちる。同一`ntiles_dst`でも
`use_stream_k`が0と1の両方観測されたのは、`tiles_efficiency_percent`の
計算に使う`max_blocks_per_sm`（`cudaOccupancyMaxActiveBlocksPerMultiprocessor`
の結果）が、同じ`ntiles_dst`を生成する**異なる(ncols1, ncols2)特殊化**間で
異なるため（占有率はコンパイル済みカーネルごとのレジスタ/シェアードメモリ
使用量に依存する）と推測される。

**修正**：`use_stream_k`自体も`ggml_cuda_batch_invariant(ctx)`でtrueに
固定した（`fattn-common.cuh`）。これにより誤差源④の修正が完全になり、
B=1〜16・約1000トークンのteacher-forcingでraw logits・PPLとも完全一致を
確認した（修正前はposition 63以降1022中959ポジションが乖離していた）。

### 30.3 未解決：実サーバーMTP + thinking + 長文生成では依然として乖離する

30.1・30.2の修正を適用した状態で、実際の`llama-server`（`--spec-type
draft-mtp --spec-draft-n-max 8 --spec-batch-invariant`）を使い、Gemma-4の
thinkingモードを有効にして1024トークン生成する実験を行ったところ、
**MTP on/offの生成結果が依然として分岐する**ことを確認した（thinking
オフ・短い生成では完全一致することは確認済み）。

FlashAttention側（`launch_fattn`のグリッドサイジング）にログを仕込んで
確認したところ、**実MTPセッションでは`use_stream_k`が常に1、
`blocks_num.x`も常に`ntiles_KV * ntiles_dst`どおりで完全に一貫していた**
（30.2の修正は正しく機能している）。

一方、MMVQディスパッチ側（`ggml_cuda_mul_mat`の`use_mmvq`分岐）にログを
仕込んだところ、ターゲットモデルの重み型（Q4_K, Q6_K）に対して、
**`ne11`（検証バッチサイズ）が期待される最大ドラフト長+1（この実験では9）
以外の値（1, 2, 4, 8, 12等）を取り、かつ`batch_invariant=0`のまま処理
されている呼び出し**が多数存在することを発見した。`decode()`の
`is_prompt`ベースの判定は理論上「非promptトークンのみのバッチなら必ず
invariant化する」はずであり、これはMTPのparent/child slot機構
（`server-context.cpp`に存在する`is_child`/`SLOT_STATE_DONE_PROMPT`等の
先読み・木構造探索用の補助スロット機構、詳細未追跡）に由来する**別の
`llama_decode()`呼び出し経路**が、`decode()`の`is_prompt`集計を経由していない
か、あるいは経由していても何らかの理由でpromptトークン扱いになっている
可能性が高い。原因の完全特定（child slotが積む各トークンの`is_prompt`
フラグの実際の値を追跡する必要がある）はまだ行っていない。

**現状のまとめ**：
- 短い生成（∼200トークン）・非thinkingでは、実MTPサーバーでbit-exact
  であることを確認済み（PR側のコミット履歴参照）。
- 長い生成（1024トークン）・thinkingモードでは、30.2の修正後もなお
  乖離が残る。原因はMMVQ側でparent/child slot関連の呼び出しが
  `is_prompt`ゲートを経由していないことに絞り込んだが、根本原因の
  特定と修正は次回以降の課題。
