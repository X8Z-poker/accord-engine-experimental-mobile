# モバイル最適化仕様書（`accord-engine-experimental-mobile`）

> Language: [English](MOBILE_TUNING_SPEC.md) | **日本語**

このドキュメントは Accord `ACRD 0.6.0`（C-ABI v4）向けの MIT ライセンス実験フォーク `accord-engine-experimental-mobile`（[`ggml-org/llama.cpp`](https://github.com/ggml-org/llama.cpp) 派生）について、作成理由、カーネル変更範囲、実行条件、および実測結果をまとめたものです。

---

## 1. このリポジトリが存在する理由

### 1.1 Adreno 825（Snapdragon 8s Gen 4）実機における既知の制約

Snapdragon 8s Gen 4（`SM8735`）と Adreno 825 を搭載する実機（Nothing Phone (3) 16 GB Android 17 および POCO F7 12 GB Android 16）で検証したところ、標準構成のままでは次の 2 つの問題がありました。

**Adreno Gen 8 の Android ビルドで Vulkan を既定無効にしている理由**

- Android NDK r30 に同梱される `glslc` は `shaderc v2022.3` と古く、`GL_EXT_integer_dot_product`（`dp4a`）、`GL_EXT_bfloat16`、`GL_KHR_cooperative_matrix` がビルド時に無効になります。
- 新しい `shaderc v2026.6` と `Vulkan-Hpp v1.4.335` でビルドしても、Adreno Gen 8 のプロプライエタリ Vulkan ドライバ（`vulkan.adreno.so`、`libllvm-qgl.so`）には上流 `llama.cpp` で報告済みの致命的な不具合が 2 つあります。
  - `VK_KHR_cooperative_matrix` 経路でシェーダコンパイラのクラッシュや未対応エラーが発生します（上流 Issue `#29952`）。
  - cooperative matrix を無効にしても、`q4_0`、`q8_0`、`q4_K`、`q5_K`、`iq4_xs`、`mxfp4` の量子化 `MUL_MAT` が `n >= 2` で誤差 `1.0`〜`9.5` の誤計算を起こし（Issue `#30654`）、オフロード時に GPU フォルトに至ります（Issue `#30649`）。
- 製品版 Android ファームウェアではこの GPU フォルトが `kgsl-3d` と GMU の監視にかかり、初回の Prefill 実行（Nothing Phone (3) では 39 トークン）で端末全体が再起動します。
- Accord の `backend = "auto"` は `vulkan` を `opencl` や `cpu` より優先するため、Android の標準配布バイナリでは Vulkan を外し、ARM CPU（KleidiAI）を既定にしています。

**上流 `ggml-opencl` だけでは Adreno 825 で不足だった点**

- `get_adreno_gpu_gen()` の `A8X` 判定に `"825"` が含まれていませんでした。
- `cvt.cl` の `*_trans4_ns` 転置カーネルで `ushort8` や `uint4` を `uchar*` でエイリアスしており、重み変換が破損していました。
- Qualcomm OpenCL コンパイラ（`E031.47`）が `Q4_K` と `Q5_K` の `get_scale_min_k4` にある即値ビットマスクとシフトを誤コンパイルし、誤差 `0.73`〜`0.95` の破損や `NaN` を出していました。
- `Q8_0` の `GET_ROWS` が未実装だったため、Full Attention 層（QSA インデクサ KV キャッシュ）ごとに CPU フォールバックが 2 回発生し、4 層で 3 分割、11 層で 7 分割になっていました。
- `X2E` 限定の条件分岐により、5 トークン投機検証向けの小バッチ MoE GEMV、DP4A Prefill、長文 FlashAttention 高速経路が `A8X` では有効になっていませんでした。

### 1.2 `accord-engine-llamacpp` から分離した理由

Accord では役割の異なる 2 つの MIT 版 `llama.cpp` プラグインを分けています。

- `accord-engine-llamacpp` は、上流追従を軽く保つために `ggml/` を完全に無改造（0 差分）に保ちます。
- `accord-engine-experimental-mobile` は、`tools/accord-worker/` の `ACRD 0.6.0`（C-ABI v4）実装を共通に保ちつつ、モバイル DSP と UMA 向けの変更を `ggml/src/ggml-hexagon/` に隔離します。これにより、標準プラグインの更新やリベースにモバイル固有の衝突を持ち込まずに済みます。

### 1.3 ベストエフォート枠と終了方針

このリポジトリはモバイル向けの実験および検証用フォークであり、長期的な保守保証はありません。上流の `ggml-org/llama.cpp` やモバイル専用の `ACRD` エンジンが同等以上の速度と安定性に到達した時点で、このフォークの役割は完了します。その段階では標準の `accord-engine-llamacpp` プラグインへ移行できます。

---

## 2. 上流 `llama.cpp` からのカーネル変更範囲

### 2.0 現在のベース（`5dbb1917`）：`ggml-hexagon` の限定修正とネイティブ `IQ4_XS`

上流 `ggml-org/llama.cpp` の `5dbb1917`（`#34280` による Hexagon ネイティブ `IQ4_XS` 対応および INT8 `HMX_W8A8` 対応を含む）へ同期した際、過去の Adreno 825 OpenCL 向け 32 ファイル実験は上流互換のため差し戻し、`ggml/src/ggml-opencl/` は上流 `5dbb1917` と差分ゼロの状態にしています。

現在 `main` 上の `ggml/` 変更はすべて `ggml/src/ggml-hexagon/` 配下の 7 ファイルに閉じています。

1. Hexagon `v73` 向け FP16 HMX 実行時プローブ（`htp/main.c`、`htp/htp-ops.h`、`htp/htp-ctx.h`、`htp-common.h`、`ggml-hexagon.cpp`、`htp-kparams.cpp`）
   - Snapdragon 8s Gen 4（`SM8735`）などの一部 `v73` SoC は INT8 HMX（`HMX_W8A8`）のみを搭載し FP16 HMX 経路を持たないため、`HMX_F16` 行列積がゼロ出力になります。
   - セッション起動時に 1 タイル（`32x32` 要素の `sum(k=0..31, 1.0 * 1.0) = 32.0` / `0x5000`）を実測し、FP16 HMX が非対応の端末では FP16 HMX 系演算を自動的に HVX へ振り分けつつ、量子化行列積の INT8 `HMX_W8A8` は有効のまま維持します。
2. タイル化済み `F32`/`BF16` 重みの HMX 振り分け修正（`htp/matmul-hmx-f16.c`）
   - `hmx_f16_get_dequant_worker_fn()` でタイル化済み `HTP_TYPE_F32` / `HTP_TYPE_BF16` に `NULL` を返し、FP16 HMX 搭載チップでの不要な再量子化を防ぎます。
3. `fastrpc_mmap` 失敗時の安全なエラー返却（`ggml-hexagon.cpp`、上流 PR `#34583`）
   - `ggml_backend_hexagon_graph_compute()` でバッファマッピング例外を捕捉し、`GGML_STATUS_FAILED` を返して安全に復帰します。

**オンロード `--hexagon-transcode`（`off|low-bloat|lossless|approx`、環境変数 `ACCORD_HEXAGON_TRANSCODE`）**

- 上流 `5dbb1917` で `IQ4_XS` がネイティブ対応（全 `19` 形式）になったため、全モードで `IQ4_XS` は変換なしのネイティブ実行を維持し、旧 `IQ4_XS -> IQ4_NL` 変換経路は削除しました。
- `off` / `low-bloat`: ネイティブ `19` 形式、変換 `0` 形式です（`IQ4_XS` はネイティブ維持。`low-bloat` は後方 CLI 互換のため残しており、膨張率 `1.15x` 以下のみを許可します）。
- 未対応 IQ 形式は `lossless`（`IQ3_S -> Q4_K`, `IQ3_XXS -> Q6_K`、計 `21` 形式）および `approx`（`IQ3_S -> Q4_K`, `IQ3_XXS -> Q4_K`, `IQ2_S -> Q6_K`、計 `22` 形式）で変換実行でき、`--cache-dir` には変換前のワイヤ形式を保存します。

### 2.1 過去の Adreno 825（`A8X`）OpenCL 最適化（差し戻し済み）

旧ベース `a97b379` 上の OpenCL 32 ファイル変更は上流互換のため差し戻し済み（現行 `main` の `ggml/src/ggml-opencl/` は上流差分なし）であり、参考記録として内容を以下にまとめます。

#### 第 1 段階：正確性の修正と 1 分割化

- `cl-common.h` の `A8X` 判定に `"825"` を追加しました。
- `cvt.cl` の `*_trans4_ns` からベクタ型と `uchar*` のポインタエイリアスを取り除きました。
- `E031.47` コンパイラによる `get_scale_min_k4` 誤コンパイルを避けるため、`mask_d6`、`mask_d4`、`mask_hi2` をカーネル引数として実行時に渡す形へ改めました。
- 小バッチ MoE GEMV（`use_adreno_moe_gemv_small_batch`）を `(X2E || A8X) && n_tokens <= 8` へ広げ、5 トークン投機検証窓が 32 列パディングの Prefill GEMM へ落ちないようにしました。
- `Q8_0` の `GET_ROWS`（AoS と SoA の両対応）を追加して CPU フォールバックをなくし、グラフ分割数を 4 層で `3 -> 1`、11 層で `7 -> 1` へ減らしました。
- `kernel_gemv_noshuffle_q8_0_f32_mc` を 8 列化し（`A8X` かつ `ne01 <= 4096 || ne00 <= 512`）、`k_floor_256`、`f32_mc`、`Q4_K` MoE `wimg` を `A8X` で有効にしました。
- 実機の `test-backend-ops -b GPUOpenCL` で、`GET_ROWS 48/48`、`MUL_MAT 2583/2583`、`MUL_MAT_ID 907/907`、`FLASH_ATTN_EXT 3142/3142`、`GATED_DELTA_NET` が全件通過しました。

#### 第 2 段階：DP4A Prefill、FlashAttention、Qualcomm ヒント

- MoE（`Q8_0`、`Q4_K`、`Q5_K`、`Q6_K`、`MXFP4`）と Dense（`Q8_0`、`Q4_K`、`Q5_K`、`Q4_0`、`IQ4_NL`）の DP4A Prefill を `A8X` で有効にしました。
- `Q8_0` MoE の切り替え閾値は実測に基づき `ne12 >= 33` に設定しました（`n <= 32` では GEMV が速く、`n >= 64` では DP4A GEMM が `1.37` 倍〜`6.14` 倍高速です）。
- `FA_C8`、`FA_CL_C=16`、`Q5_K_MC3`、`Q8_0` 重みの `q_img` キャッシュを `A8X` へ開放しました。
- Android でドライバが対応している場合、`cl_qcom_perf_hint`（`CL_PERF_HINT_HIGH_QCOM`）と `cl_qcom_priority_hint`（`CL_PRIORITY_HINT_HIGH_QCOM`）を既定で有効にしました（`GGML_OPENCL_QCOM_PERF_HINT=0` で無効化できます）。
- POCO F7（Adreno 825）単体ベンチで、MoE Prefill `2.85`〜`6.01` 倍（`MXFP4 997 GFLOPS`）、Dense Prefill `1.18`〜`1.92` 倍（`Q8_0 1.77 TFLOPS`）、`DK=128 GQA=8` 32k FlashAttention `4.0` 倍（`80.3 -> 20.3 ms`）、精度 `4,703/4,703 PASS` を確認しました。

#### 第 3 段階：長文脈 KV、スパース最適化、省メモリ化

- `Q8_0` KV 向けの `decompose_dispatch`（`kernel_fa_q8_rows_q8_0` と `flash_attn_v_transpose_q8_from_q8_0` から `kq_p8` と `kq_int8` を再利用）を追加し、`kv=32k nb=256 Q8_0` を `2,241.3 ms` から `275.4 ms`（`8.14` 倍）、さらにベクトル化 AoS 復元込みで `214.9 ms`（`639.7 GFLOPS`、`10.43` 倍）へ短縮しました。
- `DK=256 Q8_0 vec_mq_split`（`GQA` が `4, 8, 12, 16`、`nb = 1..8`、一様 `-INF` マスクスキップ付き）を追加し、`nb = 1` で `5.66` 倍（全計算）と `24.11` 倍（マスク時）、`nb = 5` で `4.47` 倍（`374.8 -> 83.9 ms`）を達成しました。
- `F16` `kqv_direct` の 32 列タイリングと `nb = 1..8` の `mq_decode` を追加し、`F16` の `nb = 2, 5, 8` を `5.54` 倍、`2.28` 倍、`1.43` 倍（`35.4`, `88.2`, `140.8 ms`）へ高速化しました。
- 未使用だった `379.1 MiB` の事前確保スクラッチ（`prealloc_{quant,scales}_trans` と即時確保の `prealloc_act_trans`）を削除して `MemAvailable` 消費を `557.0 MiB` から `177.9 MiB` へ減らしました。あわせて `Q8_0` split-K の `q_img` 解放後参照を修正し、重み画像キャッシュ（`Q4_0`, `Q4_K`, `Q5_K`, `Q6_K`）の拡大と、解放付き活性化 `SubBuffer` / `ImagePool` を導入しました（`1,601/1,601 PASS`）。
- `mul_mm_q8_kq_p8`、`mul_mm_q8_kq_p8_dk512`、`mul_mm_f16_f32_kq_p8`、`mul_mm_q8_f32_kqv`、`flash_attn_pv_direct` に QSA スパースタイルの早期スキップを追加しました。また、`lightning_indexer`（`n_heads = 4`）のバリアなし Qualcomm サブグループシャッフル経路と、`nt <= 8` 向け GDN `tgpp = 0` を追加しました（`731/731 PASS`）。

### 2.2 棄却した実験（実測で不採用）

同じ検証を繰り返さないよう、実機計測で悪化や障害が確認された案を記録します。

| 検証項目 | 実機での結果 | 判断 |
|---|---|---|
| Adreno 825 での `Q6_K_MC3` | 既存 `Q6_K` カーネルより `2.35` 倍低速 | 棄却 |
| Adreno 825 での `mq_decode_x2e` | Decode が `-17.2%` 悪化 | 棄却 |
| Adreno Gen 8 プロプライエタリ Vulkan（`ggml-vulkan`） | `n >= 2` の量子化 `MUL_MAT` 破損（`#30654`）、初回 Prefill で GPU フォルトと端末再起動（`#29952`, `#30649`） | Android では既定無効 |
| `cvt.cl` と `E031.47` 未修正での `"825"` `A8X` 有効化 | 誤差 `0.73`〜`0.95`、`NaN` と文字化けが発生 | 棄却（旧実験ビルドで修正） |
| 8 コア Snapdragon 8s Gen 4 での `cpu_cores = "8"` 指定 | `ggml-cpu` のバリア待機が `adbd` を圧迫し、USB 通信で `200`〜`1,416 ms` の遅延スパイクが発生 | OS と I/O 用に 2 コア残す `6` スレッドを使用 |
| Snapdragon 8s Gen 4 Android での `-march=armv9-a` 直接指定 | Android 17 ユーザー空間で SVE / SVE2 が非露出のため `SIGILL` の危険がある | `armv8.6-a+dotprod+fp16+i8mm+bf16` と KleidiAI を使用 |
| モバイル CPU の Tail ステージで内蔵 `MTP` を有効化 | `--no-draft`（`11.54`〜`11.92 tok/s`）から `5.62`〜`8.73 tok/s` へ低下 | CPU Tail は `--no-draft` にするか、スマホを中間段に置いて Tail の GPU 側で MTP を実行 |

---

## 3. 統一 `ACRD 0.6.0`（C-ABI v4）のロールとバックエンド選択

### 3.1 単一バイナリでの全ロール同居

`accord-engine-experimental-mobile` は `accord-wire-c` C-ABI v4（`ACRD_CABI_VERSION = 4`、9 シンボル）をリンクし、単一バイナリで `"roles": ["head", "stage", "tail", "expert"]` を提供します。

- Stage 系ロール（`head`, `stage`, `tail`）: `acrd_serve_stage_tcp` で層分割推論を実行します。`--virtual-slice`、ターン単位の KV と再帰状態の保存復元、`StageOutputStep`、Tail での投機デコード（`mtp`, `dflash2`, `draft`）に対応します。
- Expert ロール（`--accord-expert-worker`）: `acrd_serve_expert_tcp` で横割りエキスパート分散（EP）を実行します（既定 `--listen 0.0.0.0:30552`）。空でない層ごとに 1 つの連続 3D スラブ（`gate_3d`, `up_3d`, `down_3d`）を確保し、4 ノードの `ggml_mul_mat_id` グラフ（`SiLU_NoGate` は 3 ノード）で評価します。`-1` 番兵を使わず、1 グラフあたり最大 `1,536` ペアへ分割実行します。活性化は `SwiGLU`、`GeGLU`、`ReGLU`（`RELU2`）、`SiLU_NoGate` に対応します（`RELU2` / `ACRD_EXPERT_ACT_RELU2` は単項の `relu(x)^2` ではなく、`gate` を乗じる `ReGLU`（`relu(gate) * up`）を計算します）。

### 3.2 CPU と OpenCL の実務的な使い分け

> **履歴に関する注記**: 以下の Adreno 825 OpenCL の数値および OpenCL 専用最適化は過去の OpenCL 実験（上流互換のため差し戻し済み）時点の記録であり、現行 `main` の注力対象は Hexagon `v73` + CPU です。

実機計測の結果、モバイル端末では用途によって CPU と OpenCL の得意分野がはっきり分かれます。

| バックエンド | 対応 EP 量子化形式 | 向いている用途（実測） | 制約 |
|---|---|---|---|
| **CPU**（ARMv8.6-A、KleidiAI） | `27` 形式（`iq4_xs` を含む） | **EP の Decode** に最適です（6 スレッド、2 ペアで `0.076`〜`0.210 ms/層`）。Pixel（Tensor）、MediaTek（Mali）、Qualcomm の全端末で共通動作します。 | 大きな Prefill バッチや多層で長文脈の Stage 常駐では Adreno GPU に劣ります。 |
| **OpenCL**（Adreno 825） | `12` 形式（`iq4_xs` 非対応） | **Stage の GPU 常駐**（長文脈 3 段パイプラインで `VmRSS` 約 `140`〜`260 MiB`）と **EP の Prefill**（`q4_K` で `30.59`〜`46.09 ms/層`）に向いています。 | EP Decode では OpenCL と KGSL の投入オーバーヘッドが約 `0.5`〜`1.3 ms/層` かかります。Qualcomm の `libOpenCL.so` が必要です。 |

### 3.3 過去の OpenCL `whole_slab` 制約

> **履歴に関する注記**: 以下の Adreno 825 OpenCL 固有の挙動および専用最適化は過去の OpenCL 実験（上流互換のため差し戻し済み）時点の記録であり、現行 `main` の注力対象は Hexagon `v73` + CPU です。

OpenCL の SoA 量子化（`GGML_OPENCL_SOA_Q`）では、重み転送時に 3D テンソル全体を再配置するため、エキスパート単位の部分上書きができません。

- Expert ワーカーは層ごとにホスト側の一時バッファへエキスパートを集め、層の全エキスパートが揃った時点（または `FINAL` 受信時）で `ggml_backend_tensor_set` を 1 回だけ実行します。転送完了後、ホスト側一時バッファは即座に解放します。
- 層の要求エキスパートがすべて転送済みスラブに載っている場合のみ、`KEEP_EXISTING` による 0 バイト再利用が成立します。部分変更がある層は新規スラブへ確保し直します。
- 4 ノードグラフ内で Adreno MoE ルータ並び替えを動かすため、OpenCL スラブには `"ffn_*_exps_as"` の名前とストライド付き 2D `ids` ビュー（`capacity * sizeof(int32_t)`）を使います。
- OpenCL 部分復元の上限: OpenCL `whole_slab` バックエンドでの部分キャッシュ復元時は、同時に保持するホスト一時バッファを `1` 層かつ `256 MiB` 以内に制限し、RSS の倍増を防ぎます。

### 3.4 任意のローカルディスクキャッシュ（`.efx`）

`--accord-expert-worker` には、CPU や Hexagon などの各バックエンドで使える任意のローカルストレージキャッシュ機能（`--cache-dir <dir>`, `--cache-max-gib <F>`）があります。

- 既定ゼロディスク: `--cache-dir` を指定しない限り `.efx` キャッシュの読み書きを行いません。フラッシュ摩耗を避けられます。
- 保存形式と検証: エキスパートごとに `.efx` ファイルを保存します。先頭に 88 バイトの `ACRDEF01` ヘッダを持ち、形状や量子化形式と 64 ビット高速チェックサムを検証します。書き込みは一時ファイルから原子的リネームで行います。
- 容量上限と破損復旧: `--cache-max-gib` を超えた場合は別モデルの古いファイルから優先して削除します。破損や途中切れを検知すると該当ファイルを自動削除し、ホストから再送させて復旧します。

---

## 4. Android ビルドと非特権 APK の実行要件

### 4.1 クロスビルド要件

- ツールチェーン: Android NDK r30（`ANDROID_ABI=arm64-v8a`、`ANDROID_PLATFORM=android-28`）。
- 16 KB ページ境界アラインメント: `accord`、`accord-wire-c`、`accord-engine-experimental-mobile` のすべてに `-Wl,-z,max-page-size=16384` を指定し、ELF の `LOAD` セグメントを `0x4000` 境界へ揃えます（Android 15 以降の 16 KB ページ環境で必須です）。
- 現行 Hexagon・CPU 向け CMake 設定: `-DLLAMA_BUILD_ACCORD_WORKER=ON`、`-DGGML_HEXAGON=ON`、`-DHEXAGON_SDK_ROOT=<path>`、`-DGGML_CPU_ARM_ARCH="armv8.6-a+dotprod+fp16+i8mm+bf16"`、`-DGGML_CPU_KLEIDIAI=ON` を指定し（Android ユーザー空間に SVE がないため `-march=armv9-a` は指定しない。Adreno Gen 8 では Vulkan を無効のまま維持）、`-DACCORD_WIRE_C_INCLUDE_DIR` と `-DACCORD_WIRE_C_LIB` を渡して C-ABI v4 の静的ライブラリ `libaccord_wire_c.a` をリンクします。完全な CMake コマンドは [ACCORD_PLUGIN_README.ja.md](ACCORD_PLUGIN_README.ja.md) §6 を参照してください。
- 旧 OpenCL 実験（任意・差し戻し済み）: 過去の差し戻し済み OpenCL バックエンドをビルドする場合のみ、`opencl-android` のヘッダとスタブ `libOpenCL.so` を参照して `-DGGML_OPENCL=ON` を指定します。

### 4.2 非特権 Android APK サンドボックスでの実行ルール

root 権限や `adb shell` を使わず通常 APK として動かす際は、次の 4 点が必要です。

1. 共有ライブラリ探索順序: `LD_LIBRARY_PATH=/system/lib64:/vendor/lib64` とし、**必ず `/system/lib64` を `/vendor/lib64` より前**に置きます。`/vendor/lib64` を先にすると Android 17（APEX Bionic）で `liblog.so` やベンダー版 `libc++.so` のシンボル衝突が起きます。`/system/lib64` を先頭にすることで、システムライブラリを正しく解決しつつ `/vendor/lib64/libOpenCL.so` も読み込めます。
2. 非 FUSE の書き込み可能な OpenCL キャッシュ領域: コンパイル済み `.clbin` は FUSE 越しの `/sdcard` ではなく、アプリ専用領域に置きます。Android アプリは `ACCORD_HOME=<app-files>/accord` と `GGML_OPENCL_KERNEL_CACHE_DIR=<app-files>/accord/cl-cache` を設定し、ワーカー起動時に `GGML_OPENCL_KERNEL_CACHE_DIR` が未設定なら自動で `<ACCORD_HOME>/cl-cache` を設定するため、`ggml-opencl` が安全に `.clbin` を保存できます。
3. マニフェストの任意ネイティブライブラリ宣言: OpenCL を持たない端末でもインストールと CPU 動作ができるよう、`AndroidManifest.xml` の `<application>` 内に次を記述します。

```xml
<uses-native-library
    android:name="libOpenCL.so"
    android:required="false" />
```

4. モバイルアプリ本体の配置先: Android アプリ（`Accord/mobile/android/`）と iOS アプリ（`Accord/mobile/ios/`）のシェルは本体 `Accord` リポジトリにあります。どちらもエンジン中立で、ビルド時にこのエンジンのバイナリまたは静的ライブラリを組み込みます。

---

## 5. 実測ベンチマークまとめ

以下の数値はすべて実機で計測した値です。各表にハードウェア、モデル、通信経路、実行条件を併記します。

### 5.1 64k Stage パイプライン フルスイート（Adreno 825 OpenCL + Windows CUDA）

> **履歴に関する注記**: 本節の Adreno 825 OpenCL の数値および専用最適化は過去の OpenCL 実験（上流互換のため差し戻し済み）時点の記録であり、現行 `main` の注力対象は Hexagon `v73` + CPU です。

- **構成**: Windows 11 ホスト（Core i5-14600K、64 GiB DDR4、RTX 4070 Ti SUPER 16 GB CUDA、層 `0..2` CPU と `10..40` CUDA 内蔵 MTP）と POCO F7（Snapdragon 8s Gen 4、12 GB LPDDR5X、Adreno 825 OpenCL、8 層 `2..10`、`-ngl 999 --op-offload`、USB `adb forward`）。
- **モデルと設定**: `Qwen4-35B-A3B-UD-Q4_K_XL`、`ctx = 65536`、`wire = q8_0`。
- **比較ベースライン**: 第 2 段階 OpenCL 実験ビルド（同一 SoC の Nothing Phone (3)、USB `rndis0`、`kv = q8`）。

| 指標 | 第 2 段階ベースライン（`kv = q8`） | 第 3 段階（`kv = q8`） | 第 3 段階（stage `kv = f16`） | ベースライン比（最良） |
|---|---:|---:|---:|---:|
| `48k Dec`（tok/s） | 13.36 | **22.66** | 17.05 | **+69.6%** |
| `48k PP`（tok/s） | 37.9 | **79.8** | 79.7 | **2.11 倍** |
| `pp8192`（tok/s） | 258.0 | **342.5** | 340.9 | **+32.8%** |
| フルスイート総時間（秒） | 1,058.1 | 637.3 | **623.0** | **-41.1%** |
| `Real Avg`（tok/s） | 21.46 | **22.25** | 21.38 | **+3.7%** |
| 文字化け（`garbled`） | 0 | **0** | **0** | PASS |
| ホスト最小空き RAM（GiB） | 30.51 | 30.19 | 30.16 | PASS |
| POCO F7 バッテリー温度（°C） | — | 34.6 → 37.9 | 37.9 → 39.5 | PASS |

*補足：`adb forward` は `rndis0` USB テザリングより 1 窓あたり約 3〜6 ms の往復遅延が上乗せされます。*

### 5.2 非特権 Android APK の `--selftest`（2 機種実測）

> **履歴に関する注記**: 以下の Adreno 825 OpenCL の数値および専用最適化は過去の OpenCL 実験（上流互換のため差し戻し済み）時点の記録であり、現行 `main` の注力対象は Hexagon `v73` + CPU です。

- **端末**: Nothing Phone (3)（Android 17、16 GB）と POCO F7（Android 16、12 GB）。`accord-engine-experimental-mobile` を組み込んだ非特権 `Accord` Android APK サンドボックス内で実行。

| バックエンド | 対応形式数 | 実測結果 | 判定 |
|---|---:|---|---|
| **CPU 6T**（ARMv8.6-A KleidiAI） | `27` | 2 ペア Decode：`0.076`〜`0.147 ms/層`（量子化形式により最大 `0.210 ms/層`） | `ALL PASS` |
| **OpenCL**（Adreno 825） | `12` | `q4_K` Prefill：`30.59 ms/層`（Nothing Phone (3)）、`46.09 ms/層`（POCO F7）。`VmRSS` `196`〜`220 MiB`。`.clbin` キャッシュ `323` 件 | `ALL PASS` |

### 5.3 35B モデルの実 EP オフロード A/B と UFS キャッシュ再起動

- 構成: Windows 11 ホスト（Core i5-14600K、RTX 4070 Ti SUPER 16 GB）と POCO F7（Android 16、USB 2.0、CPU 6 スレッド）。
- 負荷条件: `Qwen4-35B-A3B-UD-Q4_K_XL` の全 40 層から 25%（`2,560` エキスパート、`4.98 GiB`）を POCO F7 へ配置（端末の `MemAvailable` は `6.57 -> 2.36 GiB`）。`wire_quant = q8_0`、3 プロンプトの greedy 評価。

| 通信経路 / フェーズ | 実測値 | 補足 |
|---|---|---|
| `adb forward`（A/B 比較） | `9.41 / 9.86 tok/s` | 標準 USB TCP トンネル |
| USB AOA Raw Bulk（`0x18D1:0x2D01`） | **`12.16 / 12.24 tok/s`** | `adb forward` 比 **`+23.3%`〜`+30.1%`**。全 12 回で出力 SHA-256 完全一致 |
| UFS `--cache-dir` コールド PID 再起動 | **`6.55 秒`**（約 `778 MiB/s`） | `2,560/2,560` エキスパート（`4.98 GiB`）を USB 転送 `0.00 GiB` で復元（初回 USB 転送 `162.36 秒` 比 `24.8` 倍高速） |

### 5.4 Hexagon DSP v73 実測結果（`5dbb1917` 同期＋INT8 専用 HMX 自動検出、POCO F7）

- 実機条件：POCO F7（Snapdragon 8s Gen 4 / `SM8735`、Hexagon `v73`、HVX 4 基、INT8 専用 HMX 1 基、VTCM 8 MB、Android 16、12 GB LPDDR5X）。
- ビルド：`accord-engine-experimental-mobile`（`arm64-v8a`、16 KB `0x4000` ELF アライメント）＋ `libggml-hexagon.so` ＋ `libggml-htp-v73.so`（Hexagon SDK `6.7.0.0`、`GGML_HEXAGON_OPPOLL` 未設定）。

| 検証項目 | 実測結果 | 備考 |
|---|---|---|
| `--accord-expert-worker --selftest --backend hexagon --threads 6 --hexagon-transcode off` | **`ALL PASS (hexagon)`** | `native=19`、`transcoded=0`、`iq4_xs=native`（`cos=0.999959`）、F32 `grouped-padded`/`ragged-fallback`/`grouped-T5` HVX 経由で通過 |
| `--accord-expert-worker --selftest --backend hexagon --threads 6 --hexagon-transcode low-bloat` | **`ALL PASS (hexagon)`** | `native=19`、`transcoded=0`、`iq4_xs=native` |
| `--accord-expert-worker --selftest --backend hexagon --threads 6 --hexagon-transcode lossless` | **`ALL PASS (hexagon)`** | `native=19`、`transcoded=2`（`IQ3_S -> Q4_K`, `IQ3_XXS -> Q6_K`）、`iq4_xs=native` |
| `--accord-expert-worker --selftest --backend hexagon --threads 6 --hexagon-transcode approx` | **`ALL PASS (hexagon)`** | `native=19`、`transcoded=3`（`IQ3_S -> Q4_K`, `IQ3_XXS -> Q4_K`, `IQ2_S -> Q6_K`）、`iq4_xs=native` |
| `--accord-expert-worker --selftest-perf --backend hexagon --threads 6 --quant iq4_xs`（`2048x1536x32`, 8 層） | **`decode-1T-k4 26.14 GB/s`**（`767.0 us`）、**`decode-1T-k8 30.35 GB/s`**（`1321.5 us`）、`prefill-T128-P512 12.33 GB/s`、`prefill-T192-P1536 10.34 GB/s` | ネイティブ `IQ4_XS`（スラブ `1296.0 MiB`、実行時間 `3.77 秒`、`PASS`） |
