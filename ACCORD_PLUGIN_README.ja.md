# `accord-engine-experimental-mobile`

[English version (ACCORD_PLUGIN_README.md)](ACCORD_PLUGIN_README.md)

`accord-engine-experimental-mobile` は、[`Accord`](https://github.com/X8Z-poker/Accord)（`ACRD 0.6.0` / C-ABI v4）向けに [`ggml-org/llama.cpp`](https://github.com/ggml-org/llama.cpp)（ベースコミット `5dbb1917`）をフォークした、ベストエフォート運用の MIT ライセンス実験的モバイルプラグインです。`ggml/src/ggml-hexagon/` 配下 7 ファイルの Qualcomm Hexagon HTP `v73` 向け修正と、`tools/accord-worker/` 配下のロード時 IQ 重みトランスコード（`--hexagon-transcode`）のみを分離しています。技術詳細と差分境界は [MOBILE_TUNING_SPEC.ja.md](MOBILE_TUNING_SPEC.ja.md)（[English](MOBILE_TUNING_SPEC.md)）および [UPSTREAM_SYNC.md](UPSTREAM_SYNC.md) を参照してください。

| 利用環境 | 推奨プラグイン |
| :--- | :--- |
| デスクトップ（Windows / Linux / macOS）、iOS / iPadOS Metal、Android CPU 単体（KleidiAI）、または標準の Hexagon HTP `v75+` | [`accord-engine-llamacpp`](https://github.com/X8Z-poker/accord-engine-llamacpp)（`ggml/` 差分ゼロ） |
| INT8 専用 HMX を持つ Android **Hexagon HTP `v73`**（`SM8735`、`SM8635`、`SM7675`、`SM7750`）、Android `v73` での 2 仮想セッション分割、または `--hexagon-transcode`（`IQ3_S` / `IQ3_XXS` / `IQ2_S`） | **`accord-engine-experimental-mobile`**（暫定・ベストエフォート） |

`accord` にバイナリを登録します（または `accord` と同じフォルダに配置します）。

```bash
accord plugin add /path/to/accord-engine-experimental-mobile
accord plugin ls
```

> **免責事項**: 本リポジトリは暫定的なベストエフォートフォークであり、アダプタおよび Hexagon DSP パッチは AI コーディングエージェントを用いて作成され、人間による全行レビューや第三者のセキュリティ監査は受けていません。
> 実機での動作確認はメンテナ個人の所有モバイル端末に限られています。
> 本ソフトウェアは MIT License のもとで現状有姿（**AS IS**）で提供され、動作保証、損害賠償責任、および継続的なメンテナンスの約束はありません。上流の `llama.cpp` がお使いの SoC に対応した時点で [`accord-engine-llamacpp`](https://github.com/X8Z-poker/accord-engine-llamacpp) へ移行してください。

---

## 1. 実行モードと引数の渡し方

### 1.1 トップレベルの起動モード判定

`--accord-expert-worker` を最初に優先し、それ以外はリテラル区切り `--` より前の引数を左から走査して最初に現れたフラグで動作モードを決定します。

- `--accord-expert-worker`（または `accord-expert-worker`、最優先）: Expert Fabric TCP ワーカー（`op = 24..=27`）として起動します。`--` 区切りを使わず、専用フラグを直接渡します。リモートから `StartExpertWorker` 経由で起動する場合、ネットワーク越しの `--cache-dir` と `--mmap-slab-dir` 指定は拒否されるため、ワーカー側の `<ACCORD_HOME>/local.toml`（`[local].expert_cache_dir`、`[local].expert_cache_max_gib`）でローカルパスを設定してください。
- `--accord-capabilities`: アクセラレータを初期化せずに機能マニフェスト JSON（`protocol: "acrd-0.6"`）を `stdout` へ出力し、終了コード `0` で終了します。
- `--accord-probe`: 登録済みの `ggml` バックエンドを読み込み、ハードウェア検出 JSON（`schema_version: 1`）を `stdout` へ出力して終了コード `0` で終了します。
- `--help` / `-h`: トップレベルの使い方を `stderr` へ出力して終了コード `0` で終了します（`--` より前に置く必要があります）。
- 既定モード（`accord-worker` または `[外側フラグ] [-- <engine_args...>]`）: Stage PP のホストまたはワーカー（同一プロセス `--head-output` を含む `head`、`stage`、`tail`）として起動します。

### 1.2 Stage PP の引数優先順位と制約

- 外側フラグ（`--` より前）: `accord` が自動生成します。`-ngl`、`-fa`、`--cpu-moe`、`-b`、`-ub`、`-ot` などの `llama.cpp` 固有フラグを `--` より前に置くと外側検証でエラーになります。
- 内側 `<engine_args>`（`--` より後ろ）: **Stage PP** ワーカー向けには、`cluster.toml [local].engine_args` -> ワーカー `local.toml [local].engine_args` -> `cluster.toml [islands.<id>].engine_args` -> `accord up -- <ARGS>` の順に連結され、左から右への**後勝ち**（last-wins）で適用されます（上書き時は `[accord-wrapper:experimental-mobile] override: ...` を出力します）。なお `accord` はワーカー側の `local.toml [local].engine_args` を `--accord-expert-worker` には**渡しません**（`StartExpertWorker` には `cluster.toml [islands.<id>].engine_args` のみが転送されます）。同一ノードで両ロールを兼ねる可能性がある場合は、片方のロール専用の非互換フラグを `[local].engine_args` に混ぜないでください。
- `--` 以降で禁止されるフラグ: Accord が管理する 25 個の境界・トポロジフラグ（`--listen`、`--bind`、`--worker-id`、`--island`、`--edge-kind`、`--allowed-initiator-id`、`--allowed-initiator-roles`、`--secret-file`、`--stage-id`、`--role`、`--first-layer`、`--end-layer`、`--head-output`、`--model`、`--slice`、`--manifest-id`、`--slice-sha256`、`--virtual-slice`、`--plan-epoch`、`--wire-quant`、`--tap-layers`、`--draft-sha256`、`--devices`、`--device-vram-budgets`、`--device-splits`）および外側専用フラグ（`--backend`、`--vram-budget-bytes`、`--spill-budget-bytes`、`--trace-stage`、`--trace-stage-log`）は `--` 以降では拒否されます。
- RAM 予算フラグの相互作用に関する注意: `--` より後ろで `--ram-budget-bytes` または `--memory-cap-bytes` を指定すると、`--` より後ろで `--ram-keep-mib` も再指定しない限り、外側の `--ram-keep-mib` 制約は解除されます。

---

## 2. モバイル固有オプションと自動安全ガード

### 2.1 Hexagon ロード時重みトランスコード (`--hexagon-transcode`)

`--accord-expert-worker` の CLI フラグ（または環境変数 `ACCORD_HEXAGON_TRANSCODE`、CLI 優先、既定値 `lossless`）で指定します。`ggml-hexagon` の `MUL_MAT_ID` が直接実行できない IQ 系ワイヤ形式を、`ExpertLoad`（`op = 26`）または `.efx` キャッシュ復元時に Hexagon ネイティブ格納形式へオンザフライ変換します。ベース `5dbb1917` では全モードで `IQ4_XS` をネイティブ実行します（ネイティブ対応 19 形式）。`--cache-dir` 有効時は変換前のワイヤ重みを `.efx` に保存するため、モードを切り替えてもキャッシュ再転送は不要です。

| モード | 対応形式数 | ワイヤ -> 格納形式の変換（バイト膨張率） | 備考 |
| :--- | :--- | :--- | :--- |
| `off` | `19` | 変換なし（`IQ4_XS`・`IQ4_NL` を含む `1.00x` ネイティブ形式のみ） | Hexagon 上で `IQ3_S`、`IQ3_XXS`、`IQ2_S` を拒否します。 |
| `low-bloat` (`low_bloat`) | `19` | 変換なし（膨張率 `<= 1.15x` 上限。`IQ4_XS` ネイティブ化により変換対象 0 形式） | 複数ワーカー環境で膨張率 `> 1.15x` の IQ 形式を他の `1.00x` CPU/GPU ワーカーへ優先配置させたい場合に使います。 |
| `lossless` *(既定)* | `21` | `IQ3_S -> Q4_K`（`1.31x`、奇数値完全一致）、`IQ3_XXS -> Q6_K`（`2.14x`、半格子完全一致） | 逆量子化値を劣化なしで保持します。膨張率はスラブメモリ予算計算に自動反映されます。 |
| `approx` | `22` | `IQ3_S -> Q4_K`（`1.31x`、完全一致）、`IQ3_XXS -> Q4_K`（`1.47x`、16 点中 14 点一致・`+/-62 -> +/-60`）、`IQ2_S -> Q6_K`（`2.56x`） | `lossless` より `IQ3_XXS` の VMEM 消費を抑え、`IQ2_S` も利用可能にします。 |

### 2.2 Hexagon マルチ仮想セッション分割 (`--hexagon-sessions`)

- `--hexagon-sessions <auto|1..4>`（EP ワーカー CLI フラグ、または省略時の環境変数 `ACCORD_HEXAGON_SESSIONS`。`--backend hexagon`、`--device` 未指定、`--gpu 0`、かつ環境変数 `GGML_HEXAGON_DEVICES` 未設定時に有効）。
- `auto` は実効メモリ予算が `<= 3.1 GiB` のとき `1` セッション、`> 3.1 GiB` のとき `clamp(ceil(budget_gib / 3.0), 1, 4)` を選択します（例: 2 仮想セッション `HTP0:0,HTP0:1` で合計約 `5.84 GiB` の実質静的 `max_vmem` を確保。`3000 MiB × 2` から各セッションの opqueue/fence `shm_buf` 分を差し引いた値で、総量ベースは約 `5.86 GiB`）。
- セッション切替に伴う FastRPC オーバーヘッドを最小化するため、Painter's Partition 動的計画法で連続したレイヤ区間に分割します。
- Android Hexagon `v73`（上流 `llama.cpp` では `opt_arch < 75` が 1 セッションに制限される世代）でも、`--hexagon-sessions 2..4` による `GGML_HEXAGON_DEVICES` 設定（または `GGML_HEXAGON_ALLOW_V73_MULTI=1`）で複数セッション初期化が解放され、安定動作のため `GGML_HEXAGON_FA_SELECT` の既定値が自動で `3` から `2` に切り替わります。

### 2.3 自動モバイル安全ガード

| 対象環境 | 組み込み安全ガード | 上書き手段 |
| :--- | :--- | :--- |
| Hexagon `v73` INT8 専用 HMX SoC | セッション起動時に `32x32` FP16 HMX タイル検証を 1 回実行し、FP16 HMX 非搭載 SoC（`SM8735` など）では量子化行列積の INT8 `HMX_W8A8` を維持したまま FP16 演算のみ自動で HVX へ迂回します。 | セッションごとに自動判定（`GGML_HEXAGON_VERBOSE=1` でログ確認可）。 |
| Hexagon Stage PP (`--backend hexagon`) | 5 層の OOM 防止ガードを適用します: 未設定時の `GGML_HEXAGON_HOSTBUF=0`、`mp.no_host = true`、`n_batch = 512` / `n_ubatch = 256`、UMA 上限 `min(Avail - 2 GiB, 60% Avail)` と単一セッション `2750 MiB` VMEM クランプ、低 RAM 時の `LLAMA_LOAD_MODE_MMAP` 強制、および PLE テーブル向け `LLAMA_LAZY_MODE_ON` 常時有効化。 | `GGML_HEXAGON_HOSTBUF=1`、`-- --host-buf`、`-b` / `-ub`、`--vram-budget-bytes`、`GGML_HEXAGON_MBUF`。 |
| iOS / iPadOS Metal (`TARGET_OS_IPHONE`) | 利用可能メモリ上限を物理 RAM（`hw.memsize`）の `74%`（`<= 10 GiB` 機）または `88%`（`> 10 GiB` 機）にクランプします。`--mmap-slabs` は読み取り専用重みの Jetsam `phys_footprint` 計上量を `0 B` に抑えつつ自動予算を `metal_working_set - 640 MiB` 基準とし、Stage PP では `est_kv + 320 MiB > safe_ios_avail - 256 MiB` の場合にロード前に安全停止します。 | `--no-mmap-slabs`、`--max-ram-gib`、`-- --vram-margin`。 |
| Android Adreno Gen 8 GPU | プロプライエタリ Adreno Gen 8 ドライバのフォルトおよび端末再起動を防ぐため、標準 Android ビルドでは Vulkan（`-DGGML_VULKAN=OFF`）を既定で無効化します。 | Android では `--backend hexagon` または `--backend cpu` を使用。 |

---

## 3. Expert Worker・Stage PP CLI オプション一覧

### 3.1 EP ワーカー CLI フラグ (`--accord-expert-worker`)

`--accord-expert-worker` の直後に、`--` を挟まずに直接指定します。

| フラグ | 既定値 | 有効値 | 説明と注意点 |
| :--- | :--- | :--- | :--- |
| `--listen <HOST:PORT>` | `0.0.0.0:30552` | `<host:port>` または `tcp://<host:port>` | Expert Fabric RPC（`op = 24..=27`）の TCP 待受アドレス。 |
| `--backend <NAME>` | `cpu` | `cpu`, `hexagon` (`htp`), `opencl` (`cl`), `metal`, `vulkan` (`vk`), `cuda`, `hip` (`rocm`), `auto` | `ggml_mul_mat_id` 3D エキスパートスラブの計算バックエンド。 |
| `--hexagon-transcode <MODE>` | `lossless`（または `ACCORD_HEXAGON_TRANSCODE`） | `off`, `low-bloat` (`low_bloat`), `lossless`, `approx`（`=VAL` 可） | Hexagon ロード時の IQ 重みトランスコード方針（非 Hexagon では無視）。 |
| `--hexagon-sessions <SPEC>` | `auto`（または `ACCORD_HEXAGON_SESSIONS`） | `auto`, `1..4`（`=VAL` 可） | Hexagon 仮想セッション（`HTP0:0..N-1`）への連続レイヤ分割数。 |
| `--threads <N>` | `auto`（物理コア数） | `1..GGML_MAX_N_THREADS` | CPU スレッドプールのワーカースレッド数。Android の big.LITTLE / Prime 構成では高性能コア数（例: `--threads 6` または `7`）への固定を推奨します。 |
| `--poll <0..100>` | `50` | `0..100` | CPU スレッドプールのスピンポーリング強度（`0` でビジースピンを無効化し発熱・消費電力を抑えられます。既定値 `50`）。 |
| `--max-ram-gib <FLOAT>` | `auto` | `> 0.0` | エキスパートスラブのソフトメモリ上限 GiB（Android UMA / Hexagon の `auto` は `min(Avail - 2 GiB, 60% Avail)`）。 |
| `--cache-dir <DIR>` | 無効 | 非空のディレクトリパス | 再起動時の即時ロード用ローカル `.efx` キャッシュ保存先。**ワーカー側 `local.toml` またはスタンドアロン CLI 専用**（リモート `StartExpertWorker` からは拒否）。 |
| `--cache-max-gib <FLOAT>` | 無制限 | `> 0.0` | `--cache-dir` のディスク使用量上限 GiB。 |
| `--mmap-slabs`, `--no-mmap-slabs`, `--mmap-slabs=<BOOL>` | `off`（`accord` 経由の iOS Metal は `true`） | 単独フラグまたは `=BOOL` | 読み取り専用ファイルバック `mmap` スラブ（**Metal** と **CPU** 専用。Hexagon と OpenCL は非対応）。 |
| `--mmap-slab-dir <DIR>` | `<cache-dir>/mmap_slabs` または `<TMPDIR>/accord_mmap_slabs_*` | 非空のディレクトリパス | `--mmap-slabs` 用一時ファイルの配置先（自動的に `--mmap-slabs` を有効化。**ローカル / スタンドアロン専用**）。 |
| `--no-residency` | `off` | 単独フラグ | Metal 初期化前に `GGML_METAL_NO_RESIDENCY=1` を設定します。 |
| `--gpu <INDEX>` | `0` | `>= 0` | 非 CPU バックエンド内のデバイス番号（`--device` 指定を解除します）。 |
| `--device <NAME\|INDEX>` | 未設定 | 非負整数または部分文字列 | 番号または名前・説明の部分一致で `ggml` デバイスを選択します。 |
| `--worker-id`, `--peer-id <ID>` | `accord-expert-worker` | 非空のピア ID | ACRD 相互認証ハンドシェイクで名乗る応答側ピア ID。 |
| `--allowed-initiator-id <ID>` | 空（制限なし） | ピア ID 文字列 | 接続を許可する開始側ピア ID のフィルタ。 |
| `--secret-file <PATH>` | 空（環境変数へフォールバック） | ファイルパス（Unix は `0600`） | 64 文字 hex HMAC 共有鍵ファイルのパス。 |
| `--io-timeout-secs <N>` | `300` | `0..86400`（`0` -> `300s`） | ソケット I/O タイムアウト秒数（手動起動で Wi-Fi / USB 越しに数 GiB 転送する場合は `600` を推奨）。 |
| `--selftest`, `--selftest-mmap-ladder`, `--selftest-perf` | `off` | 単独フラグ（`--selftest-perf` は `--quant`, `--embd`, `--ff`, `--experts`, `--layers`, `--active-k`, `--iters` 併用可） | 組み込みの数値一致・TCP ループバック・`mmap` ラダー・Decode/Prefill マイクロベンチマークを実行して終了します（`--selftest-perf` は最大 4 ケース、`active_k == 8` または `experts < 8` のときは 3 ケース）。 |
| `--help`, `-h` | — | 単独フラグ | `--accord-expert-worker` の使い方を `stderr` へ出力して終了コード `0` で終了します。 |

### 3.2 Stage PP CLI フラグ（`--` 以降の調整用フラグと外側フラグ概要）

| 分類 | フラグ / 別名 | 既定値 | 有効値と備考 |
| :--- | :--- | :--- | :--- |
| デバイス・スレッド | `--device`, `--gpu`, `-dev <N>` | `0` | `0..255`。単一アクセラレータのデバイス番号（2 基以上のマルチ GPU `--devices` 有効時は拒否）。 |
| デバイス・スレッド | `--cpu-cores`, `-t`, `--threads`, `--cpu-threads <SPEC>` | `auto` | 個数 `1..4096` または範囲/CSV（例: `4-7`）。Decode スレッド数。 |
| デバイス・スレッド | `-tb`, `--threads-batch <SPEC>` | `auto`（`--threads` と同数） | `0`, `auto`, 個数, 範囲/CSV（`--` 以降専用）。 |
| コンテキスト・KV | `--ctx`, `--max-context`, `-c`, `--ctx-size <N>` | `8192` | `64..16777216`。ゲートウェイと一致させるため `accord up --ctx` 側での指定を推奨します。 |
| コンテキスト・KV | `--kv`, `--kv-cache`, `-ctk <FMT>` | `auto` (`f16`) | `auto`, `f16` (`fp16`), `bf16`, `q8_0` (`q8`), `q4_0` (`q4`), `f32` (`fp32`)（`-ctk` は `--` 以降専用）。 |
| バッチ・FA | `--max-chunk`, `-b`, `--batch-size <N>` | バックエンド・OS 別 `auto`（Hexagon / モバイル CPU `512`、Vulkan / Metal / OpenCL / デスクトップ CPU `1024`、CUDA / HIP `2048`） | `1..INT_MAX`。論理 prefill バッチ上限（`cp.n_batch`）。 |
| バッチ・FA | `-ub`, `--ubatch-size <N>` | バックエンド・OS 別 `auto`（Hexagon / iOS Metal `256`、OpenCL / CPU / モバイル Vulkan `512`、CUDA / HIP / デスクトップ Vulkan / macOS Metal `1024`） | `1..INT_MAX`（`--` 以降専用）。物理マイクロバッチサイズ（`cp.n_ubatch`）。 |
| バッチ・FA | `--flash-attn`, `-fa [MODE]` | `auto` | 単独 `-fa` (`on`), `auto`, `on`/`1`/`true`, `off`/`0`/`false`（`--` 以降専用）。 |
| バッチ・FA | `--max-window <N>`, `--io-timeout-secs <N>` | `16` / `600` | 投機検証窓サイズ（`1..16`）および Stage TCP I/O タイムアウト秒数（`0..86400`、`0` -> `600s`）。 |
| メモリ・MoE | `--vram-reserve-mib`, `--vram-margin`, `--vram-margin-mb <N\|auto>` | `auto` | iOS Metal `mmap` `640`（非 mmap `256`）、UMA OpenCL `512`、dGPU `1024`。Hexagon は `--vram-budget-bytes` または `GGML_HEXAGON_MBUF` 未指定時に単一セッション VMEM を `2750 MiB` にクランプします。 |
| メモリ・MoE | `--ram-budget-bytes`, `--memory-cap-bytes <B\|auto>`, `--ram-keep-mib <M\|auto>` | `auto` | ホスト RAM 上限と空き RAM 維持量（`min(ram_budget_mib, avail_ram_mib - ram_keep_mib)`）。 |
| メモリ・MoE | `-ngl`, `--n-gpu-layers <auto\|all\|N>` | `auto` | `--` 以降専用。`auto` は Dense/KV をアクセラレータに残し溢れた MoE 層を CPU RAM へ逃がします。 |
| メモリ・MoE | `--cpu-moe [BOOL]`, `--n-cpu-moe` / `-ncmoe <N>`, `--op-offload [BOOL]` / `--no-op-offload`, `--moe-cache-size <SIZE>`, `-ot` / `--override-tensor <SPEC>` | `false` / `0` / `auto` / `0`（GPU EP ホスト時は自動） / 空 | `--` 以降専用。CPU MoE 配置、ホスト演算オフロード（CPU MoE 時は自動 `false`）、VRAM ClassLRU MoE キャッシュ（非 Hexagon GPU MoE バックエンドかつ `ACCORD_REMOTE_EXPERTS` 設定時は VRAM 余裕分から自動計算）、テンソルバッファ手動指定。 |
| メモリ・MoE | `--mmap [BOOL]` / `--no-mmap`, `--mlock [BOOL]` / `--no-mlock`, `--no-host [BOOL]` / `--host-buf [BOOL]` | `auto` / `false` / `auto`（Hexagon は `no_host=true`） | `--` 以降専用。`mmap` 制御、物理メモリロック、ホストバッファ抑止。 |
| ドラフタ・ログ | `--drafter <auto\|none\|mtp\|dflash2\|draft>`, `--no-draft`, `--draft-model <PATH>`, `--draft-max` / `--draft-n-max <auto\|0\|N>`, `--draft-p-min <F>`, `--draft-ngl` / `-ngld <SPEC>`, `--verbose-llama-log [BOOL]` | `auto` / — / 空 / `0` (`auto`) / `0.05` / `auto` / `false` | 投機デコード設定（`--draft-max 0` は無効ではなく `auto` のため、無効化には `--drafter none` を使用）および上流ログ出力切替。 |

Accord 管理の外側専用 Stage PP フラグ（**`--` より前のみ**有効）: `--model`/`--slice`、`--listen`/`--bind`（Stage PP 既定 `127.0.0.1:30552`、EP ワーカー既定 `0.0.0.0:30552`）、`--worker-id`、`--island`、`--allowed-initiator-id`、`--stage-id`、`--role`（`head|stage|tail`）、`--first-layer`、`--end-layer`、`--head-output`（Stage 0 同一プロセス出力ヘッド＋ドラフタ）、`--wire-quant`、`--tap-layers`、`--manifest-id`、`--slice-sha256`、`--virtual-slice`、`--plan-epoch`、`--backend`、`--devices`、`--device-vram-budgets`、`--device-splits`、`--vram-budget-bytes`、`--spill-budget-bytes`、`--trace-stage`（および互換 no-op の `--edge-kind`、`--allowed-initiator-roles`、`--draft-sha256`、`--trace-stage-log`）。Stage PP モードは CLI の `--secret-file` を**受け付けない**ため、ステージ認証の共有鍵は C API 引数または `ACCORD_EDGE_SECRET_FILE` / `ACCORD_CLUSTER_SECRET` で渡します（`--accord-expert-worker` は `--secret-file <PATH>` を直接受け付けます）。

---

## 4. 環境変数リファレンス

### 4.1 Accord ワーカー関連変数

| 環境変数 | 既定値 | 対象範囲 | 説明 |
| :--- | :--- | :--- | :--- |
| `ACCORD_HEXAGON_TRANSCODE` | `lossless` | EP ワーカー (Hexagon) | CLI `--hexagon-transcode` 省略時の既定モード（`off`, `low-bloat`, `lossless`, `approx`）。 |
| `ACCORD_HEXAGON_SESSIONS` | `auto` | EP ワーカー (Hexagon) | CLI `--hexagon-sessions` 省略時の仮想セッション数（`auto` または `1..4`）。 |
| `ACCORD_EDGE_SECRET_FILE` | 未設定 | Stage / EP ワーカー | `--secret-file` 省略時に `accord-wire-c` が読む 64 文字 hex HMAC 鍵ファイル（Unix は `0600`）。 |
| `ACCORD_CLUSTER_SECRET` | 未設定 | Stage / EP ワーカー | 鍵ファイル未設定時のフォールバック 64 文字 hex 共有鍵文字列。 |
| `ACCORD_REMOTE_EXPERTS`, `ACCORD_REMOTE_EXPERTS_SECRET`, `ACCORD_REMOTE_EXPERTS_SECRET_FILE` | 未設定 | EP ホスト | 接続先 EP ワーカーの TCP アドレス（`host:port`、先頭のみ使用）および 64 文字 hex 共有 HMAC 鍵（または `0600` 鍵ファイル）。 |
| `ACCORD_REMOTE_EXPERTS_QUANT`, `ACCORD_REMOTE_EXPERTS_FRAC`, `ACCORD_REMOTE_EXPERTS_MAX_GIB`, `ACCORD_REMOTE_EXPERTS_TIMEOUT_S` | `q8_0` / `0.35` / ワーカー上限 / `0` (`300s`) | EP ホスト | アクティベーションのワイヤ量子化形式（`q8_0`/`q8`, `bf16`, `f16`/`fp16`, `f32`/`fp32`）、オフロード割合（`0.0..=1.0`）、リモート RAM 上限（GiB）、およびクライアント RPC タイムアウト秒数。 |
| `ACCORD_REMOTE_EXPERTS_RECONNECT_MAX` | `3` | EP ホスト | 通信切断時の再接続と `KEEP_EXISTING` 再同期の最大試行回数（`0..=10` にクランプ、`0` で無効化）。 |
| `ACCORD_HOME`, `TMPDIR` | OS 既定 / `/data/local/tmp` (Android) | Stage / EP ワーカー | Accord データルート（Android OpenCL の `<ACCORD_HOME>/cl-cache`）および一時スラブ・自己テスト用ディレクトリ。 |

### 4.2 Qualcomm Hexagon (`GGML_HEXAGON_*`) およびモバイルバックエンド変数

| 環境変数 | 既定値 | 説明とモバイル調整メモ |
| :--- | :--- | :--- |
| `GGML_HEXAGON_ALLOW_V73_MULTI` | `0`（`GGML_HEXAGON_DEVICES` 設定時は自動解放） | Android Hexagon `v73` SoC で `opt_ndev > 1` を許可します（`--hexagon-sessions 2..4` が `GGML_HEXAGON_DEVICES` を設定する場合は自動的に解放されます）。 |
| `GGML_HEXAGON_DEVICES` | `HTP0`（`--hexagon-sessions` 時は `HTP0:0,HTP0:1,..`） | カンマ区切りの Hexagon 仮想セッション指定。環境変数で明示設定済みの場合、`--hexagon-sessions` は上書きしません。 |
| `GGML_HEXAGON_HOSTBUF` | `0`（Stage PP `hexagon` / Android `auto` および Android `--accord-probe` で未設定時に自動設定） | FastRPC `rpcmem` ホストバッファ制御。`v73` の IOVA 枯渇と `RMS_NORM` 破損を防ぐため Stage PP（`hexagon` または Android `auto`）および Android `--accord-probe` では未設定時に `0` を自動設定します（EP ワーカーは `ggml-hexagon` 既定の `true` のまま、明示 `1` で上書き可）。 |
| `GGML_HEXAGON_VMEM` | `3000` MiB (`< v75`) / `3200` MiB (`>= v75`) | 1 セッションあたりの静的 FastRPC VMEM 上限（MiB、各セッションの opqueue/fence `shm_buf` 差し引き前）。 |
| `GGML_HEXAGON_MBUF` | `512M,1G,0`（上流アロケータ既定） | 3 要素 CSV `dyn,static,total` 上限（既定 `512M,1G,0`）。デバイスメモリに効くのは第 3 要素（`total`）のみで、`4G` のような単一値指定は `dyn` しか変わりません。`total > 0` の場合、Accord の自動フィットは `MemAvailable` ではなく `total - 512 MiB` を基準に計算します。 |
| `GGML_HEXAGON_FA_SELECT` | `3`（`v73` 複数セッション時は `2`） | Flash Attention カーネル選択（`v73` で複数仮想セッションを開く際は安定性のため自動で `2` に変更）。 |
| `GGML_HEXAGON_LIBHTP_DIR` | バイナリ同階層またはシステム | `libggml-htp-v*.so` DSP skel ライブラリの探索先（最優先で参照され `ADSP_LIBRARY_PATH` を上書き設定します。`ADSP_LIBRARY_PATH` を入力としては読みません）。 |
| `GGML_HEXAGON_VERBOSE` | `0` | `1` を設定すると HTP セッションと HMX プローブの診断ログを出力します。 |
| `GGML_METAL_NO_RESIDENCY`, `GGML_OPENCL_KERNEL_CACHE_DIR` | `0` / `<ACCORD_HOME>/cl-cache` | Metal レジデンシセットの無効化（`1`）および Android OpenCL コンパイル済みカーネルのキャッシュ保存先。 |

純粋に上流由来の調整項目や一般的なエンジンオプションは、上流の [`ggml-org/llama.cpp`](https://github.com/ggml-org/llama.cpp) ドキュメントおよび `--help` を参照してください。

---

## 5. モバイル設定例

### 5.1 Android Hexagon `v73` EP ワーカー（2 仮想セッション + ローカル `.efx` キャッシュ）

RAM 12 GB 以上の Android 端末（`SM8735` / Hexagon `v73`）の `<ACCORD_HOME>/local.toml` に設定し、`accord link` から 2 仮想セッション（`3000 MiB × 2` から各セッションの `shm_buf` を差し引いた実質合計約 `5.84 GiB` VMEM）と UFS ストレージキャッシュを有効にする例です。

```toml
[local]
engine = "accord-engine-experimental-mobile"
backend = "hexagon"
expert_cache_dir = "/data/local/tmp/accord/ep-cache"
expert_cache_max_gib = 16.0
```

`accord` は端末が Stage PP も兼ねる場合のフラグ衝突を避けるため `local.toml [local].engine_args` を `--accord-expert-worker` へ転送しません。`--hexagon-sessions` などの EP ワーカー用フラグはホスト側の `cluster.toml [islands.<id>].engine_args` に記述してください（または環境変数 `ACCORD_HEXAGON_SESSIONS` / `ACCORD_HEXAGON_TRANSCODE` やスタンドアロン CLI で渡します）。

```toml
[islands.phone_hex]
role = "expert"
engine_args = ["--hexagon-sessions", "2", "--hexagon-transcode", "lossless"]
```

### 5.2 スタンドアロン Android CPU (KleidiAI) EP ワーカー

高性能コア数に固定（`--threads 6`）し、スピンポーリングを抑えて（`--poll 20`）Wi-Fi / USB-LAN 接続時の持続発熱を抑える手動起動例です（例示 IP は RFC 5737 `TEST-NET-1`）。

```bash
./accord-engine-experimental-mobile --accord-expert-worker \
  --listen 192.0.2.45:30552 \
  --backend cpu \
  --threads 6 \
  --poll 20 \
  --max-ram-gib 5.5 \
  --cache-dir /data/local/tmp/accord/ep-cache \
  --secret-file /data/local/tmp/accord/ep_secret.hex \
  --io-timeout-secs 600
```

### 5.3 Hexagon Stage PP のメモリ・コンテキスト調整

Android 側に 3 GiB の空きシステム RAM を残しつつ（`--ram-keep-mib 3072`）、モバイル Stage PP ワーカーで量子化 KV キャッシュを使う例です。

```bash
accord up /models/Qwen3.6-35B-A3B-IQ4_XS.gguf \
  -c cluster.toml --ctx 8192 --kv q8 \
  -- -fa on --ram-keep-mib 3072
```

---

## 6. Android ビルド要件と関連ドキュメント

<details>
<summary>Android ビルド要件と動作確認</summary>

Android `arm64-v8a` 向けバイナリでは以下のルールを必ず守ってください。

1. Android NDK: API 28 以上（`minSdk = 28`）を使用し、リポジトリツリーの外側でビルドします。
2. 16 KB ELF ページアライメント: Android 15 / 16 の 16 KB ページサイズカーネルで動作させるため、すべての実行ファイルと共有ライブラリに `-Wl,-z,max-page-size=16384` を付与し、全 ELF `LOAD` セグメントのアライメントを `0x4000` に揃えます。
3. `-march=armv9-a` を指定しない: `SM8735` を含む多くの Android SoC ではユーザー空間に `sve` / `sve2` が公開されておらず `SIGILL` でクラッシュします。`ARMv8.0` ベースラインまたは `armv8.6-a+dotprod+fp16+i8mm+bf16` と実行時 KleidiAI ディスパッチを組み合わせてください。
4. Adreno Gen 8 では Vulkan を有効にしない: Adreno Gen 8 向けビルドでは `-DGGML_VULKAN=ON` を指定しないでください。

まず [`X8Z-poker/Accord`](https://github.com/X8Z-poker/Accord) から Android（`aarch64-linux-android`）およびホスト検証向けの `accord-wire-c`（C-ABI v4）をビルドします。

```bash
cd /path/to/Accord
cargo build --release -p accord-wire-c --target aarch64-linux-android
cargo build --release -p accord-wire-c
```

次に `accord-engine-experimental-mobile` のリポジトリルートへ移動し、ビルドした Android `aarch64` 版 `accord-wire-c` をリンクして構成・ビルドします（Adreno Gen 8 では `-DGGML_VULKAN=OFF` のままにします。`-DGGML_HEXAGON=ON` 時は実在ディレクトリを指す CMake 変数 `-DHEXAGON_SDK_ROOT` の指定が必須で、未設定や非ディレクトリでは `FATAL_ERROR` になり環境変数のみでは参照されません）。

```bash
cd /path/to/accord-engine-experimental-mobile
cmake -S . -B /path/to/build-android \
  -DCMAKE_TOOLCHAIN_FILE=/path/to/android-ndk/build/cmake/android.toolchain.cmake \
  -DANDROID_ABI=arm64-v8a \
  -DANDROID_PLATFORM=android-28 \
  -DCMAKE_BUILD_TYPE=Release \
  -DLLAMA_BUILD_ACCORD_WORKER=ON \
  -DGGML_HEXAGON=ON \
  -DHEXAGON_SDK_ROOT=/path/to/hexagon-sdk \
  -DGGML_CPU_ARM_ARCH="armv8.6-a+dotprod+fp16+i8mm+bf16" \
  -DGGML_CPU_KLEIDIAI=ON \
  -DCMAKE_SHARED_LINKER_FLAGS="-Wl,-z,max-page-size=16384" \
  -DCMAKE_EXE_LINKER_FLAGS="-Wl,-z,max-page-size=16384" \
  -DACCORD_WIRE_C_INCLUDE_DIR=/path/to/Accord/crates/accord-wire-c/include \
  -DACCORD_WIRE_C_LIB=/path/to/Accord/target/aarch64-linux-android/release/libaccord_wire_c.a
cmake --build /path/to/build-android --target accord-engine-experimental-mobile -j
```

ホスト検証ビルド（`/path/to/build-host`）を構成・ビルドし（Windows MSVC では `-DACCORD_WIRE_C_LIB` に `accord_wire_c.dll.lib` を指定し、`accord-engine-experimental-mobile.exe` と同じフォルダに `accord_wire_c.dll` を配置します）、ラッパー単体テスト、機能・ハードウェアプローブ、Expert Fabric 自己テスト、および `0x4000` ELF アライメントを確認します（`libggml-hexagon.so` や動的ビルド時の `libggml*.so` / `libllama.so` などの ARM64 共有ライブラリも確認してください。`libggml-htp-v*.so` は `bin/` ではなく `<build>/ggml/src/ggml-hexagon/` 配下に出力される Hexagon DSP ELF であり、ARM64 16 KB アライメント検査の対象外です）。

```bash
cmake -S . -B /path/to/build-host \
  -DCMAKE_BUILD_TYPE=Release \
  -DLLAMA_BUILD_ACCORD_WORKER=ON \
  -DACCORD_WIRE_C_INCLUDE_DIR=/path/to/Accord/crates/accord-wire-c/include \
  -DACCORD_WIRE_C_LIB=/path/to/Accord/target/release/libaccord_wire_c.a
cmake --build /path/to/build-host --target accord-engine-experimental-mobile accord_llamacpp_wrapper_test -j
ctest --test-dir /path/to/build-host -R accord_llamacpp_wrapper_test --output-on-failure
/path/to/build-host/bin/accord-engine-experimental-mobile --accord-capabilities
/path/to/build-host/bin/accord-engine-experimental-mobile --accord-probe
/path/to/build-host/bin/accord-engine-experimental-mobile --accord-expert-worker --backend cpu --selftest
llvm-readelf -lW /path/to/build-android/bin/accord-engine-experimental-mobile | grep LOAD
```

</details>

- [AGENTS.md](AGENTS.md) — モバイル実験プラグインの開発ルール、差分境界、検証チェックリスト。
- [MOBILE_TUNING_SPEC.ja.md](MOBILE_TUNING_SPEC.ja.md)（[English](MOBILE_TUNING_SPEC.md)）: Hexagon `v73` DSP パッチ、メモリ安全ガード、実機計測メモ。
- [UPSTREAM_SYNC.md](UPSTREAM_SYNC.md) — 上流 `llama.cpp` との同期手順。
- [LICENSE](LICENSE) — MIT License。
