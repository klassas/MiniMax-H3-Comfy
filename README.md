# MiniMax-H3 ワーカー（長尺チェーン＋フレーム補間つき）

LoRA自在版（h3-dynlora-files）に、2つの機能を足した版です。

1. **長尺チェーン**：15秒の上限を超える動画を、部分をつないで1本で返します
2. **フレーム補間**：24fpsの動画を48fpsになめらかにします

今までの使い方（普通の生成・LoRA自在・R2V）は何も変わりません。新しい項目を送らなければ、今までと完全に同じ動きをします。

## 送り方（アプリ側の約束）

### 長尺チェーン

今までの項目に加えて、`long_segments` を送ります。

```json
{
  "prompt": "（今まで通り必須。何を入れてもよい）",
  "long_segments": [
    {"seconds": 8, "prompt": "最初の部分の文章"},
    {"seconds": 8, "prompt": "次の部分の文章"}
  ]
}
```

- 部分は2〜6個まで。1つの部分は2秒〜通常の上限秒数（窓口の設定次第、最大15秒）。全部の合計は45秒まで
- 1つ目の部分だけ、今まで通り開始画像・終了画像が使えます（2つ目以降は前の部分の続きとして作るので画像は付きません）
- LoRA（`loras` や窓口の固定LoRA）、解像度、ミュートなどは全部の部分に同じ設定がかかります
- つなぎ目では、前の部分の最後の約1.6秒分（39フレーム）が次の部分の頭に引き継がれ、重なった分は結合時に切り取られます
- 返ってくるのは結合済みの1本のMP4です。結果の `meta.long_chain` に部分の数と合計秒数が入ります
- 時間は「部分の数×1回分」そのままかかります。速くはなりません

### フレーム補間

```json
{"interpolate": true}
```

- 24fps → 48fps になります（動画の長さは変わりません）。結果の `meta.fps` が48、`meta.interpolate` が `true` になります
- 長尺チェーンと一緒にも使えます（結合した後にまとめて補間します）
- 送らない、または `false` のときは今まで通り24fpsです

### R2V窓口では両方とも無視されます

R2Vの窓口に `long_segments` や `interpolate` を送ってもエラーにはならず、無視されて結果の `meta` に `long_segments_ignored` / `interpolate_ignored` と記録されます。

## 運用する人がやること

**今までと何も変わりません。** GitHubへの上げ方、窓口の作り方、環境変数はLoRA自在版と同じです。

- ノード集（ComfyUI-MiniMaxH3-PrefixStream と ComfyUI-Frame-Interpolation）は、ワーカーが起動時に自分でダウンロードします（LoRAの自動取得と同じ仕組み）。窓口側の設定は不要です
- もしダウンロードに失敗しても普通の生成は動きます。長尺・補間の生成だけが「ノード集が取れなかった」という分かりやすいエラーで失敗します。ワーカーのログに理由が出ます

### 任意の環境変数（触らなくて大丈夫）

| 名前 | 意味 | 初期値 |
|---|---|---|
| `LONG_CHAIN_MAX_SEGMENTS` | 部分の最大数 | 6 |
| `LONG_CHAIN_MAX_TOTAL_SECONDS` | 合計秒数の上限 | 45 |
| `LONG_CHAIN_CONTEXT_FRAMES` | 引き継ぐ長さ（フレーム数） | 39 |
| `LONG_CHAIN_CACHE_MODE` | `native`（推奨方式）／`safe`（予備方式） | native |
| `INTERPOLATE` | 補間の初期値（`1`で常にオン） | オフ |
| `RIFE_CKPT_NAME` | 補間に使うファイル | rife49.pth |

長尺でつなぎ目がうまくいかない（エラーになる）場合は、`LONG_CHAIN_CACHE_MODE=safe` に変えて窓口を作り直すと予備方式に切り替わります。

## まだ実機で確認できていないこと

- ComfyUI 0.36.0で、推奨方式（Native Masked AV）がそのまま動くか（予備方式 `safe` は用意済み）
- Flex（6ステップ）でつなぎ目がきれいにつながるか。最初は約16秒（2部分）で1回だけ試すのがおすすめです
- 補間ノード集が「cupy」という部品を前提にしている点（ワーカーの中に無いと補間だけ失敗する可能性があります）
- 合計45秒の結合でメモリが足りるか

## OBVPM最小構成（2026-12-27追加）

今の長尺とは別の、区間ごとに作って悪い区間だけ作り直せる方式です。拡大仕上げはまだ入りません。

### 専用窓口の設定

OBVPMは今のFlex窓口やR2V窓口へ足さず、アカウント2に新しい窓口を作ります。環境変数はR2V窓口から全部コピーしたうえで、次を確認・追加します（値はチャットやスクリーンショットに出さない）。

- `WORKER_MODE=r2v`
- `SPEED_LORA=flex`（声を比べる時は `turbo`=8ステップ／`off`=20ステップも可。生成グラフも設定に合わせて切り替わります）
- `OBVPM_ENABLED=1`
- Cached modelはR2V用（`fkyyy/minimax-h3-comfy-r2v-slim`）。セリフ品質のためhybridへ差し替える場合は Cached model を `klassas/minimax-h3-obvpm-hybrid-slim` にし、環境変数 `HF_REPO=klassas/minimax-h3-obvpm-hybrid-slim` と `REF_UNET_NAME=minimax_h3_hybrid_fl2va_ref2va_b25-49-int8.safetensors` を追加する（2026-12-30準備、turboでも日本語セリフが間違いだらけだったため）
- GPUは48GB、リージョンは今のR2V窓口と同じ

`OBVPM_ENABLED=1` の窓口では、起動時に comfyui-obvpm-timeline と Comfyui_Minimax_h3_latent_Upscaler（LBH-123-AIの元パック。Plus版は入れない）を取得し、長尺チェーン用のPrefixStreamは入れません（両方あるとOBVPMが境目処理を拒否するため）。全体拡大用の重み（`minimax_h3_latent_upscaler_3d_conv_v1_fp16.safetensors`、約691MB）も起動時に Hugging Face（LBH-123-AI/Minimax_h3_latent_Upscaler）から取得します。取得に失敗しても通常生成は止まらず、拡大だけが分かりやすいエラーで止まります。今までの窓口は今まで通りです。

### 送り方

通常のR2V項目（`prompt`、`ref_images`、`loras`、解像度、`seconds`など）に `obvpm` を足します。参照画像は最大9枚で、正面顔などは毎区間付けます。参照動画・長尺チェーン・フレーム補間とは組み合わせません。

```json
{
  "prompt": "<Picture 1> ...",
  "ref_images": [{"base64": "..."}],
  "seconds": 8,
  "obvpm": {"action": "root", "project_id": "proj1", "take_id": "take1"}
}
```

- `root`：区間1を作る
- `extend`：`parent` に前区間の `video_url` と `mctx_url` を入れて続きを作る
- `bridge`：`left` と `right` に前後の区間を入れて中間を作り直す
- `assemble`：`sequence` に選んだ区間を順番に入れて1本に結合する（最大12区間）
- `upscale`：`sequence` に選んだ区間を順番に入れて、全体を latent のまま拡大し、区間ごとの元の条件（`.cond`）で描き直して1本に仕上げる（最大12区間、1区間でも可）。各区間に `video_url`・`mctx_url`・`cond_url` の3つが要ります。任意で `target_megapixels`（既定2.0、480p→約1080p級）と `refine_amount`（既定0.2）

生成結果には `video_url`・`mctx_url`・`cond_url` が返ります。3つは組で保存し、動画を再圧縮・編集すると境目データと合わなくなります。結合・拡大結果は `video_url` だけです。

全体拡大は、各区間を作った時の条件そのもの（`.cond.safetensors`）で描き直す公式方式です。`.cond` を保存していない区間（拡大対応より前に作った区間）は拡大できません。後から作り直すことも公式にはできません。音声は元のまま保持され、描き直しは速度LoRAなし・10ステップです。

境目の固定は39フレームです。区間の実長は、指定秒数に境目分を足してモデルの格子へ切り上げるため、指定より最大0.67秒長くなります。結果の `meta.obvpm.delivered_frames` が実際の区間フレーム数です。

### まだ実機で確認できていないこと

- OBVPM部品がRunPod窓口の中で起動し、区間1→延長1回の境目・顔・セリフ・LoRAがきれいに出るか
- 中間差し替え（bridge）と結合（assemble）が実機で通るか
- 最初の確認は区間1つ＋延長1回だけ。失敗したら追加で生成せず、ログを見て直します
