# Cluster LLM Dashboard (vllm-pod-dashboard)

Kubernetes 上で動く LLM サービング pod(vLLM / SGLang / llama.cpp / Strata)を
ブラウザから監視するための、単一ファイル・ゼロ依存のダッシュボード。

- **依存**: Python 3.7+ の標準ライブラリ + `kubectl` のみ。`pip install` は一切不要。
- **構成**: `server.py` 1 プロセス = 収集スレッド(kubectl + 各エンジンの HTTP エンドポイントをポーリング)
  + HTTP サーバ(ダークテーマの監視ページ + JSON API)。
- **稼働中の実例**: `http://192.168.30.138:17778/`(xresearch  namespace、MetalLB VIP。
  pod 名 `vllm-dashboard-*`、page title は `Cluster LLM Dashboard`)。

## 画面に出るもの

- 4 枚のタイル: pod Ready/phase + 再起動回数、Node Ready + ホストメモリ、
  requests running/waiting、KV cache 使用率(バー付き、>60% 黄 / >85% 赤)。
- Model 行: serving 中のモデル id、`max_model_len`、KV pool tokens、
  `concurrency@max_len`(= KV pool ÷ max_model_len。1.0 未満だと最長リクエストが
  入りきらず preempt が起きる)、`gpu_memory_utilization`。
  エンジンが SGLang のときは vLLM 固有項目の代わりに `gen tok/s`、`cache_hit` を表示。
- GPU ごとのメモリ/利用率バー(`kubectl exec … nvidia-smi`)。
- 色分けされたスクロールログ(アクセス行=緑、WARNING=黄、ERROR=赤)。
- 「Changes」パネル: pod の出現/消失/置き換え、Ready 反転、コンテナ再起動、
  エンジン/モデル変更、tab の発見/撤去を時系列表示(`/api/events`)。
- 複数 target 時はページ上部に tab バー。tab ごとに独立した履歴グラフ。

## 数字の読み方(引っかかりやすい点)

- **`kv_cache_usage_perc` が本当の占有率シグナル**。`nvidia-smi` の memory.used は
  vLLM が起動時に pool 全体を確保するため、アイドルでも飽和でもほぼ一杯に見える
  (例: 97.9 GiB 中 ~63.8 GiB)。KV 圧力を nvidia-smi から推測してはいけない。
- running/waiting/KV のタイル表示は**直近 5 秒のピーク値**(`peak 5s` ラベル)。
  バッチ到着/排出で 1 秒単位に大きく振れる瞬時ゲージを、見やすさのために平滑化したもの。
  `/metrics` のポーリング自体は target ごとの専用スレッドが 2 秒周期で行う
  (kubectl 系の低速収集 ~13.5s/周とは分離。ピークを取り逃さないため)。
- kubectl の `Ready` ≠ サービング中。readiness probe が無い pod は重みロード中でも
  Ready になる。実際に応答するかは `/v1/models` の到達可否で判断する。
- SGLang の running ゲージは c=1 の連続負荷でも 0/1 を往復する(エンジン側の挙動)。
  瞬間値が 0 でも dashboard のバグではない。

## リポジトリ構成

```
server.py            # 収集 + 描画 + JSON API。全ロジックここ(約 95KB / stdlib のみ)
test_discovery.py    # --discover / イベント検出の plain-assert テスト(pytest 不要)
k8s/dashboard.yaml   # SA + RBAC + PVC + ConfigMap(entry) + Deployment + LB Service
```

## デプロイ(クラスタ内、推奨)

コードは ConfigMap 経由でマウントする方式(イメージをビルドしない)。
`python:3.12-slim` + 起動時に stdlib で kubectl を落とす slim な構成。

```bash
# 1) コードを ConfigMap に載せる
kubectl create configmap vllm-dashboard-code -n xresearch \
  --from-file=server.py=server.py --dry-run=client -o yaml | kubectl apply -f -

# 2) マニフェスト適用(args は環境に合わせて編集してから)
kubectl apply -f k8s/dashboard.yaml
kubectl rollout status deploy/vllm-dashboard -n xresearch --timeout=120s
kubectl get svc vllm-dashboard -n xresearch   # EXTERNAL-IP:17778 が URL
```

**コードを直した後のホット更新**(再ビルド不要、ただし rollout restart が必須。
ConfigMap の更新だけでは pod は再起動しない):

```bash
kubectl create configmap vllm-dashboard-code -n xresearch \
  --from-file=server.py=server.py --dry-run=client -o yaml | kubectl apply -f -
kubectl rollout restart deploy/vllm-dashboard -n xresearch
```

### マニフェストの設計上の注意(再作成前に読む)

- **ConfigMap に heredoc 入り Python を書かない**(YAML インデントが壊れる)。
  kubectl 取得スクリプトは `get-kubectl.py` という独立 key に分離済み。
- **`strategy: Recreate` 必須**: 履歴 PVC(`/data/history.jsonl`)は longhorn の RWO ボリューム。
  RollingUpdate だと新旧 pod がマウントを取り合ってデッドロックする。
- **RBAC は 2 段**: namespaced Role(pods / pods/log / pods/exec)+
  ClusterRole(nodes + `metrics.k8s.io/nodes`)。後者が無いと `kubectl top node` が
  取れず Node タイルだけ空になる。
- クラスタ内からエンジンを見る URL は **Service DNS**(`http://<svc>:8000`)を使う。
  MetalLB VIP ではない。
- `DSV41_METRICS_API_KEY` など API key が要る target 向けには Secret を
  `optional: true` で env 参照する例が yaml に入っている。Secret が無くても
  dashboard 自体は起動し、該当項目だけ `?` 表示になる。

## 監視対象の指定

```bash
python3 server.py \
  --pod-label 'vllm.xresearch.ai/name=qwen38-flash-wk3' \
  --namespace xresearch --node wk3 \
  --url http://vllm-qwen38-flash-wk3:8000 \
  --name qwen38-flash-next \
  --extra-target 'name=other,label=app=other-llm,url=http://other-svc:8000,node=wk2'
```

- `--pod-label` か `--pod-pattern`(pod 名の部分一致)のどちらかが必須。
  複数ヒット時は **GPU を要求している pod 優先、同格なら新しい方**。
  pattern 一致は `status.phase=Running` に限定される(完了済み Job を誤追尾しない)。
- `--extra-target` は `key=value` のカンマ区切りで繰り返し指定。
  `name=` 必須、`label=`(または `pattern=`)+ `url=` 必須、`node=`/`ns=` は
  主 target の値を継承。
- `--node` / `--url` は pod が見つからない間のフォールバック表示。
  pod が見つかれば実際の `.spec.nodeName` と pod IP に自動で切り替わる。

### `--discover`(自動検出、推奨)

`--discover --discover-namespace xresearch` を付けると、15 秒ごとに
namespace 内の pod を走査し、**LLM をサービングしている pod ごとに tab を自動生成**
する。新しいモデルがデプロイされると自動で tab が増え、pod が消えてから
`--discover-grace-min`(デフォルト 30 分)後に tab が消える。yaml の args を
いじる必要がなくなる。

「LLM pod」とみなす条件(Running かつ podIP あり、のいずれか):

1. 候補ポート(`/port` ラベル、`--port N`、containerPort、8000/8010/8080/8021/30000)への
   プローブで `/metrics` に `vllm:`/`sglang:`/`llamacpp:` 系メトリクス or Strata JSON、
   または無認証で返る `/v1/models` が得られる。
2. `nvidia.com/gpu` を要求していて、イメージ/コマンドにエンジン名
   (`vllm serve` / `sglang.launch_server` / `llama-server` / `strata` 等)が見える
   —— 重みロード中でポート未 open でも tab が立つ。

pod ラベルでの上書き: `llm-dashboard.xresearch.ai/ignore=true`(表示しない)、
`…/port=<n>`、`…/name=<tab名>`。
静的 target が既に追っている pod は二重に検出されない。`kubectl get pods` が
失敗した周は丸ごとスキップされ、「一覧取得失敗 = 全 pod 消失」とは誤認しない。

## API(スクリプトから使う)

```bash
curl -s http://<host>:17778/api/status | python3 -m json.tool   # 現在値スナップショット
curl -s 'http://<host>:17778/api/history?target=<tab>&hours=6'  # 履歴(JSONL 由来)
curl -s 'http://<host>:17778/api/events?limit=50'               # 変更イベント
```

- `/api/status` のトップレベル(`pod_name`/`vllm`/`gpus`…)は主 target のミラー。
  特定 target は `.targets["<name>"].vllm.kv_cache_usage_perc` のように読む。
- `targets[x].engine` に `vllm`/`sglang`/`llamacpp`/`strata` が入る
  (`/metrics` の prefix で毎周判定;`/metrics` 未提供のときは起動ログから推測し pod 名でキャッシュ)。
- 履歴は `--history-file`(JSONL、`--history-days` 日でローテート)に永続化。
  running/waiting/kv は低速収集 2 点間の**ピーク値**を記録する
  (2026-10-02 より前の旧ポイントは瞬時値で、意味が少し違う)。
- イベントは history-file と同じディレクトリの `events.jsonl` に永続化。
  2 連続周で確認してから記録するため、kubectl/HTTP の一過性エラーは拾わない。

## 運用・検証

```bash
kubectl logs -n xresearch deploy/vllm-dashboard --tail=20
curl -s http://192.168.30.138:17778/api/status | python3 -m json.tool | head
```

各収集源は独立に失敗するので、どこか 1 ブロックだけ空のときは該当ソース
(kubectl exec / metrics / top)を個別に疑う。

| 症状 | 原因と対処 |
|---|---|
| `no pod found` | selector/namespace 違い。`kubectl get pods -n <ns> --show-labels` で確認し `--pod-pattern` へ |
| GPU 欄が出ない | `--no-gpus` 指定中、コンテナに `nvidia-smi` が無い、または exec が RBAC で拒否 |
| JSON に `vllm.error` | `--url` に到達できていない。ローカル実行なら `kubectl port-forward` して `--url http://localhost:8000` |
| `Address already in use` | 旧インスタンス生存: `lsof -ti :<port> \| xargs kill` |
| Model 行が `?` | `/v1/models` が `--api-key` 付き(401)。Secret を dashboard に env で渡すか、SGLang なら起動ログ `server_args` からのフォールバックが働く |
| 履歴・イベントが消える | `--history-file` を PVC 上のパスに向けていない、または local 実行で nohup せずセッション終了で殺された |

## テスト

```bash
python3 test_discovery.py   # plain assert、依存なし。"all assertions passed" で OK
```

## 既知の制限(2026-11 時点)

- 自動検出の遅延はスキャン間隔 15s + 1 収集周期程度。`Pending` の pod は
  `Running` になるまで出ない。
- ローリング更新中は稀に `pod replaced` でなく `pod gone` + `pod up` の
  2 イベントに分かれることがある(tab と履歴は継続する)。
- discovery の Role は `xresearch` のみ。別 namespace をスキャンするには
  該当 namespace への Role 追加と `--discover-namespace` が必要
  (現行 yaml の `rh-qwen38-27b-wk4` は `ns=default` で権限がなく、tab が
  `no pod found` のままになりがち——既知事項)。
- `DSV41_METRICS_API_KEY` Secret はデプロイ側の key 再生成で腐りうる。
  `/metrics` には key が不要なので KV/requests/GPU には影響しない。

## ローカル実行(クラスタへの書き込み不可・ちょっと見たいだけのとき)

```bash
nohup python3 server.py \
  --pod-label 'vllm.xresearch.ai/name=qwen38-flash-wk3' \
  --namespace xresearch --node wk3 \
  --url http://192.168.30.127:8000 \
  --port 17778 --title 'LLM Monitor' > server.log 2>&1 &
```

エージェントセッションのバックグラウンドタスクではなく `nohup`(または
tmux/systemd)で起動すること。セッション終了で黙って殺される。
`0.0.0.0` にバインドするので、別ホストからは
`ssh -N -L 17778:localhost:17778 <host>` で届く。
