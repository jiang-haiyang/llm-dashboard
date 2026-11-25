#!/usr/bin/env python3
"""Live monitoring dashboard for one or more vLLM pods running on Kubernetes.

Pure stdlib (no pip installs). One process: a collector thread polling
kubectl + the vLLM HTTP endpoints for every configured target, plus an HTTP
server exposing a dark-themed dashboard and a JSON API.

Single target (unchanged from earlier versions):
    python3 server.py --pod-label 'app=vllm' --namespace xresearch --port 17778

Multiple targets (e.g. a 4-GPU deployment being A/B'd against a 2x TP2 split
across two pods) — add one --extra-target per additional pod:
    python3 server.py --pod-label 'vllm.xresearch.ai/name=qwen3-8-flash-next-fp8' \\
      --namespace xresearch --node wk5 --url http://vllm-qwen3-8-flash-next-fp8:8000 \\
      --extra-target 'name=tp2-a,label=vllm.xresearch.ai/name=qwen38-tp2-a,url=http://vllm-qwen38-tp2-a:8000,node=wk5' \\
      --extra-target 'name=tp2-b,label=vllm.xresearch.ai/name=qwen38-tp2-b,url=http://vllm-qwen38-tp2-b:8000,node=wk5'

The --pod-label/--pod-pattern/--node/--url/--namespace flags always define the
first ("primary") target — its name defaults to "default" (--name to rename).
With a single target the page renders exactly as before (no tab bar). With
more than one, a tab strip appears so a target can be selected and monitored
independently — each has its own pod/GPU/vLLM-metrics/history stream, since
two pods never share the same physical GPUs.

Every option has a sane default except the pod selector; see --help.
"""
import argparse
import collections
import json
import math
import os
import re
import subprocess
import threading
import time
import urllib.parse
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

state_lock = threading.Lock()
state = {"error": "not yet collected"}

# time-series history: compact samples, newest last, bounded by maxlen.
# Shared across all targets; each point carries a "target" key so a single
# JSONL file (and one in-memory deque) holds every target's stream.
history_lock = threading.Lock()
history = collections.deque()
_hist_path = ""
PRIMARY_NAME = "default"  # set for real at startup from TARGETS[0]["name"]


def run(cmd, timeout=8):
    try:
        r = subprocess.run(cmd, capture_output=True, text=True, timeout=timeout)
        return r.stdout.strip()
    except Exception as e:
        return f"__ERR__{e}"


def get_pod_name(namespace, pod_label, pod_pattern):
    cmd = ["kubectl", "get", "pods", "-n", namespace]
    if pod_label:
        cmd += ["-l", pod_label]
    if pod_pattern:
        # client-side substring match; label selectors can't express this.
        # Restricted to Running pods: a broad prefix (e.g. "dsv41-") also
        # matches one-off Job pods from the same project (checkpoint
        # downloads, image-inspect/import) that finish and sit around as
        # Completed forever -- without this filter, one of those can outrank
        # the actual serving pod and get "tracked" instead of it.
        cmd += ["--field-selector", "status.phase=Running"]
        # A broad prefix also matches *non-serving* Running pods of the same
        # project (e.g. dsv41-monitor, a CPU-only metrics collector that was
        # started 2026-10-07 and, sorting first by name, silently replaced the
        # real serving pod on this dashboard). Rank candidates: pods that
        # request GPUs first (the serving engine), newest first among those;
        # everything else only as a fallback.
        out = run(cmd + ["--no-headers", "-o",
                         "custom-columns=NAME:.metadata.name,"
                         "GPU:.spec.containers[0].resources.limits.nvidia\\.com/gpu,"
                         "CREATED:.metadata.creationTimestamp"])
        if out.startswith("__ERR__") or not out:
            return None
        cands = []
        for line in out.splitlines():
            parts = line.split()
            if len(parts) < 3 or pod_pattern not in parts[0]:
                continue
            has_gpu = parts[1] not in ("<none>", "0")
            cands.append((has_gpu, parts[2], parts[0]))
        if not cands:
            return None
        # ISO timestamps sort lexicographically; GPU pods first, newest first
        cands.sort(key=lambda c: (c[0], c[1]), reverse=True)
        return cands[0][2]
    cmd += ["--sort-by=.metadata.creationTimestamp",
            "-o", "jsonpath={.items[-1:].metadata.name}"]
    out = run(cmd)
    if out.startswith("__ERR__") or not out:
        return None
    return out


def get_exact_pod(namespace, name):
    """Auto-discovered targets are bound to one concrete pod: return its name
    while it is Running, else None (discovery re-binds the target on rollout)."""
    out = run(["kubectl", "get", "pod", name, "-n", namespace, "--no-headers",
               "-o", "custom-columns=NAME:.metadata.name,PHASE:.status.phase"])
    parts = out.split()
    return name if len(parts) >= 2 and parts[1] == "Running" else None


def get_pod_info(namespace, pod):
    out = run(["kubectl", "get", "pod", pod, "-n", namespace, "-o", "json"])
    if out.startswith("__ERR__") or not out:
        return {}
    try:
        d = json.loads(out)
        cs = (d.get("status", {}).get("containerStatuses") or [{}])[0]
        return {
            "name": pod,
            "phase": d.get("status", {}).get("phase"),
            "ready": cs.get("ready", False),
            "restarts": cs.get("restartCount", 0),
            "startTime": d.get("status", {}).get("startTime"),
            "podIP": d.get("status", {}).get("podIP"),
            "nodeName": d.get("spec", {}).get("nodeName"),
            # a fast-moving parameter sweep can name pods faster than anyone
            # updates a static --extra-target list -- this label is the one
            # stable, human-legible "which variant is this" signal, so a
            # --pod-pattern target (matching many possible names) can still
            # show which one it actually found.
            "variant": (d.get("metadata", {}).get("labels") or {}).get("dsv41.xresearch.ai/name"),
        }
    except Exception:
        return {}


def get_node_info(node):
    if not node:
        return {}
    out = run(["kubectl", "get", "node", node, "-o", "json"])
    if out.startswith("__ERR__") or not out:
        return {}
    try:
        d = json.loads(out)
        conds = {c["type"]: c for c in d.get("status", {}).get("conditions", [])}
        ready = conds.get("Ready", {})
        return {
            "ready": ready.get("status") == "True",
            "lastHeartbeat": ready.get("lastHeartbeatTime"),
        }
    except Exception:
        return {}


def get_node_mem(node):
    if not node:
        return None
    out = run(["kubectl", "top", "node", node, "--no-headers"])
    if out.startswith("__ERR__") or not out:
        return None
    parts = out.split()
    # cpu(3) memory(2) pods(2) -> used is index 3, percent index 4
    if len(parts) >= 5:
        return {"used": parts[3], "percent": parts[4]}
    return None


def get_pod_mem(namespace, pod):
    """The pod's own cgroup memory vs its limit, plus the host's MemAvailable.

    Read through `kubectl exec` (already granted for nvidia-smi) because the
    ServiceAccount has no metrics.k8s.io/pods access. memory.current also counts
    tmpfs pages charged to the pod (emptyDir medium: Memory) -- that is the point:
    the wk4 Strata pod keeps its 103 GiB Engram in such a tmpfs under a 124Gi
    limit, so "pod used vs limit" and the host's MemAvailable are the two numbers
    that say how close it is to an OOM kill or to squeezing its neighbours.
    /proc/meminfo inside a container shows the host's values (no lxcfs here)."""
    out = run(["kubectl", "exec", "-n", namespace, pod, "--", "sh", "-c",
               "cat /sys/fs/cgroup/memory.current /sys/fs/cgroup/memory.max; "
               "grep -E '^(MemTotal|MemAvailable):' /proc/meminfo"])
    if out.startswith("__ERR__") or not out:
        return None
    lines = out.split()
    try:
        res = {"used": int(lines[0]),
               "limit": None if lines[1] == "max" else int(lines[1])}
        kv = dict(zip(lines[2::3], lines[3::3]))
        if "MemAvailable:" in kv:
            res["host_available"] = int(kv["MemAvailable:"]) * 1024
        if "MemTotal:" in kv:
            res["host_total"] = int(kv["MemTotal:"]) * 1024
        return res
    except (ValueError, IndexError):
        return None


def get_gpu_stats(cfg, namespace, pod):
    """Requires nvidia-smi inside the container and a GPU on the node.

    Index is container-local (each pod only sees the GPUs assigned to it, so
    two pods both report "GPU 0" for their own first device — the dashboard
    scopes GPU rows per target, never merges indices across targets).
    """
    if not cfg.gpus:
        return []
    smi = cfg.nvidia_smi or "nvidia-smi"
    # power/temperature/fan matter for thermal and acoustic investigations:
    # a card drawing the same watts as its neighbours but running much hotter
    # is a cooling problem, and that only shows up if power is recorded too.
    fields = ("index,memory.used,memory.total,utilization.gpu,"
              "power.draw,power.limit,temperature.gpu,fan.speed,clocks.sm")
    out = run(["kubectl", "exec", "-n", namespace, pod, "--",
               smi, f"--query-gpu={fields}", "--format=csv,noheader,nounits"])
    if out.startswith("__ERR__") or not out:
        return []

    def num(v, cast=int):
        """nvidia-smi reports [N/A] for unsupported fields on some cards;
        return None rather than discarding the whole GPU row."""
        try:
            return cast(v)
        except (ValueError, TypeError):
            return None

    gpus = []
    for line in out.splitlines():
        parts = [p.strip() for p in line.split(",")]
        if len(parts) < 4:
            continue
        mem_used, mem_total, util = (num(parts[1]), num(parts[2]), num(parts[3]))
        if mem_used is None or mem_total is None:
            continue
        g = {"index": parts[0], "mem_used": mem_used,
             "mem_total": mem_total, "util": util}
        if len(parts) >= 9:
            g.update({"power": num(parts[4], float), "power_limit": num(parts[5], float),
                      "temp": num(parts[6]), "fan": num(parts[7]),
                      "clock_sm": num(parts[8])})
        gpus.append(g)
    return gpus


_llamacpp_prev = {}   # url -> (time, tokens_predicted_total, prompt_tokens_total) from the previous poll


def get_vllm_metrics(url, api_key=None):
    # SGLang's own /metrics does NOT require the server's --api-key (verified directly:
    # 200 with or without an Authorization header) -- api_key is accepted here anyway,
    # unused by SGLang targets, so a future vLLM target that DOES gate /metrics keeps
    # working without another code change.
    headers = {"Authorization": f"Bearer {api_key}"} if api_key else {}
    try:
        req = urllib.request.Request(f"{url}/metrics", headers=headers)
        with urllib.request.urlopen(req, timeout=4) as r:
            text = r.read().decode()
    except Exception as e:
        return {"error": str(e)}
    metrics = {}
    if text.lstrip().startswith("{"):
        # Strata (ds4 engine) serves a JSON /metrics, not Prometheus text.
        try:
            d = json.loads(text)
            live, eng = d.get("live") or {}, d.get("engine") or {}
            ctx = eng.get("context") or eng.get("max_context") or 0
            held = sum((s_.get("held_tokens") or 0) for s_ in live.get("slots") or [])
            metrics.update({
                "engine": "strata",
                "running": float(live.get("running") or 0),
                "waiting": float((live.get("waiting") or 0) + (live.get("queued") or 0)),
                "kv_cache_usage_perc": (held / ctx) if ctx else 0.0,
                "kv_cache_size_tokens": ctx,
                "gen_throughput_tok_s": live.get("tok_s"),
                "parallel": live.get("parallel"),
                "expert_slots": eng.get("expert_slots"),
                "cpu_experts": eng.get("cpu_experts"),
                "kv_dtype": eng.get("kv"),
            })
        except Exception as e:
            return {"error": "strata metrics parse: %s" % e}
        return metrics

    if "\nllamacpp:" in "\n" + text:
        # llama.cpp llama-server (--metrics): unlabeled Prometheus gauges/counters.
        # Throughput comes from counter deltas between our own polls (its
        # *_tokens_seconds gauges are per-request speeds, not system throughput);
        # KV fill comes from /slots (n_ctx, tokens held per busy slot), since
        # llama.cpp exports no KV-usage metric.
        vals = {}
        for line in text.splitlines():
            if line.startswith("llamacpp:"):
                try:
                    k, v = line.split(" ", 1)
                    vals[k[len("llamacpp:"):]] = float(v)
                except ValueError:
                    pass
        metrics.update({
            "engine": "llamacpp",
            "running": vals.get("requests_processing", 0.0),
            "waiting": vals.get("requests_deferred", 0.0),
        })
        now = time.time()
        prev = _llamacpp_prev.get(url)
        _llamacpp_prev[url] = (now, vals.get("tokens_predicted_total"), vals.get("prompt_tokens_total"))
        if prev and prev[1] is not None and now > prev[0]:
            dt = now - prev[0]
            gen = (vals.get("tokens_predicted_total", 0) - prev[1]) / dt
            pre = (vals.get("prompt_tokens_total", 0) - (prev[2] or 0)) / dt
            if gen >= 0:
                metrics["gen_throughput_tok_s"] = gen
            if pre >= 0:
                metrics["prompt_throughput_tok_s"] = pre
        try:
            with urllib.request.urlopen(urllib.request.Request(f"{url}/slots", headers=headers), timeout=4) as r:
                slots = json.loads(r.read().decode())
            n_ctx = max((s_.get("n_ctx") or 0) for s_ in slots) if slots else 0
            held = sum(int(s_.get("n_past") or s_.get("n_tokens") or 0) for s_ in slots if s_.get("is_processing"))
            metrics["parallel"] = len(slots)
            if n_ctx:
                metrics["kv_cache_size_tokens"] = n_ctx
                metrics["kv_cache_usage_perc"] = held / n_ctx
        except Exception:
            pass
        return metrics

    def scalar(prefixes, key):
        # Try each candidate prefix in order (vLLM's `vllm:*` naming first, then
        # SGLang's own `sglang:*` naming -- the two frameworks expose the same
        # concept under different metric names, confirmed directly against a live
        # SGLang /metrics response on 2026-09-26, not assumed). A labeled metric
        # SGLang reports once per TP rank (one line per tp_rank=N); every rank
        # reports the same scheduler-level value in this deployment's TP4 setup, so
        # taking the first match is a reasonable dashboard-level simplification,
        # not a claim that per-rank values always agree in every possible topology.
        if isinstance(prefixes, str):
            prefixes = [prefixes]
        for line in text.splitlines():
            if any(line.startswith(p) for p in prefixes):
                try:
                    metrics[key] = float(line.rsplit(" ", 1)[1])
                except (ValueError, IndexError):
                    pass
                return

    # Gauge values carry a label set, so match the metric name prefix only.
    scalar(["vllm:num_requests_running{", "sglang:num_running_reqs{"], "running")
    scalar(["vllm:num_requests_waiting{", "sglang:num_queue_reqs{"], "waiting")
    scalar(["vllm:kv_cache_usage_perc{", "sglang:token_usage{"], "kv_cache_usage_perc")
    # SGLang-only extras with no vLLM equivalent in this dashboard's existing schema --
    # additive, does not change behavior for a vllm: target that lacks them.
    scalar("sglang:cache_hit_rate{", "cache_hit_rate")
    scalar("sglang:gen_throughput{", "gen_throughput_tok_s")
    scalar("sglang:kv_cache_memory_usage_gb{", "kv_cache_memory_usage_gb")
    # SGLang's KV pool size (tokens) -- the vllm:cache_config_info equivalent.
    scalar("sglang:max_total_num_tokens{", "kv_cache_size_tokens")
    # Hybrid-SWA models (DeepSeek V4.1) have TWO pools: the huge full-attention
    # pool and a tiny sliding-window pool (26112 tokens/rank on wk2). token_usage
    # tracks the tighter one, so the headline KV% mostly reflects the SWA pool --
    # expose both so a 3.1M-token "kv_pool" doesn't read as the real capacity.
    scalar("sglang:full_token_usage{", "full_token_usage")
    scalar("sglang:swa_token_usage{", "swa_token_usage")
    scalar("sglang:max_total_num_tokens_swa{", "swa_pool_tokens")
    # Engine auto-detection: whichever framework's metric namespace is present
    # wins. Decided from the data actually served, not from a flag, so a target
    # flipping vLLM <-> SGLang between deployments (wk2 has done both) needs no
    # config change.
    n_sgl = sum(1 for l in text.splitlines() if l.startswith("sglang:"))
    n_vllm = sum(1 for l in text.splitlines() if l.startswith("vllm:"))
    if n_sgl or n_vllm:
        metrics["engine"] = "sglang" if n_sgl > n_vllm else "vllm"
    for line in text.splitlines():
        if line.startswith("vllm:cache_config_info{"):
            labels = line.split("{", 1)[1].split("}", 1)[0]
            for kv in labels.split(","):
                for field in ("kv_cache_size_tokens", "kv_cache_max_concurrency",
                              "gpu_memory_utilization", "num_gpu_blocks"):
                    if kv.startswith(field + "="):
                        metrics[field] = kv.split("=", 1)[1].strip('"')
    return metrics


def get_vllm_model(url, api_key=None):
    # Unlike /metrics, SGLang's /v1/models IS behind the server's --api-key (confirmed:
    # 401 unauthenticated, 200 with the correct Bearer token) -- this is the one call
    # that actually needs a credential.
    headers = {"Authorization": f"Bearer {api_key}"} if api_key else {}
    try:
        req = urllib.request.Request(f"{url}/v1/models", headers=headers)
        with urllib.request.urlopen(req, timeout=4) as r:
            d = json.loads(r.read().decode())
            data = d.get("data") or []
            if data:
                return {"id": data[0].get("id"),
                        "max_model_len": data[0].get("max_model_len")
                        or (data[0].get("meta") or {}).get("n_ctx")}
    except Exception:
        pass
    return {}


# Our own collector polls /metrics and /v1/models every cycle to detect if a
# target ever gains --enable-metrics / an accessible API key. On SGLang pods
# that lack them (all dsv41-stage* targets today) these always fail the same
# way -- 404 (no such route) / 401 (no key) -- and being self-inflicted,
# constant, and HTTP/1.1-shaped, they pass the log filter below and drown out
# any real activity within a couple of poll cycles. Strip this specific noise
# rather than real 4xx traffic from anyone else.
# The collector's own probes (and its 2s /metrics poller) -- any status. Only 404/401 were filtered until 11-12, which
# was enough while the engines answered those probes with errors; the wk5 vLLM answers 200, and its probe lines then
# filled the whole Recent activity panel.
_SELF_PROBE_NOISE = ('"GET /metrics HTTP/1.1"', '"GET /v1/models HTTP/1.1"', '"GET /health HTTP/1.1"')


def get_recent_logs(namespace, pod, n=25):
    # Read well past n: on a quiet engine most raw lines are probe noise that gets dropped below.
    out = run(["kubectl", "logs", pod, "-n", namespace, "--tail", str(n * 20)])
    if out.startswith("__ERR__"):
        return [f"(log fetch error: {out})"]
    lines = [l for l in out.splitlines() if not any(p in l for p in _SELF_PROBE_NOISE)]
    keep = [l for l in lines
            if ("HTTP/1.1" in l or "loggers.py" in l
                or "Decode batch" in l or "Prefill batch" in l  # SGLang engine stats
                or "ERROR" in l or "WARNING" in l)]
    keep = keep[-n:] if keep else lines[-n:]
    # During a quiet stretch (e.g. checkpoint loading, no requests yet) every
    # recent line can be a "Loading … shards: NN%" progress line that matches
    # none of the filters above — `keep` then holds only OLD matches from
    # before the quiet stretch started, so the panel looks frozen on stale
    # warnings while the pod is actually still moving. Always pin the true
    # last raw line so current state stays visible even then.
    if lines and (not keep or keep[-1] != lines[-1]):
        keep = (keep[-(n - 1):] if len(keep) >= n else keep) + [lines[-1]]
    return keep


def guess_engine_from_logs(lines):
    """Fallback when /metrics is unreachable (still loading / metrics off):
    each framework's log lines are unmistakable."""
    text = "\n".join(lines)
    if "sglang" in text or "sgl-workspace" in text or "Decode batch" in text:
        return "sglang"
    if "llama-server" in text or "llama_model_loader" in text or "load_model: loading model" in text:
        return "llamacpp"
    if "vllm" in text or "EngineCore" in text or "loggers.py" in text:
        return "vllm"
    return None


_engine_cache = {}            # pod name -> "vllm" | "sglang"
_model_from_logs_cache = {}   # pod name -> {"id":..., "max_model_len":...}


def get_model_from_logs(namespace, pod):
    """SGLang prints its full server_args at startup. When /v1/models is gated
    behind an --api-key we don't have (stale/missing Secret), recover the
    served model name and context length from there instead. Cached per pod
    name -- startup args never change for the life of a pod."""
    if pod in _model_from_logs_cache:
        return _model_from_logs_cache[pod]
    out = run(["kubectl", "logs", pod, "-n", namespace, "--limit-bytes", "400000"])
    if out.startswith("__ERR__"):
        return {}
    m = re.search(r"'server_args'|server_args=\{", out)
    res = {}
    if m:
        blob = out[m.start():m.start() + 6000]
        name = (re.search(r"'served_model_name': '([^']*)'", blob)
                or re.search(r"'model_path': '([^']*)'", blob))
        ctx = re.search(r"'context_length': (\d+)", blob)
        if name:
            res = {"id": name.group(1),
                   "max_model_len": int(ctx.group(1)) if ctx else None,
                   "source": "server_args"}
    if res:  # don't cache misses: the line may simply not be printed yet
        _model_from_logs_cache[pod] = res
    return res


def load_history(path, maxlen):
    """Seed the in-memory deque from the on-disk JSONL so a restart keeps history."""
    if not path or not os.path.exists(path):
        return
    try:
        with open(path) as f:
            lines = f.readlines()
    except Exception as e:
        print(f"history load skipped: {e}")
        return
    # keep only the tail we can hold in memory; the file stays full on disk
    with history_lock:
        for line in lines[-maxlen:]:
            line = line.strip()
            if not line:
                continue
            try:
                point = json.loads(line)
            except Exception:
                continue
            # older single-target files have no "target" key — attribute
            # them to the primary target so existing history keeps showing
            point.setdefault("target", PRIMARY_NAME)
            history.append(point)


def record_sample(snapshot, target_name):
    """Reduce one target's snapshot to a compact point and append to memory + JSONL."""
    ts = snapshot.get("timestamp")
    v = snapshot.get("vllm") or {}
    pk = snapshot.get("vllm_peak") or {}
    gpus = snapshot.get("gpus") or []
    point = {
        "t": ts,
        "target": target_name,
        # peak since the previous sample when the fast poller saw one (an
        # instantaneous gauge every ~13s would miss bursts), else the point value
        "running": pk.get("running", v.get("running")),
        "waiting": pk.get("waiting", v.get("waiting")),
        "kv": pk.get("kv", v.get("kv_cache_usage_perc")),
        # per-GPU arrays line up by position; empty when GPU collection off
        "gpu_util": [g.get("util") for g in gpus],
        "gpu_mem": [round(g["mem_used"] / g["mem_total"] * 100, 1)
                    if g.get("mem_total") else None for g in gpus],
        "gpu_power": [g.get("power") for g in gpus],
        "gpu_temp": [g.get("temp") for g in gpus],
        "gpu_fan": [g.get("fan") for g in gpus],
    }
    with history_lock:
        history.append(point)
        if not _hist_path:
            return
        f = getattr(record_sample, "_fh", None)
        if f is None:
            try:
                f = record_sample._fh = open(_hist_path, "a")
            except Exception as e:
                print(f"history write disabled: {e}")
                return
        try:
            f.write(json.dumps(point) + "\n")
            f.flush()
        except Exception:
            pass


def rotate_history(max_days):
    """Drop file lines older than max_days; called once at startup for a cheap bound."""
    if not _hist_path or not os.path.exists(_hist_path) or not max_days:
        return
    cutoff = time.time() - max_days * 86400
    try:
        with open(_hist_path) as f:
            keep = []
            for line in f:
                s = line.strip()
                if not s:
                    continue
                try:
                    if json.loads(s).get("t", 0) >= cutoff:
                        keep.append(line)
                except Exception:
                    continue
        tmp = _hist_path + ".tmp"
        with open(tmp, "w") as f:
            f.writelines(keep)
        os.replace(tmp, _hist_path)
    except Exception as e:
        print(f"history rotate skipped: {e}")


def get_history(query):
    """Serve one target's history points, downsampled to the last `hours` window."""
    # self.path arrives as "/api/history?hours=6" — strip the path before
    # parse_qs, or the key parses as "/api/history?hours" and every range
    # silently falls back to the full dataset (window buttons look dead)
    if "?" in query:
        query = query.split("?", 1)[1]
    q = urllib.parse.parse_qs(query)
    hours = None
    try:
        if "hours" in q:
            hours = float(q["hours"][0])
    except (ValueError, IndexError):
        hours = None
    target = (q.get("target") or [PRIMARY_NAME])[0]
    with history_lock:
        pts = [p for p in history if p.get("target", PRIMARY_NAME) == target]
    if hours is not None and pts:
        cutoff = pts[-1]["t"] - hours * 3600
        pts = [p for p in pts if p["t"] >= cutoff]
    # cap point count for the browser: bucket if too dense. Aggregate per
    # signal type, because they mean different things:
    #   running/waiting/kv are event spikes — a 15s waiting=7 burst averaged
    #     into a 12-min bucket vanishes (that flattening was the original bug),
    #     so keep the max.
    #   gpu_util/gpu_mem are intensities — max saturates every busy bucket to
    #     99 and a single transient sample (or a pre-restart low) pins the
    #     whole line, so average them instead.
    max_pts = 600
    if len(pts) > max_pts:
        bucket = math.ceil(len(pts) / max_pts)
        out = []
        for i in range(0, len(pts), bucket):
            grp = pts[i:i + bucket]
            def peak(key):
                vals = [g[key] for g in grp if g.get(key) is not None]
                return max(vals) if vals else None
            def mean_arr(key):
                cols = [g.get(key) or [] for g in grp]
                n = max((len(c) for c in cols), default=0)
                res = []
                for j in range(n):
                    vals = [c[j] for c in cols if j < len(c) and c[j] is not None]
                    res.append(round(sum(vals) / len(vals), 1) if vals else None)
                return res
            out.append({
                "t": grp[len(grp) // 2]["t"],
                "running": peak("running"), "waiting": peak("waiting"),
                "kv": peak("kv"), "gpu_util": mean_arr("gpu_util"),
                "gpu_mem": mean_arr("gpu_mem"),
                "gpu_power": mean_arr("gpu_power"),
                "gpu_temp": mean_arr("gpu_temp"),
                "gpu_fan": mean_arr("gpu_fan"),
            })
        pts = out
    return {"points": pts, "count": len(pts),
            "window_h": round((pts[-1]["t"] - pts[0]["t"]) / 3600, 2) if pts else 0}


# ---- fast /metrics poller -------------------------------------------------
# The slow collector (kubectl get/exec/logs/top for every target) takes ~13s per
# cycle, and /metrics used to be read once at the end of it. SGLang/vLLM running/
# waiting/throughput are instantaneous gauges, so one stale point per 13s lagged
# the real load and missed concurrency bursts entirely (measured: engine at 8
# running, dashboard showing 3-4). So /metrics gets its own 2s loop per target
# (plain HTTP, no kubectl); the slow loop only tells it where each target is.
_fast_url = {}        # target name -> metrics base URL, or None when no pod
_live = {}            # target name -> {"vllm", "ts", "peak"}
_live_lock = threading.Lock()
FAST_INTERVAL = 2
TILE_PEAK_WINDOW = 5   # seconds; tiles show the peak over this window, not the instantaneous gauge
_METRICS_KEY = os.environ.get("DSV41_METRICS_API_KEY") or None


def fast_metrics_loop(name):
    while True:
        url = _fast_url.get(name)
        if url:
            m = get_vllm_metrics(url, _METRICS_KEY)
            now = time.time()
            with _live_lock:
                cur = _live.setdefault(name, {"peak": {}, "recent": collections.deque(maxlen=64)})
                cur["vllm"], cur["ts"] = m, now
                if "error" not in m:
                    cur["recent"].append((now, m.get("running"), m.get("waiting"),
                                          m.get("kv_cache_usage_perc")))
                    pk = cur["peak"]
                    for k, src in (("running", "running"), ("waiting", "waiting"),
                                   ("kv", "kv_cache_usage_perc")):
                        if m.get(src) is not None:
                            pk[k] = max(pk.get(k, m[src]), m[src])
        else:
            with _live_lock:
                _live.pop(name, None)
        time.sleep(FAST_INTERVAL)


def take_peak(name):
    """Peak running/waiting/kv seen since the last call (history samples use
    this so a burst between two slow cycles still shows up)."""
    with _live_lock:
        cur = _live.get(name)
        if not cur:
            return {}
        pk, cur["peak"] = cur["peak"], {}
        return pk


def overlay_live(st):
    """Return a copy of the status payload with fresh /metrics merged in."""
    now = time.time()
    out = dict(st)
    tg = {}
    with _live_lock:
        live = {k: dict(v, recent=list(v.get("recent", ()))) for k, v in _live.items()}
    for name, t in (st.get("targets") or {}).items():
        l = live.get(name)
        if l and now - l.get("ts", 0) < 10 and "vllm" in l and "error" not in l["vllm"]:
            v = dict(l["vllm"])
            # Tiles show the peak of the last TILE_PEAK_WINDOW seconds: the engine's
            # running/waiting gauges swing within ~1s as a batch arrives and drains,
            # so an instantaneous read flickers (and lags a 2s poll) during bursts.
            win = [r for r in l["recent"] if now - r[0] <= TILE_PEAK_WINDOW]
            for i, key in ((1, "running"), (2, "waiting"), (3, "kv_cache_usage_perc")):
                vals = [r[i] for r in win if r[i] is not None]
                if vals:
                    v[key] = max(vals)
            v["peak_window_s"] = TILE_PEAK_WINDOW
            t = dict(t, vllm=v, metrics_ts=l["ts"])
            if l["vllm"].get("engine"):
                t["engine"] = l["vllm"]["engine"]
        tg[name] = t
    out["targets"] = tg
    primary = tg.get((st.get("target_order") or [None])[0])
    if primary:
        for k in ("vllm", "engine"):
            if k in primary:
                out[k] = primary[k]
    return out


def collect_target(cfg, target, node_cache):
    namespace = target["namespace"]
    if target.get("pod_exact"):
        pod = get_exact_pod(namespace, target["pod_exact"])
    else:
        pod = get_pod_name(namespace, target["pod_label"], target["pod_pattern"])
    snap = {"timestamp": time.time(), "pod_name": pod, "name": target["name"]}
    if target.get("dynamic"):
        snap["dynamic"] = True
        snap["discovered_at"] = target.get("discovered_at")
        snap["gone_since"] = target.get("gone_since")
    url = target["url"]
    node = target["node"]  # configured default; overridden below if a pod is actually found
    if pod:
        snap["pod"] = get_pod_info(namespace, pod)
        snap["gpus"] = get_gpu_stats(cfg, namespace, pod)
        snap["pod_mem"] = get_pod_mem(namespace, pod)
        snap["logs"] = get_recent_logs(namespace, pod, cfg.logs)
        # A --pod-pattern target matches a whole family of differently-named
        # pods (e.g. a parameter sweep that mints a new dsv41-<variant>
        # Service for every run) -- there is no single static URL for "the"
        # match. Hit the actually-found pod's own IP instead of the
        # configured URL's host, keeping only its port, so this keeps
        # working for a variant that didn't exist when --extra-target was
        # last edited.
        pod_ip = snap["pod"].get("podIP")
        if pod_ip:
            port = urllib.parse.urlsplit(url).port or 80
            url = f"http://{pod_ip}:{port}"
        # Same reasoning for the node: the whole campaign relocated from wk5
        # to wk2 once already (wk5 went NotReady), so trust the pod's own
        # .spec.nodeName over the --node flag whenever we actually have a
        # live pod to ask -- --node then only matters as a last-known-node
        # fallback while no pod is found at all.
        if snap["pod"].get("nodeName"):
            node = snap["pod"]["nodeName"]
    snap["node_name"] = node
    if node:
        # multiple targets often share one node (e.g. two TP2 pods on the
        # same host) — reuse one `kubectl get node`/`top node` per cycle
        if node not in node_cache:
            node_cache[node] = {"node": get_node_info(node), "node_mem": get_node_mem(node)}
        snap["node"] = node_cache[node]["node"]
        snap["node_mem"] = node_cache[node]["node_mem"]
    else:
        snap["node"] = {}
        snap["node_mem"] = None
    # Sourced from a k8s Secret via env var (see k8s/dashboard.yaml's secretKeyRef) --
    # never hardcoded, never logged, never printed. Empty/unset means "no key
    # available", which both functions already handle (unauthenticated request,
    # graceful failure/empty result for endpoints that do require one).
    api_key = os.environ.get("DSV41_METRICS_API_KEY") or None
    _fast_url[target["name"]] = url if pod else None
    snap["vllm_peak"] = take_peak(target["name"])
    snap["vllm"] = get_vllm_metrics(url, api_key)
    snap["model"] = get_vllm_model(url, api_key)
    # /metrics is authoritative; before it is up (weights still loading) or if
    # metrics are off, fall back to the pod's startup log head, cached per pod.
    engine = snap["vllm"].get("engine")
    if pod:
        if engine:
            _engine_cache[pod] = engine
        elif pod not in _engine_cache:
            head = run(["kubectl", "logs", pod, "-n", namespace, "--limit-bytes", "30000"])
            guess = None if head.startswith("__ERR__") else guess_engine_from_logs(head.splitlines())
            if guess:
                _engine_cache[pod] = guess
        engine = _engine_cache.get(pod)
    snap["engine"] = engine
    if engine == "sglang" and not snap["model"].get("id") and pod:
        snap["model"] = get_model_from_logs(namespace, pod) or snap["model"]
    return snap


# ---- auto-discovery ------------------------------------------------------
# Targets used to be hand-written --extra-target entries, so every newly
# deployed model needed a config edit and every retired one left a dead
# "no pod found" tab. With --discover the dashboard lists pods itself and keeps
# a dynamic target per LLM-serving pod. Static targets still work and win: a pod
# one of them already tracks is never duplicated as a discovered tab.
#
# "LLM-serving pod" = Running, has a pod IP, and
#   (a) answers an engine probe (/metrics with vllm:/sglang:/llamacpp: series or
#       Strata JSON, or an ungated /v1/models) on a candidate port, or
#   (b) requests a GPU AND its image/command names an engine (so a pod that is
#       still loading weights, with nothing listening yet, already gets a tab).
# A GPU pod with neither (training job, `sleep infinity` dev pod) stays hidden
# until an engine is actually listening. Opt-outs/overrides are pod labels:
#   llm-dashboard.xresearch.ai/ignore=true | /port=<n> | /name=<tab name>
LABEL_IGNORE = "llm-dashboard.xresearch.ai/ignore"
LABEL_PORT = "llm-dashboard.xresearch.ai/port"
LABEL_NAME = "llm-dashboard.xresearch.ai/name"
ENGINE_MARKERS = re.compile(
    r"vllm serve|vllm\.entrypoints|vllm/vllm|sglang\.launch_server|launch_server|lmsysorg/sglang|"
    r"llama-server|llama\.cpp|text-generation-launcher|lmdeploy serve|trtllm-serve|strata", re.I)
DEFAULT_PROBE_PORTS = (8000, 8010, 8080, 8021, 30000)
PROBE_TIMEOUT = 1.5
PROBE_NEG_TTL = 30        # seconds before re-probing a GPU pod that did not answer

_dyn_lock = threading.Lock()
_dyn = {}                 # tab name -> dynamic target dict (owned by the discovery thread)
_claimed = None           # (namespace, pod) already tracked by a static target; None until the
                          # collector finished its first cycle (discovery must not race it at startup)
_probe_cache = {}         # pod uid -> {"port", "engine", "ts"}  (port None = negative)


def sniff_engine(text):
    """Engine name from a /metrics body, else None."""
    if text.lstrip().startswith("{"):
        try:
            d = json.loads(text)
            if isinstance(d, dict) and ("live" in d or "engine" in d):
                return "strata"
        except Exception:
            pass
        return None
    body = "\n" + text
    n_sgl, n_vllm = body.count("\nsglang:"), body.count("\nvllm:")
    if n_sgl or n_vllm:
        return "sglang" if n_sgl > n_vllm else "vllm"
    if "\nllamacpp:" in body:
        return "llamacpp"
    return None


def _http_get(url, timeout=PROBE_TIMEOUT):
    with urllib.request.urlopen(url, timeout=timeout) as r:
        return r.read(2_000_000).decode("utf-8", "replace")


def _probe_port(ip, port):
    base = f"http://{ip}:{port}"
    try:
        eng = sniff_engine(_http_get(base + "/metrics"))
        if eng:
            return port, eng
    except Exception:
        pass
    try:
        d = json.loads(_http_get(base + "/v1/models"))
        if isinstance(d, dict) and isinstance(d.get("data"), list):
            return port, None
    except Exception:
        pass
    return None


def quick_probe(ip, ports):
    """First (port, engine) in `ports` order that looks like an LLM server, else
    None. engine is None when only an ungated /v1/models answered (the normal
    collector detects the engine later). 401/404 prove nothing, so they are not
    positives. Ports are probed concurrently: an unreachable pod IP (dropped
    packets) must cost ~2 timeouts, not 2 per port, or it stalls discovery."""
    with ThreadPoolExecutor(max_workers=len(ports)) as ex:
        for hit in ex.map(lambda p: _probe_port(ip, p), ports):
            if hit:
                return hit
    return None


def _pod_gpu(pod):
    for c in pod.get("spec", {}).get("containers", []):
        res = c.get("resources") or {}
        for sect in ("limits", "requests"):
            if str((res.get(sect) or {}).get("nvidia.com/gpu", "0")) not in ("0", ""):
                return True
    return False


def _pod_text(pod):
    parts = []
    for c in pod.get("spec", {}).get("containers", []):
        parts.append(c.get("image") or "")
        parts += [str(x) for x in (c.get("command") or []) + (c.get("args") or [])]
    return " ".join(parts)


def _pod_ports(pod, override=None):
    text = _pod_text(pod)
    ports = [int(override)] if override and str(override).isdigit() else []
    ports += [int(p) for p in re.findall(r"--port[= ]+(\d{2,5})", text)]
    for c in pod.get("spec", {}).get("containers", []):
        ports += [int(p["containerPort"]) for p in c.get("ports") or [] if p.get("containerPort")]
    ports += DEFAULT_PROBE_PORTS
    seen, out = set(), []
    for p in ports:
        if p not in seen:
            seen.add(p)
            out.append(p)
    return out[:8]


def derive_name(pod):
    """Stable tab name: survives pod recreation, so history stays continuous."""
    meta = pod.get("metadata", {})
    labels = meta.get("labels") or {}
    if labels.get(LABEL_NAME):
        return labels[LABEL_NAME]
    for k in ("vllm.xresearch.ai/name", "dsv41.xresearch.ai/name"):
        if labels.get(k):
            return labels[k]
    for k, v in sorted(labels.items()):
        if k.endswith(".xresearch.ai/name") and v:
            return v
    for k in ("app.kubernetes.io/name", "app"):
        if labels.get(k):
            return labels[k]
    for o in meta.get("ownerReferences") or []:
        if o.get("kind") == "ReplicaSet":   # <deployment>-<pod-template-hash>
            return re.sub(r"-[a-z0-9]{6,10}$", "", o.get("name", "")) or meta["name"]
        if o.get("name"):
            return o["name"]
    return meta["name"]


def find_candidates(pods_json, namespace, self_pod="", probe=quick_probe, now=None):
    """Pure-ish: turn `kubectl get pods -o json` output into LLM-serving
    candidates. `probe` is injectable for tests."""
    now = now or time.time()
    pending = []                          # (pod, uid, ip, ports, gpu, marker)
    for pod in pods_json.get("items", []):
        meta, st = pod.get("metadata", {}), pod.get("status", {})
        labels = meta.get("labels") or {}
        if (st.get("phase") != "Running" or not st.get("podIP") or meta.get("deletionTimestamp")
                or labels.get(LABEL_IGNORE) == "true" or meta.get("name") == self_pod):
            continue
        gpu, marker = _pod_gpu(pod), bool(ENGINE_MARKERS.search(_pod_text(pod)))
        if not (gpu or marker):
            continue                      # CPU pod with no engine in its spec: never probed
        pending.append((pod, meta.get("uid") or meta["name"], st["podIP"],
                        _pod_ports(pod, labels.get(LABEL_PORT)), gpu, marker))
    todo = [p for p in pending
            if p[1] not in _probe_cache
            or (_probe_cache[p[1]]["port"] is None and now - _probe_cache[p[1]]["ts"] > PROBE_NEG_TTL)]
    if todo:                              # pods probed concurrently too
        with ThreadPoolExecutor(max_workers=min(16, len(todo))) as ex:
            for p, hit in zip(todo, ex.map(lambda p: probe(p[2], p[3]), todo)):
                _probe_cache[p[1]] = {"port": hit[0] if hit else None,
                                      "engine": hit[1] if hit else None, "ts": now}
    cands = []
    for pod, uid, ip, ports, gpu, marker in pending:
        c = _probe_cache[uid]
        if c["port"] is None and not (gpu and marker):
            continue
        meta = pod["metadata"]
        cands.append({"pod": meta["name"], "ns": namespace, "ip": ip,
                      "port": c["port"] or ports[0], "engine": c["engine"],
                      "node": pod.get("spec", {}).get("nodeName") or "",
                      "created": meta.get("creationTimestamp", ""), "base": derive_name(pod)})
    return cands


def reconcile(dyn, cands, claimed, static_names, now, grace):
    """Update `dyn` (tab name -> target) to match `cands`; return [(kind, tab, msg)]."""
    events = []
    cands = [c for c in cands if (c["ns"], c["pod"]) not in claimed]
    by_pod = {(t["namespace"], t.get("pod_exact")): n for n, t in dyn.items()}
    named, used = {}, set(static_names)
    for c in cands:                       # a pod already bound to a tab keeps that tab
        n = by_pod.get((c["ns"], c["pod"]))
        if n:
            named[n] = c
            used.add(n)
    bound = {id(c) for c in named.values()}
    for c in sorted((c for c in cands if id(c) not in bound), key=lambda c: c["created"]):
        # Oldest pod gets the derived name; a rolled-over pod re-binds the tab of
        # the pod it replaced (same derived name, tab not taken this pass).
        # A name clash (replicas, or a static tab) falls back to the pod name.
        n = c["base"] if c["base"] not in used else c["pod"]
        named[n] = c
        used.add(n)
    for n, c in named.items():
        url = f"http://{c['ip']}:{c['port']}"
        t = dyn.get(n)
        if t is None:
            dyn[n] = {"name": n, "namespace": c["ns"], "pod_label": "", "pod_pattern": "",
                      "pod_exact": c["pod"], "node": c["node"], "url": url, "dynamic": True,
                      "discovered_at": now, "gone_since": None}
            events.append(("discovered", n, f"new model pod {c['pod']} on {c['node'] or '?'}"
                           + (f" ({c['engine']})" if c["engine"] else "")))
        else:
            t.update(pod_exact=c["pod"], namespace=c["ns"], node=c["node"], url=url, gone_since=None)
    for n in list(dyn):
        if n in named:
            continue
        t = dyn[n]
        if (t["namespace"], t.get("pod_exact")) in claimed:
            del dyn[n]                    # a static target took over this pod: no duplicate tab
        elif t.get("gone_since") is None:
            t["gone_since"] = now
        elif now - t["gone_since"] > grace:
            del dyn[n]
            events.append(("dropped", n, f"tab removed {int(grace // 60)} min after the pod disappeared"))
    return events


def dynamic_targets():
    with _dyn_lock:
        return [dict(t) for t in _dyn.values()]


def discovery_loop(cfg, static_names):
    self_pod = os.environ.get("HOSTNAME", "")
    namespaces = cfg.discover_namespace or [cfg.namespace]
    while True:
        try:
            cands, ok = [], True
            for ns in namespaces:
                out = run(["kubectl", "get", "pods", "-n", ns, "-o", "json"], timeout=25)
                try:
                    cands += find_candidates(json.loads(out), ns, self_pod)
                except Exception as e:
                    print(f"discovery: list pods in {ns} failed: {out[:120] if out.startswith('__ERR__') else e}")
                    ok = False            # never treat a failed list as "every pod is gone"
            if _claimed is None and static_names:
                ok = False                # static targets haven't claimed their pods yet
            if ok:
                with _dyn_lock:
                    evs = reconcile(_dyn, cands, set(_claimed or ()), static_names, time.time(),
                                    cfg.discover_grace_min * 60)
                for kind, tab, msg in evs:
                    record_event(kind, tab, msg)
        except Exception as e:
            print(f"discovery error: {e}")
        time.sleep(cfg.discover_interval)


# ---- change events --------------------------------------------------------
# What changed and when, per tab: pod up / gone / replaced, ready flips, engine
# or model changed, container restarted, tab discovered / dropped. Persisted
# next to the history file so a dashboard restart keeps the log.
events = collections.deque(maxlen=500)
_events_path = ""
_events_lock = threading.Lock()
_UNSET = object()
_deb = {}                 # (tab, field) -> debounce state


def record_event(kind, tab, msg, ts=None):
    ev = {"t": ts or time.time(), "target": tab, "kind": kind, "msg": msg}
    with _events_lock:
        events.append(ev)
        if _events_path:
            try:
                with open(_events_path, "a") as f:
                    f.write(json.dumps(ev) + "\n")
            except Exception:
                pass
    print(f"event [{tab}] {kind}: {msg}", flush=True)


def load_events(path):
    if not path or not os.path.exists(path):
        return
    try:
        with open(path) as f:
            for line in f.readlines()[-events.maxlen:]:
                try:
                    events.append(json.loads(line))
                except Exception:
                    pass
    except Exception as e:
        print(f"events load skipped: {e}")


def _confirm(tab, field, value, need=2):
    """Debounced change detection: a new value must be seen `need` cycles in a
    row (one failed kubectl/HTTP call must not look like 'pod gone' or
    'model changed'). Returns (old, new) when a change is confirmed, else None.
    The first value ever seen is seeded silently."""
    s = _deb.setdefault((tab, field), {"conf": _UNSET, "pend": _UNSET, "n": 0})
    if s["conf"] is _UNSET:
        s["conf"] = value
        return None
    if value == s["conf"]:
        s["pend"], s["n"] = _UNSET, 0
        return None
    s["n"] = s["n"] + 1 if value == s["pend"] else 1
    s["pend"] = value
    if s["n"] >= need:
        old, s["conf"], s["pend"], s["n"] = s["conf"], value, _UNSET, 0
        return old, value
    return None


def detect_changes(tab, snap):
    pod = snap.get("pod") or {}
    ch = _confirm(tab, "pod", snap.get("pod_name"))
    if ch:
        old, new = ch
        if old and new:
            record_event("pod_replaced", tab, f"pod replaced: {old} -> {new}")
        elif new:
            record_event("pod_up", tab, f"pod up: {new} on {snap.get('node_name') or '?'}")
        else:
            record_event("pod_gone", tab, f"pod gone: {old}")
    if snap.get("pod_name"):
        ch = _confirm(tab, "ready", bool(pod.get("ready")))
        if ch:
            record_event("ready" if ch[1] else "not_ready", tab,
                         "serving (pod Ready)" if ch[1] else "pod not Ready")
        r = pod.get("restarts")
        if r is not None:
            last = _deb.setdefault((tab, "restarts"), {"v": r})
            if r > last["v"]:
                record_event("restarted", tab, f"container restarted ({last['v']} -> {r})")
            last["v"] = r
        ch = _confirm(tab, "engine", snap.get("engine"))
        if ch and ch[1]:
            record_event("engine_changed", tab,
                         f"engine: {ch[0]} -> {ch[1]}" if ch[0] else f"engine detected: {ch[1]}")
        ch = _confirm(tab, "model", (snap.get("model") or {}).get("id"))
        if ch and ch[1]:
            record_event("model_changed", tab,
                         f"model: {ch[0]} -> {ch[1]}" if ch[0] else f"model online: {ch[1]}")
        ch = _confirm(tab, "node", snap.get("node_name"))
        if ch and ch[0] and ch[1]:
            record_event("node_changed", tab, f"node: {ch[0]} -> {ch[1]}")


def get_events(query):
    q = urllib.parse.parse_qs(query.split("?", 1)[1] if "?" in query else "")
    try:
        limit = max(1, min(500, int(q.get("limit", ["100"])[0])))
    except ValueError:
        limit = 100
    tab = (q.get("target") or [None])[0]
    with _events_lock:
        evs = [e for e in events if not tab or e.get("target") == tab]
    return {"events": evs[-limit:][::-1], "count": len(evs)}


_fast_threads = set()


def ensure_fast_thread(name):
    if name not in _fast_threads:
        _fast_threads.add(name)
        threading.Thread(target=fast_metrics_loop, args=(name,), daemon=True).start()


def collector_loop(cfg, targets):
    global state, _claimed
    static_names = {t["name"] for t in targets}
    while True:
        node_cache = {}
        per_target = {}
        all_targets = targets + dynamic_targets()
        for t in all_targets:
            ensure_fast_thread(t["name"])
            try:
                per_target[t["name"]] = collect_target(cfg, t, node_cache)
            except Exception as e:
                per_target[t["name"]] = {"error": str(e), "timestamp": time.time(),
                                          "name": t["name"]}
            record_sample(per_target[t["name"]], t["name"])
            if "error" not in per_target[t["name"]]:
                detect_changes(t["name"], per_target[t["name"]])
        # replaced atomically: discovery must never see a half-built set
        _claimed = {(t["namespace"], per_target[t["name"]].get("pod_name"))
                    for t in targets if per_target[t["name"]].get("pod_name")}
        # Tabs with a live pod first, idle ones after (stable within each
        # group, so the configured order is kept among equals).
        order = [t["name"] for t in all_targets]
        order.sort(key=lambda n: 0 if per_target[n].get("pod_name") else 1)
        merged = {"timestamp": time.time(), "targets": per_target,
                  "target_order": order}
        # backward compat: mirror the primary target's fields at the top
        # level, so `curl .../api/status | jq .vllm.kv_cache_usage_perc`
        # (documented in the skill) keeps working unchanged for single- and
        # multi-target deployments alike. With no static target (pure
        # --discover) the first tab with a live pod stands in.
        primary = per_target.get(targets[0]["name"], {}) if targets else \
            next((per_target[n] for n in order if per_target[n].get("pod_name")), {})
        for k in ("pod_name", "pod", "gpus", "pod_mem", "logs", "node", "node_mem", "vllm", "model", "engine"):
            if k in primary:
                merged[k] = primary[k]
        with state_lock:
            state = merged
        time.sleep(cfg.interval)


HTML_PAGE = """<!doctype html>
<html>
<head>
<meta charset="utf-8">
<title>__TITLE__</title>
<style>
:root {
  --bg: #0b0e14; --surface: #131722; --surface2: #1a1f2e; --border: #262c3d;
  --text-primary: #e6e9f0; --text-secondary: #9aa3b8; --text-muted: #5c6478;
  --accent: #5b9bf5; --good: #3ecf8e; --warning: #f5b942; --critical: #f5605b;
}
* { box-sizing: border-box; }
body {
  margin: 0; background: var(--bg); color: var(--text-primary);
  font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", sans-serif;
  padding: 24px;
}
h1 { font-size: 18px; font-weight: 600; margin: 0 0 4px 0; }
.subtitle { color: var(--text-secondary); font-size: 13px; margin-bottom: 20px; }
.target-tabs { display: flex; gap: 8px; flex-wrap: wrap; margin-bottom: 16px; }
.target-tab {
  background: var(--surface); border: 1px solid var(--border); color: var(--text-secondary);
  font-size: 12px; padding: 6px 12px; border-radius: 8px; cursor: pointer;
  display: flex; align-items: center; gap: 6px;
}
.target-tab.active { border-color: var(--accent); color: var(--text-primary); background: var(--surface2); }
.target-tab.gone:not(.active) { opacity: .55; }
.new-pill { font-size: 10px; font-weight: 600; color: var(--good); border: 1px solid #3ecf8e66;
  background: #3ecf8e18; border-radius: 999px; padding: 0 6px; }
#events { font-size: 12px; color: var(--text-secondary); max-height: 260px; overflow-y: auto; }
#events .ev { display: flex; gap: 10px; padding: 3px 0; border-bottom: 1px solid var(--border); }
#events .ev:last-child { border-bottom: 0; }
#events .ev-t { color: var(--text-muted); width: 92px; flex-shrink: 0; font-variant-numeric: tabular-nums; }
#events .ev-tab { color: var(--text-primary); width: 190px; flex-shrink: 0; cursor: pointer; overflow: hidden; text-overflow: ellipsis; white-space: nowrap; }
#events .ev.k-pod_gone .ev-msg, #events .ev.k-not_ready .ev-msg, #events .ev.k-restarted .ev-msg, #events .ev.k-dropped .ev-msg { color: var(--warning); }
#events .ev.k-discovered .ev-msg, #events .ev.k-pod_up .ev-msg, #events .ev.k-model_changed .ev-msg, #events .ev.k-ready .ev-msg { color: var(--good); }
.engine-pill { display: inline-block; font-size: 11px; font-weight: 600; letter-spacing: .04em;
  text-transform: uppercase; padding: 1px 7px; border-radius: 999px; border: 1px solid; }
.engine-pill.sglang { color: #f5a742; border-color: #f5a74266; background: #f5a74218; }
.engine-pill.strata { color: #4cc38a; border-color: #4cc38a66; background: #4cc38a18; }
.engine-pill.llamacpp { color: #4ca3f5; border-color: #4ca3f566; background: #4ca3f518; }
.engine-pill.vllm { color: #b18cf5; border-color: #b18cf566; background: #b18cf518; }
.engine-pill.unknown { color: var(--text-muted); border-color: var(--border); }
.subtitle .engine-pill { font-size: 12px; padding: 2px 9px; margin-right: 8px; vertical-align: 1px; }
.target-tab .kv-mini { font-variant-numeric: tabular-nums; color: var(--text-muted); }
.grid { display: grid; grid-template-columns: repeat(auto-fit, minmax(160px, 1fr)); gap: 12px; margin-bottom: 20px; }
.tile { background: var(--surface); border: 1px solid var(--border); border-radius: 10px; padding: 14px 16px; }
.tile-label { font-size: 11px; color: var(--text-muted); text-transform: uppercase; letter-spacing: 0.04em; margin-bottom: 6px; }
.tile-value { font-size: 24px; font-weight: 600; font-variant-numeric: tabular-nums; }
.tile-sub { font-size: 12px; color: var(--text-secondary); margin-top: 2px; }
.dot { display: inline-block; width: 8px; height: 8px; border-radius: 50%; margin-right: 6px; }
.dot.good { background: var(--good); }
.dot.critical { background: var(--critical); }
.bar-track { height: 8px; background: var(--surface2); border-radius: 4px; overflow: hidden; margin-top: 8px; }
.bar-fill { height: 100%; background: var(--accent); border-radius: 4px; transition: width 0.4s ease; }
.section { background: var(--surface); border: 1px solid var(--border); border-radius: 10px; padding: 16px; margin-bottom: 16px; }
.section-title { font-size: 13px; font-weight: 600; margin-bottom: 12px; color: var(--text-secondary); }
.gpu-row { display: flex; align-items: center; gap: 10px; margin-bottom: 8px; font-size: 12px; }
.gpu-row .label { width: 50px; color: var(--text-muted); flex-shrink: 0; }
.gpu-row .bar-track { flex: 1; margin-top: 0; }
.gpu-row .pct { width: 200px; text-align: right; color: var(--text-secondary); font-variant-numeric: tabular-nums; flex-shrink: 0; }
#logs {
  font-family: ui-monospace, "SF Mono", Menlo, monospace; font-size: 11px;
  color: var(--text-secondary); white-space: pre-wrap; word-break: break-all;
  max-height: 360px; overflow-y: auto; line-height: 1.6;
}
#logs .err { color: var(--critical); }
#logs .warn { color: var(--warning); }
#logs .req { color: var(--good); }
.footer { color: var(--text-muted); font-size: 11px; margin-top: 8px; }
.chart-head { display: flex; align-items: center; gap: 8px; margin-bottom: 10px; flex-wrap: wrap; }
.chart-head .section-title { margin-bottom: 0; }
.range-btn {
  background: var(--surface2); border: 1px solid var(--border); color: var(--text-secondary);
  font-size: 11px; padding: 3px 10px; border-radius: 6px; cursor: pointer;
}
.range-btn.active { background: var(--accent); color: #0b0e14; border-color: var(--accent); font-weight: 600; }
.chart-grid2 { display: grid; grid-template-columns: 1fr 1fr; gap: 16px; }
@media (max-width: 800px) { .chart-grid2 { grid-template-columns: 1fr; } }
.chart-block canvas { width: 100%; height: 150px; display: block; }
.chart-block .chart-label { font-size: 11px; color: var(--text-muted); margin-bottom: 4px; }
.legend { display: flex; gap: 12px; flex-wrap: wrap; font-size: 11px; color: var(--text-secondary); margin-top: 6px; }
/* color goes on the swatch (::before) via --c, NOT on the span itself —
   inline background painted the whole chip and hid the label text */
.legend span::before { content: ''; display: inline-block; width: 10px; height: 3px; border-radius: 2px; margin-right: 4px; vertical-align: middle; background: var(--c, var(--accent)); }
.chart-tip {
  position: fixed; z-index: 10; pointer-events: none; display: none;
  background: var(--surface2); border: 1px solid var(--border); border-radius: 8px;
  padding: 8px 10px; font-size: 11px; color: var(--text-primary);
  box-shadow: 0 4px 16px rgba(0,0,0,.5); min-width: 140px;
}
.chart-tip .tip-time { color: var(--text-secondary); margin-bottom: 5px; font-size: 10px; }
.chart-tip .tip-row { display: flex; align-items: center; gap: 6px; margin-top: 2px; }
.chart-tip .tip-row i { width: 8px; height: 8px; border-radius: 2px; flex-shrink: 0; }
.chart-tip .tip-row b { margin-left: auto; padding-left: 12px; font-variant-numeric: tabular-nums; }
</style>
</head>
<body>
<h1>__TITLE__</h1>
<div class="subtitle" id="subtitle">connecting&hellip;</div>

<div class="target-tabs" id="target-tabs" hidden></div>

<div class="grid">
  <div class="tile"><div class="tile-label">Pod</div><div class="tile-value" id="pod-status">&mdash;</div><div class="tile-sub" id="pod-sub"></div></div>
  <div class="tile"><div class="tile-label">Node <span id="node-tile-label"></span></div><div class="tile-value" id="node-status">&mdash;</div><div class="tile-sub" id="node-sub"></div></div>
  <div class="tile"><div class="tile-label">Requests running</div><div class="tile-value" id="req-running">&mdash;</div><div class="tile-sub" id="req-sub"></div></div>
  <div class="tile"><div class="tile-label">KV cache usage <span id="kv-peak-label" class="tile-sub" style="display:inline"></span></div><div class="tile-value" id="kv-usage">&mdash;</div>
    <div class="bar-track"><div class="bar-fill" id="kv-bar" style="width:0%"></div></div>
  </div>
</div>

<div class="section">
  <div class="section-title">Model</div>
  <div class="tile-sub" id="model-info">&mdash;</div>
</div>

<div class="section" id="gpu-section">
  <div class="section-title">GPU memory / utilization / power (per device)
    <span class="chart-label" id="gpu-power-total" style="margin-left:10px"></span>
  </div>
  <div id="gpu-list"></div>
</div>

<div class="section">
  <div class="chart-head">
    <div class="section-title">History</div>
    <button class="range-btn" data-h="1">1h</button>
    <button class="range-btn active" data-h="6">6h</button>
    <button class="range-btn" data-h="24">24h</button>
    <button class="range-btn" data-h="72">3d</button>
    <button class="range-btn" data-h="168">7d</button>
    <span class="chart-label" id="hist-note"></span>
  </div>
  <div class="chart-grid2">
    <div class="chart-block">
      <div class="chart-label">KV cache usage %</div>
      <canvas id="ch-kv"></canvas>
    </div>
    <div class="chart-block">
      <div class="chart-label">Requests (running / waiting)</div>
      <canvas id="ch-req"></canvas>
      <div class="legend"><span style="--c:var(--accent)">running</span><span style="--c:var(--warning)">waiting</span></div>
    </div>
    <div class="chart-block">
      <div class="chart-label">GPU utilization % (per device)</div>
      <canvas id="ch-util"></canvas>
      <div class="legend" id="leg-util"></div>
    </div>
    <div class="chart-block">
      <div class="chart-label">GPU memory % (per device)</div>
      <canvas id="ch-mem"></canvas>
      <div class="legend" id="leg-mem"></div>
    </div>
    <div class="chart-block">
      <div class="chart-label">GPU power draw W (per device)</div>
      <canvas id="ch-power"></canvas>
      <div class="legend" id="leg-power"></div>
    </div>
    <div class="chart-block">
      <div class="chart-label">GPU temperature &deg;C (per device)</div>
      <canvas id="ch-temp"></canvas>
      <div class="legend" id="leg-temp"></div>
    </div>
  </div>
  <div class="chart-tip" id="chart-tip"></div>
</div>

<div class="section">
  <div class="section-title">Changes (auto-detected: pods, models, engines, restarts)</div>
  <div id="events">no changes recorded yet</div>
</div>

<div class="section">
  <div class="section-title">Recent activity (requests, engine stats, warnings)</div>
  <div id="logs">loading&hellip;</div>
</div>

<div class="footer">Polling every __INTERVAL__s &middot; last updated: <span id="last-updated">&mdash;</span></div>

<script>
const INTERVAL = __INTERVAL__;
function fmtPct(x) { return (x*100).toFixed(1) + '%'; }
function esc(s) { return String(s).replace(/&/g,'&amp;').replace(/</g,'&lt;').replace(/>/g,'&gt;'); }

// activeTarget selects which entry of d.targets{} drives the tiles/GPU/logs/
// charts. With one target it's set once and the tab bar stays hidden — the
// page then renders identically to the pre-multi-target version.
let activeTarget = null;
let lastOrder = [];

function renderTabs(order, targets) {
  const bar = document.getElementById('target-tabs');
  if (order.length <= 1) { bar.hidden = true; return; }
  bar.hidden = false;
  bar.innerHTML = order.map(name => {
    const t = targets[name] || {};
    const ready = t.pod && t.pod.ready;
    const kv = t.vllm && t.vllm.kv_cache_usage_perc;
    const kvTxt = kv != null ? (kv*100).toFixed(0) + '% kv' : '';
    // discovered tabs: "new" for 15 min after the pod first showed up
    const isNew = t.dynamic && t.discovered_at && (Date.now()/1000 - t.discovered_at) < 900;
    return '<div class="target-tab' + (name === activeTarget ? ' active' : '') + (t.pod_name ? '' : ' gone') + '" data-name="' + esc(name) + '">'
      + '<span class="dot ' + (ready ? 'good' : 'critical') + '"></span>' + esc(name)
      + (isNew ? '<span class="new-pill">new</span>' : '')
      + (t.engine ? ' ' + enginePill(t.engine) : '')
      + (kvTxt ? '<span class="kv-mini">' + kvTxt + '</span>' : '') + '</div>';
  }).join('');
  bar.querySelectorAll('.target-tab').forEach(el => el.addEventListener('click', () => {
    activeTarget = el.dataset.name;
    renderTabs(lastOrder, lastTargets);
    renderTiles(lastTargets[activeTarget] || {});
    loadHistory();
  }));
}

let lastTargets = {};

function enginePill(engine) {
  const e = engine === 'sglang' || engine === 'vllm' || engine === 'strata' || engine === 'llamacpp' ? engine : 'unknown';
  return '<span class="engine-pill ' + e + '">' + (e === 'unknown' ? 'engine ?' : e) + '</span>';
}

function renderTiles(t) {
  const pod = t.pod || {};
  // for a --pod-pattern target (matches a whole family of pods, e.g. a
  // parameter sweep), pod.variant is that pod's own dsv41.xresearch.ai/name
  // label -- the human-legible "which one is this" the pod name's hash
  // suffix doesn't give you.
  document.getElementById('subtitle').innerHTML = (t.pod_name ? enginePill(t.engine) : '')
    + esc('live - ' + (t.pod_name ? (pod.variant ? pod.variant + '  (' + t.pod_name + ')' : t.pod_name) : 'no pod found'));

  document.getElementById('pod-status').innerHTML =
    '<span class="dot ' + (pod.ready ? 'good' : 'critical') + '"></span>' + (pod.phase || 'unknown');
  // pod_mem: the container's cgroup memory (tmpfs emptyDirs included) vs its limit,
  // and the host's MemAvailable -- the numbers that matter when a pod keeps model
  // files in RAM (wk4 Strata: Engram in tmpfs under a 124Gi limit).
  const pm = t.pod_mem || {};
  const gib = b => (b / 1073741824).toFixed(1);
  let podSub = 'restarts: ' + (pod.restarts ?? '?');
  if (pm.used != null) {
    podSub += '  -  mem ' + gib(pm.used) + (pm.limit ? ' / ' + gib(pm.limit) + ' GiB (' + Math.round(100 * pm.used / pm.limit) + '%)' : ' GiB (no limit)');
  }
  document.getElementById('pod-sub').textContent = podSub;

  const node = t.node || {};
  const nodeMem = t.node_mem || {};
  const hasNode = node.ready !== undefined;
  document.getElementById('node-tile-label').textContent = t.node_name ? '(' + t.node_name + ')' : '';
  document.getElementById('node-status').innerHTML = hasNode
    ? '<span class="dot ' + (node.ready ? 'good' : 'critical') + '"></span>' + (node.ready ? 'Ready' : 'NotReady')
    : '&mdash;';
  document.getElementById('node-sub').textContent = hasNode
    ? 'host mem: ' + (nodeMem.percent || '?')
      + (pm.host_available != null ? '  -  avail ' + gib(pm.host_available) + ' GiB' : '')
    : 'not configured';

  const v = t.vllm || {};
  document.getElementById('req-running').textContent = (v.running ?? '?');
  const pk = v.peak_window_s ? '  -  peak ' + v.peak_window_s + 's' : '';
  document.getElementById('req-sub').textContent = 'waiting: ' + (v.waiting ?? '?') + pk;

  // null (not 0) means "no /metrics on this server" (e.g. SGLang pods run
  // without --enable-metrics) -- showing an empty 0% bar there would read as
  // "idle" when it's actually just unmeasured, so render n/a instead.
  const kvRaw = v.kv_cache_usage_perc;
  const kv = kvRaw ?? 0;
  document.getElementById('kv-usage').textContent = kvRaw != null ? fmtPct(kv) : 'n/a';
  document.getElementById('kv-peak-label').textContent = v.peak_window_s ? '(peak ' + v.peak_window_s + 's)' : '';
  document.getElementById('kv-bar').style.width = (kvRaw != null ? kv*100 : 0).toFixed(1) + '%';
  document.getElementById('kv-bar').style.background =
    kv > 0.85 ? 'var(--critical)' : (kv > 0.6 ? 'var(--warning)' : 'var(--accent)');

  const m = t.model || {};
  document.getElementById('model-info').textContent =
    (m.id || '?') + '  -  max_model_len=' + (m.max_model_len ?? '?') +
    '  -  kv_pool' + (t.engine === 'sglang' ? '(full)' : '') + '=' + (v.kv_cache_size_tokens ?? '?') + ' tokens' +
    (t.engine === 'llamacpp'
      ? '  -  parallel=' + (v.parallel ?? '?') + ' slots (unified KV)' +
        '  -  gen=' + (v.gen_throughput_tok_s != null ? v.gen_throughput_tok_s.toFixed(1) + ' tok/s' : '-') +
        '  -  prefill=' + (v.prompt_throughput_tok_s != null ? v.prompt_throughput_tok_s.toFixed(0) + ' tok/s' : '-')
    : t.engine === 'strata'
      ? '  -  parallel=' + (v.parallel ?? '?') + ' slots' +
        '  -  gen=' + (v.gen_throughput_tok_s != null ? v.gen_throughput_tok_s.toFixed(1) + ' tok/s' : '-') +
        '  -  gpu_experts=' + (v.expert_slots ?? '?') + ' / cpu_experts=' + (v.cpu_experts ?? '?') +
        '  -  kv=' + (v.kv_dtype ?? '?')
    : t.engine === 'sglang'
      // vLLM-only cache_config_info fields don't exist on SGLang; show its own stats
      ? '  -  swa_pool=' + (v.swa_pool_tokens ?? '?') + ' tokens' +
        '  -  usage full/swa=' + (v.full_token_usage != null ? fmtPct(v.full_token_usage) : '?') +
          ' / ' + (v.swa_token_usage != null ? fmtPct(v.swa_token_usage) : '?') +
        '  -  gen=' + (v.gen_throughput_tok_s != null ? v.gen_throughput_tok_s.toFixed(1) + ' tok/s' : '?') +
        '  -  cache_hit=' + (v.cache_hit_rate != null ? fmtPct(v.cache_hit_rate) : '?')
      : '  -  concurrency@max_len=' + (v.kv_cache_max_concurrency ? parseFloat(v.kv_cache_max_concurrency).toFixed(2)+'x' : '?') +
        '  -  gpu_mem_util=' + (v.gpu_memory_utilization ?? '?'));

  const gpus = t.gpus || [];
  document.getElementById('gpu-section').style.display = gpus.length ? '' : 'none';
  // Temperature colouring: a card well above its siblings is the signal worth
  // seeing at a glance (same watts + much hotter = cooling problem).
  const temps = gpus.map(g => g.temp).filter(v => v != null);
  const tMin = temps.length ? Math.min(...temps) : null;
  document.getElementById('gpu-list').innerHTML = gpus.map(g => {
    const pct = (g.mem_used / g.mem_total * 100);
    let extra = '';
    if (g.power != null) {
      extra += ' &middot; ' + g.power.toFixed(0) + ' W';
      if (g.power_limit) extra += '/' + g.power_limit.toFixed(0);
    }
    if (g.temp != null) {
      // red at 85C+, amber if >=10C above the coolest card in this pod
      const hot = g.temp >= 85 ? 'var(--critical)'
                : (tMin != null && g.temp - tMin >= 10) ? 'var(--warning)' : '';
      extra += ' &middot; <span' + (hot ? ' style="color:' + hot + '"' : '') +
               '>' + g.temp + '&deg;C</span>';
    }
    if (g.fan != null) extra += ' &middot; fan ' + g.fan + '%';
    return '<div class="gpu-row"><div class="label">GPU ' + esc(g.index) + '</div>' +
      '<div class="bar-track"><div class="bar-fill" style="width:' + pct.toFixed(1) +
      '%;background:' + (pct > 92 ? 'var(--critical)' : 'var(--accent)') + '"></div></div>' +
      '<div class="pct">' + g.mem_used + ' / ' + g.mem_total + ' MiB &middot; util ' +
      (g.util ?? '?') + '%' + extra + '</div></div>';
  }).join('') || '<span style="color:var(--text-muted)">no data</span>';

  // Pod total power, shown next to the section title so it is visible without
  // adding up four rows by eye.
  const pw = gpus.map(g => g.power).filter(v => v != null);
  const lim = gpus.map(g => g.power_limit).filter(v => v != null);
  const ptEl = document.getElementById('gpu-power-total');
  if (ptEl) {
    ptEl.textContent = pw.length
      ? 'total ' + pw.reduce((a,b)=>a+b,0).toFixed(0) + ' W' +
        (lim.length === pw.length ? ' / ' + lim.reduce((a,b)=>a+b,0).toFixed(0) + ' W' : '')
      : '';
  }

  const logs = t.logs || [];
  document.getElementById('logs').innerHTML = logs.map(l => {
    let cls = '';
    if (l.includes('ERROR')) cls = 'err';
    else if (l.includes('WARNING')) cls = 'warn';
    else if (l.includes('HTTP/1.1')) cls = 'req';
    return '<div class="' + cls + '">' + esc(l) + '</div>';
  }).join('') || '(no recent activity)';
  const logsEl = document.getElementById('logs');
  if (logsEl.scrollHeight - logsEl.scrollTop <= logsEl.clientHeight + 20) {
    logsEl.scrollTop = logsEl.scrollHeight;
  }
}

async function poll() {
  try {
    const r = await fetch('/api/status');
    const d = await r.json();
    const order = d.target_order || ['default'];
    const targets = d.targets || {default: d};
    lastOrder = order; lastTargets = targets;
    if (!activeTarget || !targets[activeTarget]) activeTarget = order[0];

    renderTabs(order, targets);
    renderTiles(targets[activeTarget] || {});

    document.getElementById('last-updated').textContent =
      new Date(d.timestamp*1000).toLocaleTimeString();
  } catch (e) {
    document.getElementById('subtitle').textContent = 'connection error: ' + e;
  }
}
poll();
setInterval(poll, INTERVAL * 1000);

// ---- change events (all tabs, newest first) ----
async function loadEvents() {
  try {
    const d = await (await fetch('/api/events?limit=60')).json();
    const el = document.getElementById('events');
    el.innerHTML = (d.events || []).map(e => {
      const dt = new Date(e.t * 1000);
      const when = dt.toLocaleDateString([], {month: '2-digit', day: '2-digit'}) + ' ' + dt.toLocaleTimeString([], {hour: '2-digit', minute: '2-digit'});
      return '<div class="ev k-' + esc(e.kind) + '"><span class="ev-t">' + when + '</span>'
        + '<span class="ev-tab" data-name="' + esc(e.target) + '">' + esc(e.target) + '</span>'
        + '<span class="ev-msg">' + esc(e.msg) + '</span></div>';
    }).join('') || 'no changes recorded yet';
    el.querySelectorAll('.ev-tab').forEach(x => x.addEventListener('click', () => {
      if (lastTargets[x.dataset.name]) {
        activeTarget = x.dataset.name;
        renderTabs(lastOrder, lastTargets); renderTiles(lastTargets[activeTarget]); loadHistory();
      }
    }));
  } catch (e) { /* events are best-effort */ }
}
loadEvents();
setInterval(loadEvents, 10000);

// ---- history charts ----
const GPU_COLORS = ['#5b9bf5', '#3ecf8e', '#f5b942', '#c084fc', '#f472b6', '#22d3ee', '#fb923c', '#a3e635'];
let histRange = 6;      // hours, matches active button
let histData = [];

async function loadHistory() {
  try {
    const tgt = activeTarget || 'default';
    const r = await fetch('/api/history?hours=' + histRange + '&target=' + encodeURIComponent(tgt));
    const d = await r.json();
    histData = d.points || [];
    document.getElementById('hist-note').textContent = histData.length
      ? histData.length + ' pts · actual window ' + (d.window_h ?? '?') + 'h'
      : 'no history yet';
    drawAll();
  } catch (e) { /* leave last charts up */ }
}

// geometry + series per chart, saved by drawChart so the hover handler can
// redraw the base image and overlay a crosshair without recomputing layout
const chartState = {};
const tipTime = t => { const d = new Date(t*1000);
  return d.toLocaleDateString() + ' ' + d.toLocaleTimeString(); };

function bindHover(c) {
  if (c._hoverBound) return;
  c._hoverBound = true;
  c.addEventListener('mousemove', onChartMove);
  c.addEventListener('mouseleave', onChartLeave);
}

function onChartMove(e) {
  const g = chartState[this.id];
  if (!g || !histData.length) return;
  const rect = this.getBoundingClientRect();
  const mx = e.clientX - rect.left;
  if (mx < g.padL || mx > g.W - g.padR) { onChartLeave.call(this); return; }
  const t = g.t0 + (mx - g.padL) / g.plotW * g.span;
  let lo = 0, hi = histData.length - 1;
  while (lo < hi) { const m = (lo + hi) >> 1; if (histData[m].t < t) lo = m + 1; else hi = m; }
  const a = histData[Math.max(0, lo-1)], b = histData[lo];
  const p = (t - a.t) < (b.t - t) ? a : b;   // nearest sample by time
  drawChart(this.id, g.seriesList, g.opts);   // fresh base, then overlay
  const ctx = this.getContext('2d');
  const X = x => g.padL + (x - g.t0) / g.span * g.plotW;
  const Y = v => g.padT + (1 - (v || 0) / g.yMax) * g.plotH;
  const x = X(p.t);
  ctx.strokeStyle = 'rgba(230,233,240,.35)'; ctx.lineWidth = 1;
  ctx.beginPath(); ctx.moveTo(x, g.padT); ctx.lineTo(x, g.padT + g.plotH); ctx.stroke();
  const tip = document.getElementById('chart-tip');
  let rows = '<div class="tip-time">' + tipTime(p.t) + '</div>';
  g.seriesList.forEach(s => {
    const v = s.access(p);
    if (v == null) return;
    ctx.fillStyle = s.color; ctx.strokeStyle = '#0b0e14'; ctx.lineWidth = 1;
    ctx.beginPath(); ctx.arc(x, Y(v), 3, 0, 7); ctx.fill(); ctx.stroke();
    const val = g.opts && g.opts.pct ? v.toFixed(1) + '%'
      : (v >= 10 ? String(Math.round(v)) : v.toFixed(2));
    rows += '<div class="tip-row"><i style="background:' + s.color + '"></i>'
      + esc(s.label || '') + '<b>' + val + '</b></div>';
  });
  tip.innerHTML = rows; tip.style.display = 'block';
  const tw = tip.offsetWidth || 160;
  let tx = e.clientX + 14;
  if (tx + tw > window.innerWidth - 8) tx = e.clientX - tw - 14;
  tip.style.left = tx + 'px';
  tip.style.top = Math.min(e.clientY + 12, window.innerHeight - tip.offsetHeight - 8) + 'px';
}

function onChartLeave() {
  const g = chartState[this.id];
  const tip = document.getElementById('chart-tip');
  if (tip) tip.style.display = 'none';
  if (g) drawChart(this.id, g.seriesList, g.opts);
}

function drawChart(canvasId, seriesList, opts) {
  const c = document.getElementById(canvasId);
  if (!c) return;
  const dpr = window.devicePixelRatio || 1;
  const W = c.clientWidth, H = c.clientHeight;
  if (!W) return;
  c.width = W * dpr; c.height = H * dpr;
  const ctx = c.getContext('2d');
  ctx.scale(dpr, dpr);
  ctx.clearRect(0, 0, W, H);

  const pts = histData.length;
  if (!pts) { ctx.fillStyle = '#5c6478'; ctx.font = '12px sans-serif'; ctx.fillText('collecting…', 8, H/2); return; }

  const padL = 34, padR = 6, padT = 6, padB = 26;
  const plotW = W - padL - padR, plotH = H - padT - padB;
  // y range from opts (0..100 default) or data max
  let yMax = opts && opts.yMax != null ? opts.yMax : 100;
  if (opts && opts.autoMax) {
    let m = 0;
    seriesList.forEach(s => histData.forEach(p => { const y = s.access(p); if (y != null && y > m) m = y; }));
    yMax = m <= 0 ? 1 : Math.ceil(m * 1.15);
  }
  const t0 = histData[0].t, t1 = histData[pts-1].t, span = (t1 - t0) || 1;
  const X = t => padL + (t - t0) / span * plotW;
  const Y = v => padT + (1 - (v || 0) / yMax) * plotH;

  // gridlines + y labels
  ctx.strokeStyle = '#1a1f2e'; ctx.fillStyle = '#5c6478';
  ctx.font = '9px sans-serif'; ctx.lineWidth = 1;
  const steps = 4;
  for (let i = 0; i <= steps; i++) {
    const val = yMax * i / steps, y = Y(val);
    ctx.beginPath(); ctx.moveTo(padL, y); ctx.lineTo(W - padR, y); ctx.stroke();
    const lbl = opts && opts.pct ? Math.round(val) + '%' : (val >= 10 ? Math.round(val) : val.toFixed(1));
    ctx.fillText(lbl, 2, y + 3);
  }

  // each series — access() gives the DATA value; it must go through Y() to
  // become a pixel coordinate (skipping Y plotted raw 0-100 values as pixels
  // from the top: idle=0 stuck at the ceiling, busy values inverted downward)
  seriesList.forEach(s => {
    ctx.strokeStyle = s.color; ctx.lineWidth = 1.5; ctx.beginPath();
    let started = false;
    histData.forEach(p => {
      const v = s.access(p);
      if (v == null) { started = false; return; }
      const x = X(p.t), y = Y(v);
      if (!started) { ctx.moveTo(x, y); started = true; } else ctx.lineTo(x, y);
    });
    ctx.stroke();
    // fill under (kv only): separate closed path, else the stroke path stays
    // open and the fill bleeds across the whole plot area
    if (s.fill) {
      ctx.beginPath(); let st2 = false, x0 = null;
      histData.forEach(p => {
        const v = s.access(p);
        if (v == null) { st2 = false; return; }
        const y = Y(v);
        if (!st2) { ctx.moveTo(X(p.t), y); x0 = X(p.t); st2 = true; } else ctx.lineTo(X(p.t), y);
      });
      if (x0 != null) {
        ctx.lineTo(X(histData[pts-1].t), Y(0)); ctx.lineTo(x0, Y(0)); ctx.closePath();
        ctx.globalAlpha = 0.12; ctx.fillStyle = s.color; ctx.fill(); ctx.globalAlpha = 1;
      }
    }
  });

  // x axis: adaptive time ticks + vertical gridlines. Tick step scales with
  // the window (5min…1day, ≤7 labels); labels carry "MM-DD" on midnight
  // ticks and on the first tick when the window crosses days, so dates are
  // visible in long windows without crowding short ones.
  const STEPS = [300, 900, 1800, 3600, 7200, 14400, 21600, 43200, 86400];
  const step = STEPS.find(s => span / s <= 7) || 86400;
  const tzOff = new Date(t0 * 1000).getTimezoneOffset() * 60;  // local-aligned ticks
  let tick = Math.ceil((t0 - tzOff) / step) * step + tzOff;
  const crossesDay = Math.floor((t1 - tzOff) / 86400) > Math.floor((t0 - tzOff) / 86400);
  const pad2 = n => String(n).padStart(2, '0');
  let lastDateShown = '';
  for (; tick <= t1 + 1; tick += step) {
    const x = X(tick);
    if (x < padL - 1 || x > W - padR + 1) continue;
    ctx.strokeStyle = '#1a1f2e'; ctx.lineWidth = 1;
    ctx.beginPath(); ctx.moveTo(x, padT); ctx.lineTo(x, padT + plotH); ctx.stroke();
    const dt = new Date(tick * 1000);
    // local midnight, not UTC: ticks are aligned via tzOff, so the day
    // boundary is where (tick - tzOff) rolls over 86400
    const isMidnight = (tick - tzOff) % 86400 === 0;
    const hm = pad2(dt.getHours()) + ':' + pad2(dt.getMinutes());
    const md = pad2(dt.getMonth() + 1) + '-' + pad2(dt.getDate());
    const showDate = isMidnight || (crossesDay && tick === Math.ceil((t0 - tzOff) / step) * step + tzOff);
    if (showDate) lastDateShown = md;
    ctx.fillStyle = '#5c6478';
    if (showDate) ctx.fillText(md, x, H - 14);           // date line
    ctx.fillText(hm, x, H - 4);                          // time line
  }
  // when the window crosses dates, note it once so plain HH:MM ticks can be
  // dated against this anchor
  if (crossesDay && lastDateShown) {
    ctx.fillStyle = '#3d445a';
    // top-right corner: clear of the y-axis labels
    const note = 'dates: ' + new Date(t0*1000).toLocaleDateString() + ' → ' + new Date(t1*1000).toLocaleDateString();
    ctx.fillText(note, W - padR - ctx.measureText(note).width, 9);
  }

  chartState[canvasId] = {W, H, padL, padR, padT, plotW, plotH, t0, span, yMax,
                          seriesList, opts};
  bindHover(c);
}

function buildLegends() {
  const n = histData.reduce((m,p) => Math.max(m, (p.gpu_util||[]).length, (p.gpu_mem||[]).length), 0);
  const mk = id => { const el = document.getElementById(id); if (el) el.innerHTML =
    Array.from({length:n}, (_,i) => '<span style="--c:'+GPU_COLORS[i%GPU_COLORS.length]+'">GPU '+i+'</span>').join(''); };
  mk('leg-util'); mk('leg-mem'); mk('leg-power'); mk('leg-temp');
}

function drawAll() {
  buildLegends();
  drawChart('ch-kv', [{color:'#5b9bf5', label:'KV cache', access:p=>p.kv!=null?p.kv*100:null, fill:true}], {pct:true});
  drawChart('ch-req', [
    {color:'#5b9bf5', label:'running', access:p=>p.running},
    {color:'#f5b942', label:'waiting', access:p=>p.waiting},
  ], {autoMax:true});
  drawChart('ch-util',
    Array.from({length:histData.reduce((m,p)=>Math.max(m,(p.gpu_util||[]).length),0)},
      (_,i)=>({color:GPU_COLORS[i%GPU_COLORS.length], label:'GPU '+i, access:p=>(p.gpu_util||[])[i]})), {pct:true});
  drawChart('ch-mem',
    Array.from({length:histData.reduce((m,p)=>Math.max(m,(p.gpu_mem||[]).length),0)},
      (_,i)=>({color:GPU_COLORS[i%GPU_COLORS.length], label:'GPU '+i, access:p=>(p.gpu_mem||[])[i]})), {pct:true});
  // Watts and degrees are not percentages, so these autoscale.
  // Rows recorded before power collection existed simply have no array here and
  // the chart skips them, so upgrading in place keeps older history usable.
  drawChart('ch-power',
    Array.from({length:histData.reduce((m,p)=>Math.max(m,(p.gpu_power||[]).length),0)},
      (_,i)=>({color:GPU_COLORS[i%GPU_COLORS.length], label:'GPU '+i, access:p=>(p.gpu_power||[])[i]})),
    {autoMax:true});
  drawChart('ch-temp',
    Array.from({length:histData.reduce((m,p)=>Math.max(m,(p.gpu_temp||[]).length),0)},
      (_,i)=>({color:GPU_COLORS[i%GPU_COLORS.length], label:'GPU '+i, access:p=>(p.gpu_temp||[])[i]})),
    {autoMax:true});
}

function setRange(h) {
  document.querySelectorAll('.range-btn').forEach(b => {
    const on = parseFloat(b.dataset.h) === h;
    b.classList.toggle('active', on);
    if (on) histRange = h;
  });
  loadHistory();
}
document.querySelectorAll('.range-btn').forEach(b =>
  b.addEventListener('click', () => setRange(parseFloat(b.dataset.h))));
window.addEventListener('resize', drawAll);
// deep-link support: /?hours=24 preselects that window (also lets headless
// checks render a specific range)
const urlH = parseFloat(new URLSearchParams(location.search).get('hours'));
if ([1,6,24,72,168].includes(urlH)) { setRange(urlH); } else { loadHistory(); }
setInterval(loadHistory, 30000);
</script>
</body>
</html>
"""


class Handler(BaseHTTPRequestHandler):
    page = b""

    def log_message(self, fmt, *args):
        pass  # silence default access logging

    def do_GET(self):
        # route on the path only — self.path carries "?query" too, so exact
        # matches like "/?hours=6" fell through to 404
        path = self.path.split("?", 1)[0]
        if path in ("/", "/index.html"):
            self.send_response(200)
            self.send_header("Content-Type", "text/html; charset=utf-8")
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            self.wfile.write(self.page)
        elif path == "/api/status":
            with state_lock:
                snap_state = state
            payload = json.dumps(overlay_live(snap_state)).encode()
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Access-Control-Allow-Origin", "*")
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            self.wfile.write(payload)
        elif path == "/api/events":
            payload = json.dumps(get_events(self.path)).encode()
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Access-Control-Allow-Origin", "*")
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            self.wfile.write(payload)
        elif path == "/api/history":
            payload = json.dumps(get_history(self.path)).encode()
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Access-Control-Allow-Origin", "*")
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            self.wfile.write(payload)
        else:
            self.send_response(404)
            self.end_headers()


def parse_extra_target(spec, defaults):
    """Parse one --extra-target 'k=v,k=v,...' spec into a target dict.

    Values may themselves contain '=' (e.g. a k8s label 'a.b/name=x') — each
    comma-separated token is split on its FIRST '=' only.
    """
    t = {"name": "", "pod_label": "", "pod_pattern": "",
         "node": defaults["node"], "url": "", "namespace": defaults["namespace"]}
    key_alias = {"label": "pod_label", "pattern": "pod_pattern", "ns": "namespace"}
    for tok in spec.split(","):
        if "=" not in tok:
            continue
        k, v = tok.split("=", 1)
        k = key_alias.get(k.strip(), k.strip().replace("-", "_"))
        if k in t:
            t[k] = v.strip()
    if not t["name"]:
        raise SystemExit(f"--extra-target missing name=: {spec!r}")
    if not t["pod_label"] and not t["pod_pattern"]:
        raise SystemExit(f"--extra-target {t['name']} needs label= or pattern=: {spec!r}")
    if not t["url"]:
        raise SystemExit(f"--extra-target {t['name']} needs url=: {spec!r}")
    return t


def build_targets(cfg):
    targets, seen = [], set()
    if cfg.pod_label or cfg.pod_pattern:   # optional when --discover is on
        primary = {"name": cfg.name, "namespace": cfg.namespace,
                   "pod_label": cfg.pod_label, "pod_pattern": cfg.pod_pattern,
                   "node": cfg.node, "url": cfg.url}
        targets.append(primary)
        seen.add(primary["name"])
    for spec in cfg.extra_target or []:
        t = parse_extra_target(spec, {"node": cfg.node, "namespace": cfg.namespace})
        if t["name"] in seen:
            raise SystemExit(f"duplicate target name: {t['name']!r}")
        seen.add(t["name"])
        targets.append(t)
    return targets


def parse_args():
    p = argparse.ArgumentParser(description="Monitor one or more vLLM pods on Kubernetes.")
    sel = p.add_argument_group("primary target selection")
    sel.add_argument("--pod-label", default="",
                     help="kubectl label selector, e.g. 'app=vllm' (default: none)")
    sel.add_argument("--pod-pattern", default="",
                     help="substring match on pod name; use when no label is set")
    sel.add_argument("--namespace", "-n", default="default")
    sel.add_argument("--node", default="",
                     help="node name to report Ready state / host memory for")
    sel.add_argument("--name", default="default",
                     help="identifier for the primary target, used as its tab name "
                          "when --extra-target adds more (default: 'default')")
    tgt = p.add_argument_group("vLLM target")
    tgt.add_argument("--url", default="http://localhost:8000",
                     help="base URL of the primary vLLM server (reads /metrics and /v1/models)")
    tgt.add_argument("--extra-target", action="append", default=[],
                     help="monitor an additional pod alongside the primary one; repeatable. "
                          "Comma-separated key=value spec: name=,label=|pattern=,url= required, "
                          "node=,ns= optional (default to the primary's). Example: "
                          "'name=tp2-a,label=vllm.xresearch.ai/name=qwen38-tp2-a,"
                          "url=http://vllm-qwen38-tp2-a:8000,node=wk5'. "
                          "With 2+ targets total, the page shows a tab bar to switch between them "
                          "— each gets its own pod/GPU/vLLM-metrics/history stream, since separate "
                          "pods never share physical GPUs (e.g. a 4-GPU deployment vs. two TP2 pods).")
    tgt.add_argument("--gpus", action=argparse.BooleanOptionalAction, default=True,
                     help="collect per-GPU stats via kubectl exec nvidia-smi")
    tgt.add_argument("--nvidia-smi", default="",
                     help="path to nvidia-smi inside the container (default: on PATH)")
    disc = p.add_argument_group("auto-discovery")
    disc.add_argument("--discover", action="store_true",
                      help="find LLM-serving pods automatically and keep one tab per pod "
                           "(no --extra-target needed for new deployments); static targets "
                           "still work and take precedence. Needs `pods list` RBAC.")
    disc.add_argument("--discover-namespace", action="append", default=[],
                      help="namespace to scan (repeatable; default: --namespace)")
    disc.add_argument("--discover-interval", type=int, default=15, help="scan period, seconds")
    disc.add_argument("--discover-grace-min", type=int, default=30,
                      help="keep a discovered tab this many minutes after its pod disappears "
                           "(shows 'no pod found'), then drop it; history stays on disk")
    run_ = p.add_argument_group("runtime")
    run_.add_argument("--port", type=int, default=17778)
    run_.add_argument("--interval", type=int, default=3, help="poll seconds")
    run_.add_argument("--logs", type=int, default=25, help="log lines to show")
    run_.add_argument("--title", default="vLLM Pod Monitor")
    hist = p.add_argument_group("history")
    hist.add_argument("--history-file", default="history.jsonl",
                      help="JSONL file for time-series samples ('' disables disk persistence)")
    hist.add_argument("--history-days", type=int, default=7,
                      help="rotate disk history older than N days at startup (0 = keep all)")
    hist.add_argument("--history-max-points", type=int, default=201600,
                      help="max in-memory samples across ALL targets combined "
                           "(default 7d at 3s for one target; raise it if watching several)")
    return p.parse_args()


if __name__ == "__main__":
    cfg = parse_args()
    if not cfg.pod_label and not cfg.pod_pattern and not cfg.discover:
        raise SystemExit("need --pod-label or --pod-pattern to select a pod (or --discover)")

    targets = build_targets(cfg)
    if targets:
        PRIMARY_NAME = targets[0]["name"]

    Handler.page = (HTML_PAGE
                    .replace("__TITLE__", cfg.title)
                    .replace("__INTERVAL__", str(cfg.interval))
                    .encode())

    if cfg.history_file:
        _hist_path = os.path.abspath(cfg.history_file)
        history = collections.deque(history, maxlen=cfg.history_max_points)
        rotate_history(cfg.history_days)
        load_history(_hist_path, cfg.history_max_points)
        print(f"history: {_hist_path} ({len(history)} pts loaded)")

    if cfg.history_file:
        _events_path = os.path.join(os.path.dirname(_hist_path), "events.jsonl")
        load_events(_events_path)
    if cfg.discover:
        threading.Thread(target=discovery_loop, args=(cfg, {t["name"] for t in targets}),
                         daemon=True).start()
    threading.Thread(target=collector_loop, args=(cfg, targets), daemon=True).start()
    names = ", ".join(f"{t['name']}={t['pod_label'] or t['pod_pattern']}" for t in targets)
    print(f"{cfg.title}: http://0.0.0.0:{cfg.port}  (ns={cfg.namespace} static targets: {names or '-'}"
          f"{'; auto-discovery on' if cfg.discover else ''})")
    ThreadingHTTPServer(("0.0.0.0", cfg.port), Handler).serve_forever()
