"""Plain-assert tests for the auto-discovery / change-event logic in server.py.

    cd platform/vllm-pod-dashboard && python3 test_discovery.py
"""
import server as s


def pod(name, *, phase="Running", ip="10.0.0.1", gpu=False, cmd=None, image="python:3.12",
        labels=None, owner=None, ports=None, uid=None, created="2026-11-12T00:00:00Z", deleting=False):
    res = {"limits": {"nvidia.com/gpu": "4"}} if gpu else {}
    meta = {"name": name, "uid": uid or name, "labels": labels or {}, "creationTimestamp": created}
    if owner:
        meta["ownerReferences"] = [{"kind": owner[0], "name": owner[1]}]
    if deleting:
        meta["deletionTimestamp"] = "2026-11-12T01:00:00Z"
    return {"metadata": meta,
            "spec": {"nodeName": "wk2", "containers": [{
                "image": image, "command": cmd or [], "resources": res,
                "ports": [{"containerPort": p} for p in (ports or [])]}]},
            "status": {"phase": phase, "podIP": ip}}


def no_probe(ip, ports):
    return None


def probe_at(port, engine="vllm"):
    return lambda ip, ports: (port, engine) if port in ports else None


# ---- sniff_engine ----------------------------------------------------------
assert s.sniff_engine('vllm:num_requests_running{a="b"} 1\n') == "vllm"
assert s.sniff_engine('sglang:num_running_reqs{a="b"} 1\n') == "sglang"
assert s.sniff_engine("llamacpp:requests_processing 0\n") == "llamacpp"
assert s.sniff_engine('{"live": {"running": 1}}') == "strata"
assert s.sniff_engine("# HELP python_gc 1\npython_gc 3\n") is None
assert s.sniff_engine("<html>404</html>") is None

# ---- candidate rules -------------------------------------------------------
def cands(items, probe=no_probe, **kw):
    s._probe_cache.clear()
    return s.find_candidates({"items": items}, "xresearch", probe=probe, **kw)

# answers the probe -> found, with the probed port
c = cands([pod("a-1", gpu=True)], probe_at(8010, "sglang"))
assert len(c) == 1 and c[0]["port"] == 8010 and c[0]["engine"] == "sglang"
# GPU + engine in command, nothing listening yet (loading weights) -> still a tab
c = cands([pod("b-1", gpu=True, cmd=["vllm", "serve", "m", "--port", "9000"])])
assert len(c) == 1 and c[0]["port"] == 9000 and c[0]["engine"] is None
# GPU dev pod sleeping, nothing listening -> hidden
assert cands([pod("dev", gpu=True, cmd=["sleep", "infinity"])]) == []
# ...and appears once an engine listens (after the negative-cache TTL)
s._probe_cache.clear()
assert s.find_candidates({"items": [pod("dev", gpu=True, cmd=["sleep", "infinity"])]}, "x", probe=no_probe, now=1000) == []
assert s.find_candidates({"items": [pod("dev", gpu=True, cmd=["sleep", "infinity"])]}, "x",
                         probe=probe_at(8000), now=1005) == [], "negative cached inside TTL"
c = s.find_candidates({"items": [pod("dev", gpu=True, cmd=["sleep", "infinity"])]}, "x",
                      probe=probe_at(8000), now=1000 + s.PROBE_NEG_TTL + 1)
assert len(c) == 1
# CPU pod that merely mentions vllm in its args (the dashboard itself) is never probed
probed = []
assert cands([pod("vllm-dashboard-x", cmd=["python3", "server.py", "--pod-label", "vllm.xresearch.ai/name=q"])],
             lambda ip, ports: probed.append(ip)) == [] and not probed
# CPU pod, no marker -> ignored even if it would answer
assert cands([pod("litellm", ip="10.0.0.9")], probe_at(8000)) == []
# not Running / terminating / ignore label / self -> skipped
assert cands([pod("p", phase="Pending", gpu=True), pod("q", gpu=True, deleting=True),
              pod("r", gpu=True, labels={s.LABEL_IGNORE: "true"})], probe_at(8000)) == []
assert cands([pod("me", gpu=True)], probe_at(8000), self_pod="me") == []
# port override label wins as the first probe port
c = cands([pod("o", gpu=True, labels={s.LABEL_PORT: "7777"})], probe_at(7777))
assert c[0]["port"] == 7777

# ---- naming ----------------------------------------------------------------
assert s.derive_name(pod("x", labels={s.LABEL_NAME: "mine", "app": "z"})) == "mine"
assert s.derive_name(pod("x", labels={"vllm.xresearch.ai/name": "glm53"})) == "glm53"
assert s.derive_name(pod("x", labels={"foo.xresearch.ai/name": "bar"})) == "bar"
assert s.derive_name(pod("x-5d9c8b7f6-abcde", owner=("ReplicaSet", "qwen-5d9c8b7f6"))) == "qwen"
assert s.derive_name(pod("sts-0", owner=("StatefulSet", "sts"))) == "sts"
assert s.derive_name(pod("bare")) == "bare"

# ---- reconcile -------------------------------------------------------------
def cand(p, base, ns="xresearch", ip="10.0.0.1", port=8000, created="1", engine="vllm", node="wk2"):
    return {"pod": p, "ns": ns, "ip": ip, "port": port, "engine": engine, "node": node,
            "created": created, "base": base}

dyn, G = {}, 1800
ev = s.reconcile(dyn, [cand("m-1", "m")], set(), set(), 100, G)
assert list(dyn) == ["m"] and [e[0] for e in ev] == ["discovered"]
assert dyn["m"]["pod_exact"] == "m-1" and dyn["m"]["url"] == "http://10.0.0.1:8000"
# steady state: no events
assert s.reconcile(dyn, [cand("m-1", "m")], set(), set(), 110, G) == []
# rollout: new pod, same derived name -> same tab re-binds, no new tab, history key stable
assert s.reconcile(dyn, [cand("m-2", "m", ip="10.0.0.2")], set(), set(), 120, G) == []
assert list(dyn) == ["m"] and dyn["m"]["pod_exact"] == "m-2" and dyn["m"]["url"].startswith("http://10.0.0.2")
# pod disappears: tab stays (grace), then is dropped with an event
assert s.reconcile(dyn, [], set(), set(), 130, G) == [] and dyn["m"]["gone_since"] == 130
assert s.reconcile(dyn, [], set(), set(), 130 + G, G) == [] and "m" in dyn
ev = s.reconcile(dyn, [], set(), set(), 130 + G + 1, G)
assert [e[0] for e in ev] == ["dropped"] and not dyn
# comes back within grace -> gone_since cleared
dyn = {}
s.reconcile(dyn, [cand("m-1", "m")], set(), set(), 0, G)
s.reconcile(dyn, [], set(), set(), 10, G)
s.reconcile(dyn, [cand("m-1", "m")], set(), set(), 20, G)
assert dyn["m"]["gone_since"] is None
# replicas with the same derived name: oldest keeps it, the other gets its pod name
dyn = {}
s.reconcile(dyn, [cand("r-b", "r", created="2"), cand("r-a", "r", created="1")], set(), set(), 0, G)
assert set(dyn) == {"r", "r-b"} and dyn["r"]["pod_exact"] == "r-a"
# a static target already tracks this pod -> no duplicate; and a late claim removes an existing tab silently
dyn = {}
assert s.reconcile(dyn, [cand("m-1", "m")], {("xresearch", "m-1")}, set(), 0, G) == [] and not dyn
s.reconcile(dyn, [cand("m-1", "m")], set(), set(), 0, G)
assert s.reconcile(dyn, [cand("m-1", "m")], {("xresearch", "m-1")}, set(), 5, G) == [] and not dyn
# a discovered pod must not take over a static tab's name
dyn = {}
s.reconcile(dyn, [cand("m-1", "m")], set(), {"m"}, 0, G)
assert list(dyn) == ["m-1"]

# ---- change events: debounce + seeding ------------------------------------
rec = []
s.record_event = lambda kind, tab, msg, ts=None: rec.append((kind, tab, msg))

def snap(pod_name="p1", ready=True, restarts=0, engine="vllm", model="m1", node="wk2"):
    return {"pod_name": pod_name, "node_name": node, "engine": engine,
            "pod": {"ready": ready, "restarts": restarts} if pod_name else {},
            "model": {"id": model} if model else {}}

s._deb.clear()
s.detect_changes("t", snap())
assert rec == [], "first sight is seeded silently"
s.detect_changes("t", snap(pod_name=None, model=None, engine=None))
assert rec == [], "one bad cycle (kubectl hiccup) is not 'pod gone'"
s.detect_changes("t", snap())
assert rec == [], "...and recovering clears it"
s.detect_changes("t", snap(pod_name=None)); s.detect_changes("t", snap(pod_name=None))
assert [r[0] for r in rec] == ["pod_gone"], rec
rec.clear()
s.detect_changes("t", snap(pod_name="p2")); s.detect_changes("t", snap(pod_name="p2"))
assert [r[0] for r in rec] == ["pod_up"], rec
rec.clear()
for _ in range(2):
    s.detect_changes("t", snap(pod_name="p2", model="m2", engine="sglang"))
assert sorted(r[0] for r in rec) == ["engine_changed", "model_changed"], rec
assert any("m1 -> m2" in r[2] for r in rec)
rec.clear()
s.detect_changes("t", snap(pod_name="p2", model="m2", engine="sglang", restarts=1))
assert [r[0] for r in rec] == ["restarted"], rec
rec.clear()
for _ in range(2):
    s.detect_changes("t", snap(pod_name="p3", model="m2", engine="sglang", restarts=0))
assert [r[0] for r in rec] == ["pod_replaced"], rec

# ---- get_events ordering/limit/filter ---------------------------------------
s.events.clear()
for i in range(5):
    s.events.append({"t": i, "target": "a" if i % 2 else "b", "kind": "k", "msg": str(i)})
assert [e["msg"] for e in s.get_events("/api/events?limit=2")["events"]] == ["4", "3"]
assert {e["target"] for e in s.get_events("/api/events?target=a")["events"]} == {"a"}

print("test_discovery: all assertions passed")
