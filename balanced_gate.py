"""Balanced A/B follow-up to adaptive_gate.py; frozen protocol in BALANCED_GATE.md."""
import argparse
import hashlib
from pathlib import Path
import numpy as np
import adaptive_gate as G

SEED = G.SEED
FRAMES = (
    ("Which option is exactly the item?", "Which option is a category of the item?"),
    ("Choose the exact name of the item.", "Choose the group the item belongs to."),
    ("Select the option that repeats the item word.", "Select the class that contains the item."),
    ("Which name matches the item?", "Under which heading would the item be classified?"),
)
PREFIX = "Choose A or B. Reply with the letter only.\n"


def materials(families):
    groups = {}
    for r in G.materials(families, SEED):
        key = (r["split"], r["item"], r["frame"], r["task"])
        groups.setdefault(key, {})[r["label"]] = r
    rows = []
    for pair, g in enumerate(groups.values()):
        gold, foil = g[1], g[0]
        assert gold["probe"] != foil["probe"]
        q = FRAMES[gold["frame"]][gold["task"] == "category"]
        for label in (1, 0):
            a, b = (gold["probe"], foil["probe"]) if label else (foil["probe"], gold["probe"])
            row = {k: gold[k] for k in ("split", "item", "frame", "task", "family")}
            rows.append(dict(**row, pair=pair, label=label, A=a, B=b,
                             prefix=PREFIX+q+"\nA: "+a+"\nB: "+b+"\nItem:"))
    return rows


def labels(rows):
    return np.array([r["label"] for r in rows])


def tasks(rows):
    return np.array([r["task"] == "category" for r in rows])


def validate_pairs(rows):
    assert len(rows) and len(rows) % 2 == 0
    for a, b in zip(rows[::2], rows[1::2]):
        assert a["pair"] == b["pair"] and a["label"] == 1 and b["label"] == 0
        assert a["A"] == b["B"] and a["B"] == b["A"]
        assert all(a[k] == b[k] for k in ("split", "item", "frame", "task", "family"))
    assert len(set(r["pair"] for r in rows)) == len(rows)//2


def pairmean(x):
    return np.asarray(x).reshape(-1, 2).mean(1)


def goldmargin(m, y):
    return (2*y-1)*m


def paircorrect(m, y):
    return (goldmargin(m, y).reshape(-1, 2) > 0).all(1)


def crossover(off, on, y):
    a, b = paircorrect(off, y), paircorrect(on, y)
    u, v = pairmean(G.utility(off, y)), pairmean(G.utility(on, y))
    return dict(on_rescues=int((b & ~a).sum()), off_rescues=int((a & ~b).sum()),
                pair_oracle_gain=float(np.maximum(u, v).mean()-max(u.mean(), v.mean())),
                on_pair_accuracy=float(b.mean()), off_pair_accuracy=float(a.mean()),
                pair_oracle_accuracy=float((a | b).mean()),
                single_oracle_accuracy=float(((goldmargin(off,y)>0)|(goldmargin(on,y)>0)).mean()),
                single_oracle_logp=float(np.maximum(G.utility(off,y),G.utility(on,y)).mean()),
                pair_oracle_logp=float(np.maximum(u,v).mean()))


def choose(metrics):
    return max(range(len(metrics)), key=lambda i: (
        min(metrics[i]["on_rescues"], metrics[i]["off_rescues"]),
        metrics[i]["pair_oracle_gain"], -i))


def pca(states):
    x = np.asarray(states, dtype=np.float64)
    mean = x.mean(0)
    x = x-mean
    values, vectors = np.linalg.eigh(x@x.T)
    axes = x.T@vectors[:, -3:][:, ::-1]
    norms = np.linalg.norm(axes, axis=0)
    if np.min(norms) < 1e-8:
        raise ValueError("PCA rank below three")
    axes /= norms
    for i in range(3):
        if axes[np.argmax(abs(axes[:,i])),i] < 0:
            axes[:,i] *= -1
    return mean.astype(np.float32), axes.astype(np.float32)


def calibration(rows, off, on, X):
    cat = tasks(rows)
    delta = G.utility(on, labels(rows))-G.utility(off, labels(rows))
    reward = {name: float(delta[mask].mean()) for name, mask in
              (("category",cat),("identity",~cat))}
    shift = {name: float((on-off)[mask].mean()) for name, mask in
             (("category",cat),("identity",~cat))}
    shift["global"] = float((on-off).mean())
    return G.fit(X,delta), reward, shift


def evaluate(rows, off, on, X, gate, reward, shift, live):
    validate_pairs(rows)
    y, cat = labels(rows), tasks(rows)
    flags = G.predict(gate,X)>0
    task_flags = np.where(cat,reward["category"],reward["identity"])>0
    task_shift = np.where(cat,shift["category"],shift["identity"])
    scores = {
        "off":off, "on":on, "category_only":np.where(cat,on,off),
        "task_fitted":np.where(task_flags,on,off),
        "global_offset":off+shift["global"], "task_offset":off+task_shift,
        "gated_task_offset":off+flags*task_shift, "learned":live,
    }
    rates = {"off":0., "on":1., "category_only":float(cat.mean()),
             "task_fitted":float(task_flags.mean()), "learned":float(flags.mean())}
    stats = {k: dict(logp=float(G.utility(m,y).mean()),
                     accuracy=float((goldmargin(m,y)>0).mean()),
                     both_orders_accuracy=float(paircorrect(m,y).mean()),
                     symmetrized_gold_margin=float(pairmean(goldmargin(m,y)).mean()),
                     edit_rate=rates.get(k, None)) for k,m in scores.items()}
    gains = []
    items = np.array([r["item"] for r in rows])
    ix = [np.flatnonzero(items==w) for w in sorted(set(items))]
    lu = G.utility(live,y)
    for k,m in scores.items():
        if k != "learned":
            du = lu-G.utility(m,y)
            gains.append([du[j].mean() for j in ix])
    gains = np.array(gains)
    draws = np.random.default_rng(SEED).integers(len(ix),size=(3000,len(ix)))
    ci = np.quantile(gains[:,draws].mean(2).min(0),[.025,.975])
    per_task = {}
    for k,s in (("category",cat),("identity",~cat)):
        per_task[k] = dict(edited=int(flags[s].sum()),skipped=int((~flags[s]).sum()),
                           **crossover(off[s],on[s],y[s]))
    cross = crossover(off,on,y)
    checks = dict(logp_ci_positive=bool(ci[0]>0),
                  within_task_routing=any(t["edited"]>0 and t["skipped"]>0 for t in per_task.values()),
                  strict_crossover=cross["on_rescues"]>0 and cross["off_rescues"]>0,
                  strict_accuracy_beats_all=stats["learned"]["both_orders_accuracy"] >
                    max(v["both_orders_accuracy"] for k,v in stats.items() if k!="learned"))
    return dict(n_items=len(ix), n_questions=len(rows), n_pairs=len(rows)//2,
                policies=stats, by_task=per_task, crossover=cross, checks=checks,
                gain_vs_best_baseline=float(gains.mean(1).min()), paired_item_ci=ci.tolist(),
                passed=all(checks.values()))


def pack(rows, off, on, X, gate, live=None):
    pred = G.predict(gate,X)
    return [dict(**r,off_margin=float(off[i]),on_margin=float(on[i]),
                 features=X[i].tolist(),predicted_delta=float(pred[i]),
                 edit=bool(pred[i]>0),
                 **({} if live is None else {"live_margin":float(live[i])}))
            for i,r in enumerate(rows)]


def execute(args):
    import torch
    import transformers
    import common as C
    import iris as I
    from bridge import vocab_words
    if args.smoke:
        extra = [w for ws in I.BANK.values() for w in ws]+list(I.BANK)
        extra += ["zeta","quartz","amber","onyx","ivory","velvet","silvered","paper",
                  "glass","frost","field","chalk","linen","cloud","lantern","ribbon"]
        extra += [PREFIX+"A: B: Item: Answer: yes no Yes No"]+[s for pair in FRAMES for s in pair]
        tok = C.StubTokenizer(extra+[C.SHOTS])
        torch.manual_seed(SEED)
        torch.set_num_threads(1)
        cfg = transformers.Qwen3Config(vocab_size=len(tok.vocab),hidden_size=32,intermediate_size=64,
            num_hidden_layers=2,num_attention_heads=4,num_key_value_heads=2,head_dim=8,
            max_position_embeddings=256,tie_word_embeddings=True)
        r = C.Reader(transformers.Qwen3ForCausalLM(cfg),tok,"cpu","tiny-random-Qwen3")
    else:
        if args.device == "cuda" and not torch.cuda.is_available():
            raise SystemExit("CUDA unavailable; use CUDA PyTorch or --device cpu")
        r = C.load(args.model,args.device,dtype=torch.float16 if args.device=="cuda" else torch.float32,
                   revision=args.revision)
    # Engine scores its two configured token groups at the real final token.
    r.yes,r.no = r._first_ids(["A"]),r._first_ids(["B"])
    if len(r.yes)!=1 or len(r.no)!=1 or r.yes==r.no:
        raise ValueError("A and B must be distinct leading-space single tokens")
    layer = (r.n_layers-1)//2
    engine = G.Engine(r,layer,torch)
    families = {f:[w for w in ws if w not in I.EXCLUDE and r.single(w)] for f,ws in I.BANK.items()}
    rows = materials(families)
    cal,test = ([row for row in rows if row["split"]==s] for s in ("cal","test"))
    validate_pairs(cal); validate_pairs(test)
    assert {r["item"] for r in cal}.isdisjoint(r["item"] for r in test)
    banned = {w for ws in I.BANK.values() for w in ws}|set(I.BANK)
    n = 12 if args.smoke else 512
    vocab = vocab_words(r,banned,n)
    if len(vocab)<n:
        raise ValueError("Too few disjoint generic vocabulary words")
    states = engine.measure([dict(prefix="Item:",item=w) for w in vocab],"basis",args.batch_size)["states"]
    mean,axes = pca(states)
    cache,metrics = [],[]
    for i in range(3):
        engine.install(mean,axes[:,i])
        print(f"Calibration PC{i+1}: {len(cal)} prompts x ON/OFF",flush=True)
        off,on,X = G.responses(engine,cal,args.batch_size)
        cache.append((off,on,X))
        metrics.append(crossover(off,on,labels(cal)))
        print(metrics[-1],flush=True)
    i = choose(metrics)
    off,on,X = cache[i]
    gate,reward,shift = calibration(cal,off,on,X)
    engine.install(mean,axes[:,i])
    out = Path(args.out or ("runs/balanced_gate_smoke" if args.smoke else "runs/balanced_gate_qwen"))
    out.mkdir(parents=True,exist_ok=True)
    fitted = dict(seed=SEED,model=r.name,revision=getattr(r.model.config,"_commit_hash",None),
        dtype=str(next(r.model.parameters()).dtype),layer_one_based=layer+1,selected_pc=i+1,
        calibration_candidates=metrics,gate=gate,task_rewards=reward,margin_shifts=shift,
        vocab=vocab,features=G.FEATURES,axis_sha256=hashlib.sha256(axes[:,i].tobytes()).hexdigest(),
        torch=torch.__version__,transformers=transformers.__version__,batch_size=args.batch_size,smoke=args.smoke)
    G.save(out/"fitted.json",fitted)
    np.savez(out/"basis.npz",mean=mean,axes=axes,axis=axes[:,i])
    print(f"Frozen PC{i+1}. Held-out evaluation: {len(test)} prompts",flush=True)
    a,b,Y = G.responses(engine,test,args.batch_size)
    live = engine.measure(test,"gate",args.batch_size,gate)
    flags = G.predict(gate,Y)>0
    err = float(np.max(abs(np.where(flags,b,a)-live["margin"])))
    if not np.array_equal(flags,live["flags"]) or err>0.04:
        raise RuntimeError(f"Live/replay mismatch: {err}")
    result = evaluate(test,a,b,Y,gate,reward,shift,live["margin"].astype(float))
    result.update(selected_pc=i+1,calibration_candidates=metrics,max_live_margin_error=err,smoke=args.smoke)
    G.save(out/"pairs.json",pack(cal,off,on,X,gate)+pack(test,a,b,Y,gate,live["margin"]))
    G.save(out/"summary.json",result)
    import json
    print(json.dumps(result,indent=2),flush=True)
    print(f"{'SMOKE ONLY' if args.smoke else ('PASS' if result['passed'] else 'NO PASS')} | {out/'summary.json'}")


def self_test():
    rows = materials({f:[f+chr(97+i) for i in range(7)] for f in ("a","b","c")})
    cal,test = ([r for r in rows if r["split"]==s] for s in ("cal","test"))
    validate_pairs(cal); validate_pairs(test)
    assert {r["item"] for r in cal}.isdisjoint(r["item"] for r in test)
    assert {r["frame"] for r in test}=={2,3}
    y = labels(test)
    off = (2*y-1)*np.tile([1.,1.,-1.,-1.],len(test)//8).repeat(2)
    on = -off
    cross = crossover(off,on,y)
    assert cross["on_rescues"] == cross["off_rescues"] > 0
    assert cross["pair_oracle_accuracy"]==1.
    assert np.allclose(pairmean(goldmargin(off,y)),pairmean(goldmargin(off+7,y)))
    X = G.features(test,np.sign(goldmargin(on,y)),np.ones(len(test)))
    gate,reward,shift = calibration(test,off,on,X)
    flags = G.predict(gate,X)>0
    assert evaluate(test,off,on,X,gate,reward,shift,np.where(flags,on,off))["passed"]
    assert not evaluate(test,off,off,X,gate,reward,shift,off)["passed"]
    mean,axes = pca(np.random.default_rng(42).normal(size=(12,7)))
    assert np.allclose(axes.T@axes,np.eye(3),atol=1e-6)
    assert choose([dict(on_rescues=3,off_rescues=0,pair_oracle_gain=10),
                   dict(on_rescues=2,off_rescues=2,pair_oracle_gain=1)])==1
    print("PASS: disjoint splits, reversal, bias cancellation, crossover, gate, zero-effect control, PCA selection")


if __name__=="__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--self-test",action="store_true")
    p.add_argument("--smoke",action="store_true")
    p.add_argument("--model",default="Qwen/Qwen3-1.7B")
    p.add_argument("--revision",default=None)
    p.add_argument("--device",choices=("cuda","cpu"),default="cuda")
    p.add_argument("--batch-size",type=int,default=4)
    p.add_argument("--out",default=None)
    args = p.parse_args()
    if args.batch_size<1:
        p.error("--batch-size must be positive")
    self_test() if args.self_test else execute(args)
