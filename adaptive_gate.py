"""A learned gate for one PC1 intervention in frozen Qwen. See ADAPTIVE_GATE.md."""
import argparse
from collections import defaultdict
import hashlib
import json
from pathlib import Path
import random

import numpy as np

SEED = 2801
FRAMES = (
    ("Is the item exactly the word '{probe}'?", "Is the item a member of the category '{probe}'?"),
    ("Does the item match the name '{probe}'?", "Does the item belong to the group '{probe}'?"),
    ("Is '{probe}' the exact name shown?", "Is '{probe}' a category for the item shown?"),
    ("Would the item repeat the word '{probe}'?", "Would the item be classified under '{probe}'?"),
)
PREFIX = "Give a yes or no answer.\n"
FEATURES = ("category", "pc1", "abs_pc1", "rms", "category_x_pc1", "category_x_abs", "category_x_rms")


def materials(families, seed):
    rng = random.Random(seed)
    partitions = {"cal": {}, "test": {}}
    for f, words in sorted(families.items()):
        ws = sorted(set(words))
        if len(ws) < 4:
            continue
        rng.shuffle(ws)
        n = max(2, len(ws)//3)
        partitions["test"][f], partitions["cal"][f] = ws[:n], ws[n:]
    if len(partitions["test"]) < 2:
        raise ValueError("Need at least two eligible families")
    rows = []
    for split, groups in partitions.items():
        frames = (0, 1) if split == "cal" else (2, 3)
        for family, words in groups.items():
            for item in words:
                decoy = rng.choice([w for w in words if w != item])
                unrelated = rng.choice([f for f in groups if f != family])
                for frame in frames:
                    for task, yes, no in (("identity",item,decoy), ("category",family,unrelated)):
                        for label, probe in ((1,yes), (0,no)):
                            question = FRAMES[frame][task=="category"].format(probe=probe)
                            rows.append(dict(split=split, family=family, item=item, frame=frame, task=task,
                                             probe=probe, label=label, prefix=PREFIX+question+"\nItem:"))
    return rows


def features(rows, coords, rms):
    task = np.array([float(r["task"]=="category") for r in rows])
    return np.column_stack((task, coords, abs(coords), rms, task*coords, task*abs(coords), task*rms))


def utility(margins, labels):
    """Gold log probability conditional on the two answer classes, in nats."""
    return -np.logaddexp(0., -(2*labels-1)*margins)


def fit(X, delta):
    center, scale = X.mean(0), X.std(0)
    scale[scale < 1e-8] = 1.
    Z = (X-center)/scale
    weights = np.linalg.solve(Z.T@Z/len(Z)+0.1*np.eye(Z.shape[1]),
                              Z.T@(delta-delta.mean())/len(Z))
    return dict(center=center.tolist(),scale=scale.tolist(),weights=weights.tolist(),bias=float(delta.mean()))


def predict(gate, X):
    return ((X-gate["center"])/gate["scale"])@gate["weights"]+gate["bias"]


def leading(states):
    mean = states.mean(0)
    centered = states-mean
    # Smaller sample Gram matrix. Sign only fixes the coordinate convention.
    _, vecs = np.linalg.eigh(centered@centered.T)
    axis = centered.T@vecs[:,-1]
    length = np.linalg.norm(axis)
    if length < 1e-8:
        raise ValueError("No vocabulary variance")
    axis /= length
    if axis[np.argmax(abs(axis))] < 0:
        axis *= -1
    return mean, axis


class Engine:
    def __init__(self, reader, layer, torch, answer_ids=None):
        self.r, self.layer, self.torch = reader, layer, torch
        self.positive, self.negative = (reader.yes, reader.no) if answer_ids is None else answer_ids
        self.block = reader.layers[layer]
        self.mean = self.axis = None

    def encode(self, row):
        text = row["prefix"]+" "+row["item"]+row.get("suffix","\nAnswer:")
        start = len(row["prefix"])+1
        end = start+len(row["item"])
        enc = self.r.tok(text, add_special_tokens=False, return_offsets_mapping=True)
        hits = [i for i,(a,b) in enumerate(enc["offset_mapping"]) if a<end and b>start]
        if len(hits)!=1 or enc["offset_mapping"][hits[0]][1]!=end:
            raise ValueError("Item tokenization mismatch: "+row["item"])
        return enc["input_ids"], hits[0]

    def batch(self, rows, mode, gate=None):
        import common as C
        torch,r = self.torch,self.r
        data = [self.encode(row) for row in rows]
        lens = [len(ids) for ids,_ in data]
        x = torch.full((len(data),max(lens)),r.pad,dtype=torch.long)
        mask = torch.zeros_like(x)
        for i,(ids,_) in enumerate(data):
            x[i,:len(ids)] = torch.tensor(ids)
            mask[i,:len(ids)] = 1
        ar = torch.arange(len(data),device=r.device)
        pos = torch.tensor([p for _,p in data],device=r.device)
        observed = {}
        def hook(mod, inp, out):
            h = C._hs(out)
            raw = h[ar,pos].float()
            if mode=="basis":
                observed["states"] = raw.detach().cpu().numpy()
                return
            shifted = raw-self.mean
            coord = shifted@self.axis
            rms = shifted.square().mean(1).sqrt()
            F = features(rows,coord.detach().cpu().numpy(),rms.detach().cpu().numpy())
            flags = predict(gate,F)>0 if mode=="gate" else np.full(len(rows),mode=="on")
            observed.update(X=F,flags=flags)
            if not flags.any():
                return
            copy = h.clone()
            active = torch.as_tensor(flags,device=r.device)
            copy[ar[active],pos[active]] = (raw[active]-coord[active,None]*self.axis).to(h.dtype)
            return C._replace(out,copy)
        with torch.inference_mode():
            handle = self.block.register_forward_hook(hook)
            try:
                logits = r.model(input_ids=x.to(r.device),attention_mask=mask.to(r.device),use_cache=False).logits
            finally:
                handle.remove()
            if mode!="basis":
                last = logits[ar,torch.tensor(lens,device=r.device)-1].float()
                margin = last[:,self.positive].logsumexp(1)-last[:,self.negative].logsumexp(1)
                observed["margin"] = margin.cpu().numpy()
        return observed

    def measure(self, rows, mode, batch_size, gate=None):
        buffers = defaultdict(list)
        for i in range(0,len(rows),batch_size):
            for k,v in self.batch(rows[i:i+batch_size],mode,gate).items():
                buffers[k].append(v)
        return {k:np.concatenate(v) for k,v in buffers.items()}

    def install(self, mean, axis):
        self.mean,self.axis = [self.torch.tensor(v,device=self.r.device,dtype=self.torch.float32) for v in (mean,axis)]


def responses(engine,rows,batch):
    off = engine.measure(rows,"off",batch)
    on = engine.measure(rows,"on",batch)
    if not np.allclose(off["X"],on["X"],atol=1e-5,rtol=1e-5):
        raise ValueError("The intervention altered its own pre-action features")
    return off["margin"].astype(float),on["margin"].astype(float),off["X"]


def policies(rows, X, gate, task_means):
    cat = np.array([r["task"]=="category" for r in rows])
    return {"off":np.zeros(len(rows),bool),"on":np.ones(len(rows),bool),"category_only":cat,
            "task_fitted":np.where(cat,task_means["category"],task_means["identity"])>0,
            "learned":predict(gate,X)>0}


def report(rows, off, on, actions, live_margin=None):
    labels = np.array([r["label"] for r in rows])
    items = np.array([r["item"] for r in rows])
    words = sorted(set(items))
    group_ids = [np.flatnonzero(items==w) for w in words]
    rng = np.random.default_rng(SEED)
    draws = rng.integers(len(words),size=(3000,len(words)))
    scores,stats = {},{}
    for name,flags in actions.items():
        m = live_margin if name=="learned" and live_margin is not None else np.where(flags,on,off)
        scores[name] = utility(m,labels)
        acc = ((2*labels-1)*m>0).mean()
        stats[name] = dict(logp=float(scores[name].mean()),accuracy=float(acc),edit_rate=float(flags.mean()))
    # Compare against the best fixed policy *inside each paired item bootstrap*.
    base = [k for k in actions if k!="learned"]
    gains = np.array([[np.mean(scores["learned"][ix]-scores[k][ix]) for ix in group_ids] for k in base])
    boot = np.min(gains[:,draws].mean(2),axis=0)
    ci = np.quantile(boot,[.025,.975])
    tasks = {}
    delta=utility(on,labels)-utility(off,labels)
    for task in ("category","identity"):
        sel=np.array([r["task"]==task for r in rows])
        flags=actions["learned"][sel]
        tasks[task]=dict(edited=int(flags.sum()),skipped=int((~flags).sum()),
                         edit_helped=int((delta[sel]>0).sum()),edit_hurt=int((delta[sel]<0).sum()),
                         learned_gain_over_task_fitted=float((scores["learned"]-scores["task_fitted"])[sel].mean()))
    mixed=any(t["edited"] and t["skipped"] for t in tasks.values())
    return dict(n_items=len(words),n_questions=len(rows),policies=stats,by_task=tasks,
                gain_vs_best_fixed=float(gains.mean(1).min()),paired_word_ci=ci.tolist(),
                within_task_routing=bool(mixed),passed=bool(ci[0]>0 and mixed),
                paired_oracle_gain_over_off=float(np.maximum(delta,0).mean()))


def save(path, data):
    tmp=path.with_suffix(path.suffix+".tmp")
    tmp.write_text(json.dumps(data,indent=2,allow_nan=False)+"\n",encoding="utf-8")
    tmp.replace(path)


def execute(args):
    import torch
    import transformers
    import common as C
    import iris as I
    from bridge import vocab_words
    if args.smoke:
        extra = [w for words in I.BANK.values() for w in words]+["zeta","quartz","amber","onyx","ivory","velvet",
                 "silvered","paper","glass","frost","field","chalk","linen","cloud","lantern","ribbon"]+list(I.BANK)
        tok=C.StubTokenizer(extra+[C.SHOTS,"Item: Answer: yes no Yes No"]+[s for pair in FRAMES for s in pair])
        torch.manual_seed(SEED)
        cfg=transformers.Qwen3Config(vocab_size=len(tok.vocab),hidden_size=32,intermediate_size=64,
                num_hidden_layers=2,num_attention_heads=4,num_key_value_heads=2,head_dim=8,
                max_position_embeddings=256,tie_word_embeddings=True)
        r=C.Reader(transformers.Qwen3ForCausalLM(cfg),tok,"cpu","tiny-random-Qwen3")
        torch.set_num_threads(1)
    else:
        if args.device=="cuda" and not torch.cuda.is_available():
            raise SystemExit("CUDA is unavailable in this Python. Use your CUDA PyTorch environment or --device cpu.")
        dtype=torch.float16 if args.device=="cuda" else torch.float32
        r=C.load(args.model,args.device,dtype=dtype,revision=args.revision)
    layer=(r.n_layers-1)//2
    engine=Engine(r,layer,torch)
    families={f:[w for w in ws if w not in I.EXCLUDE and r.single(w)] for f,ws in I.BANK.items()}
    rows=materials(families,SEED)
    banned={w for ws in I.BANK.values() for w in ws}|set(I.BANK)
    vocab=vocab_words(r,banned,12 if args.smoke else 512)
    if len(vocab)<(8 if args.smoke else 512):
        raise ValueError("Too few disjoint generic PCA words")
    basis_rows=[dict(prefix="Item:",item=w) for w in vocab]
    print(f"Fitting PC1 on {len(vocab)} generic words at block {layer+1}/{r.n_layers}",flush=True)
    states=engine.measure(basis_rows,"basis",args.batch_size)["states"]
    mean,axis=leading(states)
    engine.install(mean,axis)
    fold={s:[r for r in rows if r["split"]==s] for s in ("cal","test")}
    print(f"Calibration: {len(fold['cal'])} paired questions",flush=True)
    a,b,X=responses(engine,fold["cal"],args.batch_size)
    labels=np.array([r["label"] for r in fold["cal"]])
    delta=utility(b,labels)-utility(a,labels)
    gate=fit(X,delta)
    task_means={task:float(delta[[r["task"]==task for r in fold["cal"]]].mean()) for task in ("category","identity")}
    out=Path(args.out or ("runs/adaptive_gate_smoke" if args.smoke else "runs/adaptive_gate_qwen"))
    out.mkdir(parents=True,exist_ok=True)
    metadata=dict(model=r.name,revision=getattr(r.model.config,"_commit_hash",None),seed=SEED,
        dtype=str(next(r.model.parameters()).dtype),layer_one_based=layer+1,features=FEATURES,gate=gate,
        calibration_task_means=task_means,vocab=vocab,torch=torch.__version__,transformers=transformers.__version__,
        batch_size=args.batch_size,smoke=args.smoke,axis_sha256=hashlib.sha256(axis.tobytes()).hexdigest())
    save(out/"fitted.json",metadata)
    np.savez(out/"basis.npz",mean=mean,axis=axis)
    print(f"Gate frozen. Held-out evaluation: {len(fold['test'])} questions",flush=True)
    c,d,Y=responses(engine,fold["test"],args.batch_size)
    actions=policies(fold["test"],Y,gate,task_means)
    live=engine.measure(fold["test"],"gate",args.batch_size,gate)
    replay_err=float(np.max(np.abs(np.where(actions["learned"],d,c)-live["margin"])))
    if not np.array_equal(live["flags"],actions["learned"]) or replay_err>0.04:
        raise RuntimeError(f"Live gate differs from counterfactual replay: {replay_err}")
    result=report(fold["test"],c,d,actions,live_margin=live["margin"].astype(float))
    result.update(smoke=args.smoke,max_live_margin_error=replay_err,live_logp=float(utility(live["margin"],
                  np.array([r["label"] for r in fold["test"]])).mean()))
    def pack(items,off,on,feats):
        return [dict(**row,off_margin=float(u),on_margin=float(v),features=f.tolist(),
                     predict_delta=float(pred)) for row,u,v,f,pred in zip(items,off,on,feats,predict(gate,feats))]
    held_out = pack(fold["test"],c,d,Y)
    for i,row in enumerate(held_out):
        row["live_margin"] = float(live["margin"][i])
        row["decisions"] = {name:bool(flags[i]) for name,flags in actions.items()}
    save(out/"pairs.json",pack(fold["cal"],a,b,X)+held_out)
    save(out/"summary.json",result)
    print(json.dumps(result,indent=2),flush=True)
    print(f"{'SMOKE ONLY' if args.smoke else ('PASS' if result['passed'] else 'NO PASS')} | {out/'summary.json'}")


def self_test():
    groups={f:[f+str(i) for i in range(7)] for f in ("a","b","c")}
    rows=materials(groups,SEED)
    splits=[{r["item"] for r in rows if r["split"]==s} for s in ("cal","test")]
    assert splits[0].isdisjoint(splits[1])
    for row in rows:
        if row["task"]=="identity":
            assert row["probe"] in splits[row["split"]=="test"]
    test=[r for r in rows if r["split"]=="test"]
    assert {r["frame"] for r in test}=={2,3}
    assert len(test)==8*len(splits[1])
    z=np.linspace(-3,3,len(test))
    X=features(test,z,np.ones(len(z)))
    g=fit(X,z)
    act=policies(test,X,g,{"category":1.,"identity":-1.})
    assert np.array_equal(act["learned"],z>0)
    on=z*np.array([2*r["label"]-1 for r in test]);off=np.zeros_like(z)
    assert report(test,off,on,act)["passed"]
    assert not report(test,off,off,act)["passed"]
    rng=np.random.default_rng(1)
    mean,axis=leading(rng.normal(size=(12,7)))
    sample=rng.normal(size=7)
    adjusted=sample-axis.dot(sample-mean)*axis
    assert abs(axis.dot(adjusted-mean))<1e-8
    print("PASS: split, paired labels, ridge gate, held-out score, zero-effect control, PC1 projection")


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--self-test",action="store_true",help="NumPy-only checks; no model download")
    p.add_argument("--smoke",action="store_true",help="Tiny randomly initialized Qwen3 on CPU, no download")
    p.add_argument("--model",default="Qwen/Qwen3-1.7B")
    p.add_argument("--revision",default=None)
    p.add_argument("--device",choices=("cuda","cpu"),default="cuda")
    p.add_argument("--batch-size",type=int,default=4)
    p.add_argument("--out",default=None)
    args=p.parse_args()
    if args.batch_size<1:
        p.error("--batch-size must be positive")
    if args.self_test:
        self_test()
    else:
        execute(args)
