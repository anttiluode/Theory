"""Order-reversed A/B follow-up to adaptive_gate.py; uses the published PC1 basis."""
import argparse
from collections import defaultdict
import hashlib
import json
from pathlib import Path

import numpy as np

import adaptive_gate as G

ROOT = Path(__file__).resolve().parent
SOURCE = ROOT / "runs" / "adaptive_gate_qwen"
FRAMES = (
    ("Choose the option that repeats the item exactly.", "Choose the category the item belongs to."),
    ("Which option gives the item's name?", "Which option gives the item's category?"),
    ("Pick the exact word shown as the item.", "Pick the group that contains the item."),
    ("Select the item's original name.", "Select the class the item belongs to."),
)
POLICIES = ("off", "on", "category_only", "task_fitted", "letter_offset", "learned")


def load_design():
    meta = json.loads((SOURCE/"fitted.json").read_text(encoding="utf-8"))
    with np.load(SOURCE/"basis.npz", allow_pickle=False) as basis:
        mean, axis = basis["mean"], basis["axis"]
    if hashlib.sha256(axis.tobytes()).hexdigest() != meta["axis_sha256"]:
        raise ValueError("Stored PC1 differs from fitted.json")
    if meta["smoke"] or not meta["revision"] or mean.shape != axis.shape:
        raise ValueError("Expected the real-model PCA fit and pinned model revision")
    # Consume only the old stimuli. Previous model outcomes never enter this task.
    bank = defaultdict(dict)
    for r in json.loads((SOURCE/"pairs.json").read_text(encoding="utf-8")):
        key = (r["split"],r["item"],r["family"],r["task"],r["frame"])
        bank[key][r["label"]] = r["probe"]
    folds = {"cal": [], "test": []}
    for (split,item,family,task,frame), probes in sorted(bank.items()):
        if set(probes)!={0,1} or probes[0]==probes[1]:
            raise ValueError("Unpaired options")
        prefix = FRAMES[frame][task=="category"]+" Answer with A or B.\nItem:"
        # Question is visible to the gate; candidate names and their order come later.
        for label in (1,0):
            a,b = probes[label],probes[1-label]
            folds[split].append(dict(item=item,family=family,task=task,frame=frame,label=label,
                prefix=prefix,suffix=f"\nA: {a}\nB: {b}\nAnswer:",a=a,b=b))
    if {r["item"] for r in folds["cal"]} & {r["item"] for r in folds["test"]}:
        raise ValueError("Split overlap")
    return meta,mean,axis,folds


def pair_view(x):
    return np.asarray(x).reshape(-1,2)


def correct_pairs(m):
    return (m[:,0]>0) & (m[:,1]<0)


def reward(m):
    return G.utility(m,np.array([1,0])).mean(axis=1)


def fit_offset(m):
    # Fit just one intercept by maximizing balanced calibration A/B log likelihood.
    lo,hi=-100.,100.
    for _ in range(64):
        mid=(lo+hi)/2
        if (1/(1+np.exp(-np.clip(m+mid,-100,100)))).mean()>.5:
            hi=mid
        else:
            lo=mid
    return (lo+hi)/2


def controls(rows, X, gate, task_means, offset, off, on):
    actions=G.policies(rows,X,gate,task_means)
    margins={k:pair_view(np.where(v,on,off)) for k,v in actions.items()}
    margins["letter_offset"]=pair_view(off+offset)
    return actions,margins


def analyse(rows, margins, flags):
    off,on=margins["off"],margins["on"]
    scores={k:correct_pairs(v) for k,v in margins.items()}
    items=np.array([r["item"] for r in rows[::2]])
    words=sorted(set(items))
    groups=[np.flatnonzero(items==w) for w in words]
    def count(mask):
        return int(mask.sum())
    def overlap(sel):
        a,b=scores["off"][sel],scores["on"][sel]
        return dict(both=count(a&b),off_only=count(a&~b),on_only=count(~a&b),neither=count(~a&~b),
                    oracle=count(a|b))
    baseline=[k for k in POLICIES if k!="learned"]
    diffs=scores["learned"].astype(float)-np.array([scores[k] for k in baseline],dtype=float)
    by_word=np.stack([diffs[:,ids].mean(axis=1) for ids in groups],axis=1)
    samples=np.random.default_rng(2811).integers(len(words),size=(3000,len(words)))
    low,high=np.quantile(by_word[:,samples].mean(axis=2).min(axis=0),[.025,.975])
    summary={}
    for name,m in margins.items():
        # A constant A preference cancels from the difference between orderings.
        content=(m[:,0]-m[:,1])/2
        letter=(m[:,0]+m[:,1])/2
        summary[name]=dict(both_orders_correct=count(scores[name]),
            per_prompt_accuracy=float(np.mean(np.c_[m[:,0]>0,m[:,1]<0])),
            mean_gold_logp=float(reward(m).mean()),mean_content_margin=float(content.mean()),
            mean_A_bias=float(letter.mean()),same_letter_both_orders=count((m[:,0]*m[:,1])>0))
    tasks=np.array([r["task"] for r in rows[::2]])
    toggle=pair_view(flags["learned"])
    if np.any(toggle[:,0]!=toggle[:,1]):
        raise RuntimeError("The gate changed actions under reversal")
    by_task={}
    for t in ("identity","category"):
        sel=tasks==t
        by_task[t]=dict(**overlap(sel),pairs=count(sel),gate_on=count(toggle[sel,0]),
                        learned_correct=count(scores["learned"][sel]))
    opportunities=overlap(np.ones(len(items),bool))
    mixed=any(0<t["gate_on"]<t["pairs"] for t in by_task.values())
    headroom=opportunities["off_only"]>0 and opportunities["on_only"]>0
    return dict(items=len(words),pairs=len(items),prompts=len(rows),policies=summary,
                knob=opportunities,by_task=by_task,bidirectional_rescues=headroom,
                gain_vs_best_control=float(by_word.mean(axis=1).min()),word_bootstrap_ci=[float(low),float(high)],
                gate_passed=bool(headroom and mixed and low>0))


def letters(reader):
    ids=[]
    for s in (" A"," B"):
        pieces=reader.tok(s,add_special_tokens=False)["input_ids"]
        prefix=reader.tok("Answer:",add_special_tokens=False)["input_ids"]
        full=reader.tok("Answer:"+s,add_special_tokens=False)["input_ids"]
        if len(pieces)!=1 or full!=prefix+pieces:
            raise ValueError(f"Invalid answer token at prompt boundary: {s!r}")
        ids.append(pieces)
    if ids[0]==ids[1]:
        raise ValueError("A and B map to the same token")
    return ids


def run(args):
    import torch
    import transformers
    import common as C
    meta,mean,axis,folds=load_design()
    if args.device=="cuda" and not torch.cuda.is_available():
        raise SystemExit("CUDA unavailable; use the same Python as the first Qwen run.")
    name=meta["model"].split("@")[0]
    r=C.load(name,args.device,dtype=torch.float16 if args.device=="cuda" else torch.float32,
             revision=meta["revision"])
    answer_ids=letters(r)
    engine=G.Engine(r,meta["layer_one_based"]-1,torch,answer_ids=answer_ids)
    engine.install(mean,axis)
    out=Path(args.out)
    out.mkdir(parents=True,exist_ok=True)
    raw=[]
    for split,rows in folds.items():
        print(f"{split}: measuring ON and OFF on {len(rows)//2} reversed pairs",flush=True)
        off,on,X=G.responses(engine,rows,args.batch_size)
        # Right padding and a common prefix up to the intervention ensure the
        # causal hidden state cannot use the option order. Check the actual hook.
        error=float(np.abs(X[::2]-X[1::2]).max())
        if error>1e-4:
            raise RuntimeError(f"Order leaked into pre-action features (max difference {error})")
        if split=="cal":
            effect=reward(pair_view(on))-reward(pair_view(off))
            gate=G.fit(X[::2],effect)
            task_means={t:float(effect[[r["task"]==t for r in rows[::2]]].mean()) for t in ("category","identity")}
            offset=fit_offset(off)
            G.save(out/"fitted.json",dict(model=name,revision=meta["revision"],axis_sha256=meta["axis_sha256"],
                layer=meta["layer_one_based"],gate=gate,task_means=task_means,letter_offset=offset,
                features=G.FEATURES,answer_ids=answer_ids,torch=torch.__version__,transformers=transformers.__version__,
                batch_size=args.batch_size,device=args.device,dtype=str(next(r.model.parameters()).dtype)))
        flags,margins=controls(rows,X,gate,task_means,offset,off,on)
        if split=="test":
            live=engine.measure(rows,"gate",args.batch_size,gate)
            error_live=float(np.abs(live["margin"]-margins["learned"].ravel()).max())
            if error_live>0.04 or not np.array_equal(live["flags"],flags["learned"]):
                raise RuntimeError(f"Live gate replay mismatch: {error_live}")
            margins["learned"]=pair_view(live["margin"].astype(float))
            result=analyse(rows,margins,flags)
            result.update(max_live_error=error_live,max_pair_feature_difference=error)
        for i,row in enumerate(rows):
            raw.append(dict(**row,split=split,off=float(off[i]),on=float(on[i]),features=X[i].tolist(),
                edit=bool(flags["learned"][i]),gate_margin=float(margins["learned"].ravel()[i])))
    G.save(out/"pairs.json",raw)
    G.save(out/"summary.json",result)
    print(json.dumps(result,indent=2))
    print("Saved",out/"summary.json")


def self_test():
    _,_,_,folds=load_design()
    for rows in folds.values():
        for a,b in zip(rows[::2],rows[1::2]):
            assert a["item"]==b["item"] and a["prefix"]==b["prefix"]
            assert (a["a"],a["b"])==(b["b"],b["a"]) and (a["label"],b["label"])==(1,0)
    rows=folds["test"]
    n=len(rows)//2
    off=np.tile([1.,-1.],(n,1))
    on=off.copy()
    off[::2]=[1.,1.]
    on[1::2]=[-1.,-1.]
    assert abs(fit_offset(np.array([-1.,1.])+2.)+2.)<1e-8
    flags=np.repeat(np.arange(n)%2==0,2)
    margins={k:off.copy() for k in POLICIES}
    margins.update(on=on,learned=np.where(flags.reshape(n,2),on,off))
    res=analyse(rows,margins,{"learned":flags})
    assert res["knob"]["on_only"]==len(off[::2]) and res["knob"]["off_only"]==len(off[1::2])
    assert res["policies"]["learned"]["both_orders_correct"]==n
    margins={k:off+3 for k in POLICIES}
    assert not analyse(rows,margins,{"learned":flags})["gate_passed"]
    print("Passed: committed basis, exact splits, reversed pairs, letter shift, rescue counts and null control.")
    print("Calibration and test prompt counts:",len(folds["cal"]),len(rows))


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--device",default="cuda",choices=["cuda","cpu"])
    p.add_argument("--batch-size",type=int,default=4)
    p.add_argument("--out",default=str(ROOT/"runs"/"reversal_gate_qwen"))
    p.add_argument("--self-test",action="store_true")
    args=p.parse_args()
    if args.batch_size<1:
        p.error("batch size must be positive")
    if args.self_test:
        self_test()
    else:
        run(args)
