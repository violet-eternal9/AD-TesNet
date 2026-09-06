#!/usr/bin/env python3
"""Paired McNemar and bootstrap comparison for two prediction JSONL files."""
import argparse, json
from pathlib import Path
import numpy as np

def load(path):
    rows = {r['path']: r for r in (json.loads(x) for x in Path(path).read_text().splitlines())}
    return rows

def main():
    p=argparse.ArgumentParser(); p.add_argument('--reference', type=Path, required=True); p.add_argument('--candidate', type=Path, required=True); p.add_argument('--out', type=Path, required=True); p.add_argument('--seed', type=int, default=42); p.add_argument('--bootstrap', type=int, default=20000); a=p.parse_args()
    ref, cand = load(a.reference), load(a.candidate); keys=sorted(set(ref)&set(cand));
    r=np.array([bool(ref[k]['correct']) for k in keys]); c=np.array([bool(cand[k]['correct']) for k in keys])
    b01=int((r & ~c).sum()); b10=int((~r & c).sum()); n=len(keys)
    # Exact two-sided McNemar test by binomial enumeration.
    from math import comb
    m=b01+b10; tail=sum(comb(m,i) for i in range(min(b01,b10)+1))*2/(2**m) if m else 1.0
    pval=min(1.0, tail)
    rng=np.random.default_rng(a.seed); idx=rng.integers(0,n,size=(a.bootstrap,n)); dif=(c[idx].mean(1)-r[idx].mean(1));
    result={'samples':n,'reference_accuracy':float(r.mean()),'candidate_accuracy':float(c.mean()),'candidate_minus_reference':float(c.mean()-r.mean()),'reference_only_correct':b01,'candidate_only_correct':b10,'mcnemar_exact_p':pval,'bootstrap_95ci':[float(np.quantile(dif,.025)),float(np.quantile(dif,.975))]}
    a.out.parent.mkdir(parents=True,exist_ok=True); a.out.write_text(json.dumps(result,indent=2)+'\n'); print(json.dumps(result,indent=2))
if __name__=='__main__': main()
