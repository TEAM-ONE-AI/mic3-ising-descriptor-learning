#!/usr/bin/env python3
"""Verify original evidence and recalculate benchmark metrics; no MC or pickle loads."""
from pathlib import Path
import hashlib, json, math, sys
import numpy as np
ROOT=Path(__file__).resolve().parents[1]
R=ROOT; C=ROOT/'reports/results/continuous'; B=ROOT/'data/continuous'
def load(p): return json.loads(p.read_text(encoding='utf-8'))
def sha(p): return hashlib.sha256(p.read_bytes()).hexdigest()
def check(p,h):
    if sha(p)!=h: raise ValueError(f'Hash mismatch: {p}')
def close(a,b):
    if not math.isclose(float(a),float(b),rel_tol=1e-10,abs_tol=1e-12): raise ValueError((a,b))
def main():
    manifest=load(ROOT/'data/manifest.json')['files']
    for item in manifest: check(ROOT/item['path'],item['sha256'])
    print(f'PASS: {len(manifest)} curated source/data hashes')
    t=load(C/'test_summary.json'); tr=load(C/'training_summary.json')
    with np.load(C/'test_predictions.npz',allow_pickle=False) as d, np.load(B/'train_bank.npz',allow_pickle=False) as train, np.load(B/'test_bank.npz',allow_pickle=False) as test:
        y=d['y']; assert len(y)==1000 and not set(train['seeds'])&set(test['seeds']); assert np.array_equal(d['seed'],test['seeds']); assert np.array_equal(y,test['y'])
        assert np.array_equal(d['learned_pair'],d['physics_pair_observed']); assert np.array_equal(test['learned_pair'],test['physics_pair_observed']); assert tr['chosen_training_budget']==250
        print('\nContinuous independent test (1000 cases; 250 fitted training cases)')
        print(f'{"Method":28s} {"MAE":>10s} {"R2":>10s}')
        for k,r in t['results'].items():
            e=d[k]-y; mae=np.abs(e).mean(); rmse=np.sqrt(np.mean(e**2)); r2=1-np.sum(e**2)/np.sum((y-y.mean())**2)
            for a,b in [(mae,r['mae']),(rmse,r['rmse']),(r2,r['r2'])]:close(a,b)
            print(f'{k:28s} {mae:10.5f} {r2:10.5f}')
    a=load(R/'reports/results/adaptive_support/all_pair_equivalence_audit_summary_v3.json'); rows=[x['methods']['all_pairs_480'] for x in a['per_case']]; support=sum(x['exact_offset_support'] for x in rows); groups=sum(x['exact_group_partition'] for x in rows); assert (len(rows),support,groups)==(15,15,14)
    print(f'\nAll-pair audit: {support}/15 support, {groups}/15 exact grouping (saved per-case evidence)')
    timing=load(R/'reports/results/timing/timing_results.json')
    for method,s in timing['timing_summary'].items():
        samples=[r["raw_to_prediction_ms"] for r in timing["raw_timing_samples"] if r["method"]==method]
        assert len(samples)==300; close(np.median(samples),s["raw_to_prediction_ms"]["median_ms"])
        print(f'{method}: historical median raw-to-prediction {np.median(samples):.3f} ms')
    print('\nPASS: archive evidence, continuous metrics, support aggregation and timing summaries.')
if __name__=='__main__':main()
