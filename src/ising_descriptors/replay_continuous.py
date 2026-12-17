#!/usr/bin/env python3
"""Refit the locked model choices on archived training features, not test labels.
This reproduces independent predictions without loading serialized estimators.
"""
from pathlib import Path
import json,os,sys
import numpy as np
ROOT=Path(__file__).resolve().parents[2];R=ROOT;C=R/'reports/results/continuous';B=R/'data/continuous'
from ising_descriptors import continuous as reg
from threadpoolctl import threadpool_limits
s=json.loads((C/'training_summary.json').read_text()); n=s['chosen_training_budget'];assert n==250
with np.load(B/'train_bank.npz',allow_pickle=False) as train, np.load(B/'test_bank.npz',allow_pickle=False) as test, np.load(C/'test_predictions.npz',allow_pickle=False) as saved, threadpool_limits(limits=2):
    assert not set(train['seeds'])&set(test['seeds']);assert np.array_equal(test['y'],saved['y']);y=train['y'][:n]; actual={}
    for key in reg.FIT_METHODS:
        X=train[key][:n]; Xt=test[key]; valid=np.isfinite(X).all(axis=1); test_valid=np.isfinite(Xt).all(axis=1)
        model=reg.model(s['selection'][key]['name']);model.fit(X[valid],y[valid]);p=np.full(len(Xt),float(y.mean()));p[test_valid]=np.clip(model.predict(Xt[test_valid]),-1,1);actual[key]=p
    actual['physics_pair_observed']=actual['learned_pair'];actual['mean']=np.full(len(test['y']),float(y.mean()))
    for key,p in actual.items():
        maxerr=np.max(np.abs(p-saved[key]));print(f'{key:28s} max prediction delta = {maxerr:.3g}');assert np.allclose(p,saved[key],atol=1e-8,rtol=1e-8),key
print('PASS: locked model choices refitted from saved features; all independent predictions match.')
