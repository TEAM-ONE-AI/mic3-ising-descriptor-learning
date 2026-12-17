"""Signed-strength simulation, image features and calibration models; portable final experiment."""
from __future__ import annotations
import os,sys,json,time,hashlib,importlib.util,argparse
from pathlib import Path
for k in ("OMP_NUM_THREADS","OPENBLAS_NUM_THREADS","MKL_NUM_THREADS","NUMEXPR_NUM_THREADS"):os.environ[k]="2"
import numpy as np
from sklearn.model_selection import KFold
from sklearn.preprocessing import StandardScaler,PolynomialFeatures
from sklearn.linear_model import Ridge
from sklearn.neighbors import KNeighborsRegressor
from sklearn.pipeline import make_pipeline
from sklearn.metrics import r2_score
from threadpoolctl import threadpool_limits
ROOT=Path(__file__).resolve().parents[2]
OUT=ROOT/"reproduced"

from ising_descriptors.comparators import physics_histogram, patches
from ising_descriptors.learned_descriptors.api import KawasakiSimulator,register_image,posterior_spins,describe_posterior
from ising_descriptors.learned_descriptors import _core
METHODS=("learned_pair","physics_pair_observed","all_pair","physics_codebook_observed","pooled_kmeans12","exact_spin_nn_oracle")
FIT_METHODS=tuple(m for m in METHODS if m!="physics_pair_observed")
DIMS=(1,1,12,12,12,1)
SIZES=(50,100,250,500,750,1000)
CANDIDATES=tuple(f"ridge_d{d}_a{a}" for d in (1,2,3) for a in (.1,10.)) + tuple(f"knn_{k}" for k in (5,15,30))
STRENGTH_SEEDS={"train":350201001,"test":350301001}
SIM_BASE={"train":350200000,"test":350300000}
SWEEPS=300
N=1000
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def load(n):return json.loads((OUT/n).read_text(encoding="utf-8"))
def save(n,obj):
    with (OUT/n).open("x",encoding="utf-8") as f:json.dump(obj,f,indent=2,allow_nan=False)
def bank(split):
    # Reproducible, separately seeded strengths/nuisances; generate every case once.
    dest=OUT/f"{split}_bank.npz"
    assert not dest.exists()
    setup=json.loads((ROOT/"config/benchmark_nn_setup_v1.json").read_text(encoding="utf-8"))
    groups=setup["groups"];assert groups==[[7,11]]
    axis=np.asarray(setup["axis"],float);centers=np.asarray(setup["kmeans_centers"],float)
    assert axis.shape==(36,) and centers.shape==(12,324)
    ph=physics_histogram
    rng=np.random.default_rng(STRENGTH_SEEDS[split]);y=rng.uniform(-1,1,N);pitch=rng.choice([6,7,8],N);noise=rng.choice([.12,.17],N)
    seeds=np.arange(SIM_BASE[split],SIM_BASE[split]+N,dtype=np.int64)
    X={m:np.full((N,d),np.nan) for m,d in zip(METHODS,DIMS)}
    spins=np.empty((N,24,24),dtype=np.int8); meta=[];t0=time.perf_counter()
    for i,(w,seed,p,n) in enumerate(zip(y,seeds,pitch,noise)):
        weights=np.zeros(12);weights[[7,11]]=w
        s=KawasakiSimulator(24,weights).simulate(int(seed),sweeps=SWEEPS)[0]
        assert s.shape==(24,24) and s.sum()==259 and np.all((s==0)|(s==1))
        spins[i]=s
        X["exact_spin_nn_oracle"][i]=describe_posterior(s.astype(float),groups)
        raw,shift=_core.render_shift({"s":s,"seed":int(seed)},int(p),float(n),10000000)
        rec=dict(seed=int(seed),w=float(w),pitch=int(p),noise=float(n),shift=list(shift),raw_shape=list(raw.shape),raw_sha256=hashlib.sha256(np.ascontiguousarray(raw).tobytes()).hexdigest())
        try:
            rect,rmeta=register_image(raw);assert tuple(rmeta["estimated_lattice_shape"])==(24,24)
            q=posterior_spins(rect,axis)
            feat={"learned_pair":describe_posterior(q,groups),"physics_pair_observed":describe_posterior(q,[setup["settings"]["nn_indices"]]),"all_pair":describe_posterior(q,[[j] for j in range(12)]),"physics_codebook_observed":np.asarray(ph((q>=.5).astype(np.int8)),float)}
            patches_i=patches(rect); labels=np.argmin(((patches_i[:,None,:]-centers[None,:,:])**2).sum(axis=2),axis=1)
            feat["pooled_kmeans12"]=np.bincount(labels,minlength=12)/float(len(labels))
            for m,v in feat.items(): assert v.shape==(X[m].shape[1],) and np.isfinite(v).all(),m
            for m,v in feat.items():X[m][i]=v
            assert np.array_equal(X["learned_pair"][i],X["physics_pair_observed"][i])
            rec["status"]="ok"
        except Exception as e:
            # Do not silently drop or replace unsuccessful images. Common mean fallback for all image pipelines.
            for m in METHODS[:-1]: X[m][i]=np.nan
            rec["status"]="failure";rec["error"]=repr(e)
        meta.append(rec)
        if (i+1)%100==0:print(f"{split} {i+1}/{N} {time.perf_counter()-t0:.1f}s",flush=True)
    with dest.open("xb") as f: np.savez_compressed(f,y=y,pitch=pitch,noise=noise,seeds=seeds,spins=spins,**X)
    save(f"{split}_bank_metadata.json",dict(split=split,seed_rng=STRENGTH_SEEDS[split],seed_base=SIM_BASE[split],sweeps=SWEEPS,bank_sha256=sha(dest),records=meta,elapsed_seconds=time.perf_counter()-t0,failures=sum(r["status"]!="ok" for r in meta),note="Raw images are generated and described once; raw byte hashes, spins and renderer inputs allow exact reconstruction without storing bulky raw arrays."))
    return y,X
def model(name):
    if name.startswith("ridge"):
        _,d,a=name.split("_");return make_pipeline(StandardScaler(),PolynomialFeatures(int(d[1:]),include_bias=False),StandardScaler(),Ridge(alpha=float(a[1:])))
    return make_pipeline(StandardScaler(),KNeighborsRegressor(n_neighbors=int(name.split("_")[1]),weights="distance"))
def fitpred(name,X,y,tr,va,ret_model=False):
    valid=np.isfinite(X).all(axis=1); good=tr[valid[tr]];fallback=float(y[tr].mean())
    result=np.full(len(va),fallback);m=None
    if len(good)>=2:
        m=model(name)
        if name.startswith("knn") and len(good)<int(name.split("_")[1]):m=None
        if m is not None:
            m.fit(X[good],y[good]); ix=valid[va]
            if ix.any():result[ix]=np.clip(m.predict(X[va[ix]]),-1,1)
    return (result,m,fallback) if ret_model else result
def pick(X,y,idx,seed):
    folds=list(KFold(3,shuffle=True,random_state=seed).split(idx)); scores={}
    for name in CANDIDATES:
        e=[]
        for tr,va in folds:
            pred=fitpred(name,X,y,idx[tr],idx[va]);e.extend(np.abs(y[idx[va]]-pred))
        scores[name]=float(np.mean(e))
    return min(CANDIDATES,key=lambda n:scores[n]),scores
def metrics(y,p):
    return dict(mae=float(np.mean(abs(y-p))),rmse=float(np.sqrt(np.mean((y-p)**2))),r2=float(r2_score(y,p)),bias=float(np.mean(p-y)))
