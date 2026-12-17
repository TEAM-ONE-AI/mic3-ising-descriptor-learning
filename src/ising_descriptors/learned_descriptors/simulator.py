"""Fixed-composition periodic Kawasaki Monte Carlo, dimensionless energy.
Sparse directed neighbor tables; no dependence on simulator labels in learner.
Offsets and weights follow pair_core.raw_sets order. One sweep = n*n proposals.
"""
import math
import numpy as np
from ._core import raw_sets

class Kawasaki:
    def __init__(self,n,weights):
        if not isinstance(n,int) or n<5: raise ValueError('n must be >=5')
        self.n=n; self.size=n*n
        self.weights=np.asarray(weights,dtype=float).copy()
        if self.weights.shape!=(len(raw_sets),) or not np.isfinite(self.weights).all(): raise ValueError('invalid weights')
        ids=np.arange(self.size).reshape(n,n)
        self.neighbors=[]; directed=[]
        for ds,w in zip(raw_sets,self.weights):
            if w!=0:
                for d in ds: directed.append((np.roll(ids,tuple(-v for v in d),axis=(0,1)).ravel().tolist(),float(w)))
        self.neighbors=[tuple((col[i],w) for col,w in directed) for i in range(self.size)]
    def initial(self,rng,composition=.45,ordered=False):
        if not 0<composition<1: raise ValueError('composition must be in (0,1)')
        k=int(round(self.size*composition)); a=np.zeros(self.size,dtype=np.int8); a[:k]=1
        if not ordered: rng.shuffle(a)
        return a.tolist()
    def energy(self,s):
        x=np.asarray(s).reshape(self.n,self.n)
        return float(sum(w*np.count_nonzero(x!=np.roll(x,ds[0],axis=(0,1))) for ds,w in zip(raw_sets,self.weights) if w!=0))
    def moments(self,s):
        x=np.asarray(s).reshape(self.n,self.n)
        return np.array([np.mean(x!=np.roll(x,ds[0],axis=(0,1))) for ds in raw_sets])
    def delta(self,s,i,j):
        si,sj=s[i],s[j]
        if si==sj: return 0.
        d=0.
        for (x,c),(y,_) in zip(self.neighbors[i],self.neighbors[j]):
            if x!=j: d+=c if s[x]==si else -c
            if y!=i: d+=c if s[y]==sj else -c
        return d
    def sweep(self,s,rng):
        size=self.size; nb=self.neighbors; count=0
        ii=rng.integers(size,size=size).tolist(); jj=rng.integers(size,size=size).tolist(); uu=rng.random(size).tolist()
        for i,j,u in zip(ii,jj,uu):
            si,sj=s[i],s[j]
            if si==sj: continue
            d=0.
            for (x,c),(y,_) in zip(nb[i],nb[j]):
                if x!=j: d+=c if s[x]==si else -c
                if y!=i: d+=c if s[y]==sj else -c
            if d<=0 or u<math.exp(-d): s[i],s[j]=sj,si; count+=1
        return count
    def simulate(self,seed,sweeps=100,composition=.45,ordered=False,checkpoints=()):
        rng=np.random.default_rng(seed); s=self.initial(rng,composition,ordered); trace=[]; checks=set(checkpoints)
        for k in range(1,sweeps+1):
            a=self.sweep(s,rng)
            if k in checks: trace.append({'sweep':k,'energy_per_site':self.energy(s)/self.size,'moments':self.moments(s).tolist(),'acceptance':a/self.size})
        return np.asarray(s,dtype=np.int8).reshape(self.n,self.n),trace


# Explicit package-facing alias.
KawasakiSimulator = Kawasaki
