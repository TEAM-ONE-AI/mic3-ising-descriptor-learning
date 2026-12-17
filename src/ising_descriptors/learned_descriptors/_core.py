"""Image-only local pair descriptors and replicated fixed-system inference.
Adapted from the recovered all-pair audit, 2026-12-16. Synthetic axis-aligned
binary periodic lattices; fitted coefficients are not unbiased physical couplings.
No simulation or notebook execution on import.
"""
import itertools
import numpy as np
from scipy.ndimage import map_coordinates
from sklearn.decomposition import PCA
from sklearn.mixture import GaussianMixture
from scipy.cluster.hierarchy import linkage, fcluster
from scipy.spatial.distance import squareform
from scipy.special import expit
from scipy.optimize import minimize

PITCH=6
coords=list(itertools.product(range(3),repeat=2))
raw_sets=sorted({tuple(sorted((d,tuple(-v for v in d)))) for a,b in itertools.combinations(coords,2) for d in [tuple(y-x for x,y in zip(a,b))]})
assert len(raw_sets)==12

def json_numpy(value):
    if isinstance(value, np.generic): return value.item()
    if isinstance(value, np.ndarray): return value.tolist()
    raise TypeError(f"Unsupported JSON type: {type(value).__name__}")

def render_fast(s,pitch,noise,seed):
    rng=np.random.default_rng(seed); ny,nx=s.shape; h,w=ny*pitch,nx*pitch
    y=np.arange(h); x=np.arange(w)
    gy=np.exp(-((y[:,None]-(np.arange(ny)*pitch+pitch/2))**2)/(2*1.25**2))
    gx=np.exp(-((x[:,None]-(np.arange(nx)*pitch+pitch/2))**2)/(2*1.25**2))
    amp=np.where(s,1.25,.70)*rng.normal(1.,.04,s.shape)
    im=gy@amp@gx.T + .12*(np.sin(2*np.pi*x[None,:]/w*1.1)+.7*np.cos(2*np.pi*y[:,None]/h*.8)) + rng.normal(0,noise,(h,w))
    im-=im.min(); return im/im.max()

def render_shift(a,pitch,noise,salt):
    seed=a['seed']+salt; rng=np.random.default_rng(seed+18)
    im=render_fast(a['s'],pitch,noise,seed)
    shift=tuple(int(x) for x in rng.integers(0,pitch,size=2))
    return np.roll(im,shift,axis=(0,1)),shift

def estimate_axis(signal):
    signal=np.asarray(signal,float); n=len(signal); spec=np.fft.rfft(signal-signal.mean())
    ks=np.arange(1,len(spec)); candidates=ks[(n/ks>=3.)&(n/ks<=12.)]
    k=int(candidates[np.argmax(np.abs(spec[candidates]))]); p=n/k
    center=float((-np.angle(spec[k])*p/(2*np.pi))%p)
    return k,p,center,float(abs(spec[k])/(np.sqrt(np.mean(abs(spec[candidates])**2))+1e-12))

def rectify(im,est):
    axes=[]
    for n,p,c,_ in est:
        origin=c-p/2
        axes.append(origin+np.arange(n*PITCH)*p/PITCH)
    yy,xx=np.meshgrid(*axes,indexing='ij')
    return map_coordinates(im,np.array([yy,xx]),order=1,mode='grid-wrap',prefilter=False)

def register(im):
    est=(estimate_axis(im.mean(axis=1)),estimate_axis(im.mean(axis=0)))
    return rectify(im,est),est

def cells(im):
    ny,nx=np.array(im.shape)//PITCH
    a=im.reshape(ny,PITCH,nx,PITCH).transpose(0,2,1,3).reshape(ny*nx,-1).astype(float)
    a-=a.mean(axis=1,keepdims=True)
    return np.sort(a,axis=1)

def fit_axis(images):
    X=[]
    for im in images:
        x=cells(im); x-=x.mean(axis=0); X.append(x/max(np.sqrt(np.mean(x*x)),1e-12))
    axis=PCA(n_components=4,random_state=20571).fit(np.concatenate(X)).components_[0].copy()
    if axis@np.mean([cells(im).mean(axis=0) for im in images],axis=0)<0: axis=-axis
    return axis

def posterior(im,axis):
    y=cells(im)@axis; y=(y-y.mean())/max(y.std(),1e-12)
    g=GaussianMixture(n_components=2,covariance_type='tied',n_init=3,random_state=20572,reg_covar=1e-5).fit(y[:,None])
    j=int(np.argmax(g.means_.ravel())); p=g.predict_proba(y[:,None])[:,j].reshape(tuple(np.array(im.shape)//PITCH))
    return p,float(abs(np.diff(g.means_.ravel())[0])/np.sqrt(g.covariances_[0,0]))

def swap_design(q,offsetsets,i,j):
    n,m=q.shape; flat=q.ravel(); rr,cc=np.indices((n,m)); coords=np.column_stack([rr.ravel(),cc.ravel()]); loc=coords[i]; locj=coords[j]
    columns=[]
    for ds in offsetsets:
        h=np.zeros(q.size); count=np.zeros(len(i))
        for d in ds:
            h+=np.roll(q,tuple(d),axis=(0,1)).ravel()
            count+=np.all((loc-locj-np.array(d))%np.array([n,m])==0,axis=1)
        # Remove the other member of the pair from each neighborhood.
        columns.append(2*(h[i]-h[j]-count*(flat[j]-flat[i])))
    return np.column_stack(columns) if columns else np.empty((len(i),0))

def fit_pair_data(X,y,m):
    norm=max(m.sum(),1e-12)
    def obj(w):
        v=X@w
        return np.sum(m*np.logaddexp(0,v)-y*v)/norm+.002*np.dot(w,w), X.T@(m*expit(v)-y)/norm+.004*w
    res=minimize(obj,np.zeros(X.shape[1]),jac=True,method='L-BFGS-B',options={'maxiter':100,'ftol':1e-10})
    return res.x,bool(res.success)

def get_partition(selected,accepted):
    covered=set(i for g in accepted for i in g)
    return [sorted(set(d for i in g for d in raw_sets[i])) for g in accepted]+[raw_sets[i] for i in selected if i not in covered]

def accuracy_up_to_shift(q,s):
    # Evaluation only: resolve arbitrary translation and binary label convention.
    a=(q>=.5).astype(float)*2-1; b=np.asarray(s,float)*2-1
    corr=np.fft.ifft2(np.conj(np.fft.fft2(a))*np.fft.fft2(b)).real/a.size
    return float((1+np.max(np.abs(corr)))/2)

def simultaneous_ci(x,seed,level=.95):
    x=np.asarray(x,float);n=len(x);mu=x.mean(axis=0);se=np.maximum(x.std(axis=0,ddof=1)/np.sqrt(n),1e-12)
    a=(x-mu)/se/n;rng=np.random.default_rng(seed);mx=[]
    for _ in range(10):
        signs=rng.choice((-1.,1.),size=(200,n));mx.extend(np.abs(signs@a).max(axis=1))
    crit=float(np.quantile(mx,level));return mu,mu-crit*se,mu+crit*se,crit

def full_coefficients(qs,seed,draws_per_site=8):
    rng=np.random.default_rng(seed); rows=[]; ok=[]
    for q in qs:
        f=q.ravel(); i=np.repeat(np.arange(f.size),draws_per_site); j=rng.integers(f.size,size=len(i));keep=i!=j;i=i[keep];j=j[keep]
        y=f[i]*(1-f[j]);m=y+(1-f[i])*f[j]; X=swap_design(q,raw_sets,i,j)
        w,success=fit_pair_data(X,y,m);rows.append(w);ok.append(success)
    return np.asarray(rows),float(np.mean(ok))

def signed_test(a,b,seed,margin,replicate):
    # All uncertainty is estimated across independent images. First bank fixes
    # candidate groups; the second supplies simultaneous support/equivalence intervals.
    # Replication also requires the first bank to exclude zero with same sign.
    n=a.shape[1]; am,al,ah,ac=simultaneous_ci(a,seed+1)
    bm,bl,bh,bc=simultaneous_ci(b,seed+2)
    initial=np.flatnonzero((al>0)|(ah<0)).tolist()
    selected=np.flatnonzero((bl>0)|(bh<0)).tolist()
    if replicate:
        selected=[i for i in selected if i in initial and np.sign(am[i])==np.sign(bm[i])]
    # Propose groups using discovery coefficients only (not confirmation selection).
    dist=np.abs(am[:,None]-am[None,:]);labs=fcluster(linkage(squareform(dist,checks=False),method='complete'),t=margin,criterion='distance')
    proposals=[np.flatnonzero(labs==k).tolist() for k in np.unique(labs)]
    ij=[(i,j) for g in proposals for i,j in itertools.combinations(g,2)]
    # Test all proposed differences on confirmation bank, including unselected pairs.
    diff=np.column_stack([b[:,i]-b[:,j] for i,j in ij]) if ij else np.empty((len(b),0))
    if ij: dm,dl,dh,dc=simultaneous_ci(diff,seed+3)
    else: dm=dl=dh=np.array([]);dc=0.
    look={v:i for i,v in enumerate(ij)}; accepted=[]
    for g in proposals:
        g=[i for i in g if i in selected]
        if len(g)>1 and all(dl[look[(i,j)]]>-margin and dh[look[(i,j)]]<margin for i,j in itertools.combinations(g,2)):
            accepted.append(g)
    return selected,accepted,{'proposals':proposals,'estimate':bm,'lower':bl,'upper':bh,'critical':bc,'discovery_estimate':am,'discovery_lower':al,'discovery_upper':ah,'discovery_critical':ac,'difference_pairs':ij,'difference_lower':dl,'difference_upper':dh,'difference_critical':dc,'margin':margin,'replicate':replicate}

def all_pair_test(a,b,seed,margin):
    n=a.shape[1]; pairs=list(itertools.combinations(range(n),2))
    am,al,ah,ac=simultaneous_ci(a,seed+1)
    x=np.column_stack([b]+[b[:,i]-b[:,j] for i,j in pairs])
    mu,lo,hi,crit=simultaneous_ci(x,seed+2)
    selected=[i for i in range(n) if (al[i]>0 and lo[i]>0) or (ah[i]<0 and hi[i]<0)]
    look={p:k+n for k,p in enumerate(pairs)}
    confirmed=[]; different=[]; unresolved=[]
    D=np.zeros((len(selected),len(selected)))
    for u,v in itertools.combinations(range(len(selected)),2):
        i,j=selected[u],selected[v]; k=look[(i,j)]
        D[u,v]=D[v,u]=max(abs(lo[k]),abs(hi[k]))
        if lo[k]>-margin and hi[k]<margin: confirmed.append((i,j))
        elif lo[k]>margin or hi[k]<-margin: different.append((i,j))
        else: unresolved.append((i,j))
    if len(selected)>1:
        labs=fcluster(linkage(squareform(D,checks=False),method='complete'),t=np.nextafter(margin,-np.inf),criterion='distance')
        accepted=[[selected[u] for u in np.flatnonzero(labs==k)] for k in np.unique(labs)]
        accepted=[g for g in accepted if len(g)>1]
    else: accepted=[]
    assert all(look[(i,j)]>=n and lo[look[(i,j)]]>-margin-1e-12 and hi[look[(i,j)]]<margin+1e-12 for g in accepted for i,j in itertools.combinations(g,2))
    return selected,accepted,{'estimate':mu[:n],'lower':lo[:n],'upper':hi[:n],'critical':crit,'discovery_estimate':am,'discovery_lower':al,'discovery_upper':ah,'pairs':pairs,'difference_lower':lo[n:],'difference_upper':hi[n:],'confirmed_equivalent':confirmed,'confirmed_different':different,'unresolved':unresolved,'margin':margin}

def pair_descriptor(q,groups):
    """Mean soft unlike-pair fraction per group of candidate offset indices.
    Sign-convention invariant, no spin truth used. Individual columns are in [0,1].
    Groups must be chosen without access to target labels.
    """
    q=np.asarray(q,float)
    if q.ndim!=2 or not np.isfinite(q).all() or np.any((q<0)|(q>1)):
        raise ValueError('q must be a finite 2D posterior in [0,1]')
    result=[]
    for group in groups:
        if not group: raise ValueError('empty group')
        vals=[]
        for idx in group:
            d=raw_sets[idx][0]
            r=np.roll(q,d,axis=(0,1))
            vals.append(np.mean(q*(1-r)+(1-q)*r))
        result.append(np.mean(vals))
    return np.asarray(result)


def descriptor_groups(selected,accepted):
    covered={i for g in accepted for i in g}
    return sorted([list(g) for g in accepted]+[[i] for i in selected if i not in covered],key=lambda g:min(g))
