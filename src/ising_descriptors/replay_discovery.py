#!/usr/bin/env python3
"""Re-discover the anchor support/group from original cached images.
No Monte Carlo; the inputs to discover_pair_groups are registered grayscale arrays only.
"""
from pathlib import Path
import hashlib,json,os,sys,time
import numpy as np
ROOT=Path(__file__).resolve().parents[2];R=ROOT
from ising_descriptors.learned_descriptors import _core,register_image,discover_pair_groups
from threadpoolctl import threadpool_limits

def load_anchor_images():
    s=json.loads((R/'config/benchmark_nn_setup_v1.json').read_text()); groups=[]
    for key in ('anchor_discovery_batches','anchor_confirmation_batches'):
        images=[]; seeds=[]
        for entry in s['cache_validation'][key]:
            path=R/'data/spin_cache'/Path(entry['path']).name;assert hashlib.sha256(path.read_bytes()).hexdigest()==entry['sha256']
            with np.load(path,allow_pickle=False) as d:
                for spin,seed in zip(d['spins'],d['seeds']):
                    # Spin truth is used only to reconstruct the synthetic microscope input.
                    idx=len(images);p=(6,7,8)[idx%3];n=(.12,.17)[(idx//3)%2];raw,_=_core.render_shift({'s':spin,'seed':int(seed)},p,n,10000000);rect,meta=register_image(raw);assert tuple(meta['estimated_lattice_shape'])==(24,24);images.append(rect);seeds.append(int(seed))
        groups.append((images,seeds))
    (a,sa),(b,sb)=groups;assert len(a)==96 and len(b)==120 and not set(sa)&set(sb);return a,b

def replay():
    start=time.perf_counter()
    with threadpool_limits(limits=2):
        a,b=load_anchor_images(); print('Reconstructed 96 discovery + 120 independent confirmation images; no simulation.',flush=True)
        result=discover_pair_groups(a,b,seed=110219999,equivalence_margin=.06)
    expected=json.loads((R/'config/benchmark_nn_setup_v1.json').read_text())['groups']; assert [list(x) for x in result.groups]==expected, (result.groups,expected)
    print('Discovered groups:',result.groups,'Selected support:',result.selected_offsets,'fit success:',result.fit_success, 'elapsed seconds:',round(time.perf_counter()-start,2),flush=True)
    return result
if __name__=='__main__':replay()
