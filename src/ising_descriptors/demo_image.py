#!/usr/bin/env python3
"""Reconstruct one existing held-out raw synthetic image and extract its descriptor."""
from pathlib import Path
import json,sys
import numpy as np
ROOT=Path(__file__).resolve().parents[2]; R=ROOT; C=R/'data/continuous'
from ising_descriptors.learned_descriptors import _core,describe_raw_image
s=json.loads((R/'config/benchmark_nn_setup_v1.json').read_text());axis=np.asarray(s['axis'],float);groups=s['groups']
with np.load(C/'test_bank.npz',allow_pickle=False) as d:
 i=0; raw,_=_core.render_shift({'s':d['spins'][i],'seed':int(d['seeds'][i])},int(d['pitch'][i]),float(d['noise'][i]),10000000); feat,meta=describe_raw_image(raw,axis,groups); print('Raw image:',raw.shape,'Learned groups:',groups,'descriptor:',feat,'saved:',d['learned_pair'][i]); np.testing.assert_allclose(feat,d['learned_pair'][i],atol=1e-8,rtol=1e-8)
print('PASS: image descriptor reproduced using the frozen learned group (no simulation).')
