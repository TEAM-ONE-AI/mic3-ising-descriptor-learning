"""Versioned frozen-model CPU latency audit; no Monte Carlo or discovery rerun."""
from __future__ import annotations
import os
for key in ("OMP_NUM_THREADS","OPENBLAS_NUM_THREADS","MKL_NUM_THREADS","NUMEXPR_NUM_THREADS","BLIS_NUM_THREADS"):
    os.environ[key] = "2"
import argparse, hashlib, json, platform, sys, time
from datetime import datetime, timezone
from pathlib import Path
import numpy as np
import scipy, sklearn
from threadpoolctl import threadpool_info, threadpool_limits

ROOT = Path.cwd().resolve()
sys.path.insert(0,str(ROOT))
METHODS = ("learned_pair","physics_pair_observed","all_pair","physics_codebook_observed","pooled_kmeans12")
HIST = {"physics_codebook_observed","pooled_kmeans12"}
GRID = np.array([0.,.15,.30,.45,.60])
REPEATS = 5
ORDER_SEED = 20261217
from ising_descriptors.layout import ROOT
from ising_descriptors.comparators import physics_histogram, patches
MANIFEST = json.loads((ROOT / "data/manifest.json").read_text())
PATH_MAP = {e["original_path"]: e["path"] for e in MANIFEST["files"] if "original_path" in e}

def resolve(rel):
    return ROOT / PATH_MAP.get(rel, rel)

def sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()

def verified(rel, expected, pins):
    p=resolve(rel)
    if not p.is_file() or sha(p)!=expected:
        raise RuntimeError(f"Pinned evidence absent or changed: {rel}")
    pins[rel]=expected
    return p

def read(rel):
    return json.loads(resolve(rel).read_text(encoding="utf-8"))

def save_new(path, data):
    with path.open("x", encoding="utf-8", newline="\n") as f:
        f.write(data)

def stat(values):
    a=np.asarray(values,dtype=float)
    q=np.percentile(a,[25,50,75,95])
    return {"n":int(a.size),"median_ms":float(q[1]),"q25_ms":float(q[0]),"q75_ms":float(q[2]),"p95_ms":float(q[3]),"mean_ms":float(a.mean()),"throughput_images_s":float(1000/a.mean()) if a.mean()>0 else None}

def load_data(pins):
    setup=read("ising_solution/benchmark_nn_setup_v1.json")
    analysis=read("ising_solution/final_benchmark/benchmark_analysis.json")
    settings=setup["settings"]
    if settings["grid"]!=GRID.tolist() or settings["N"]!=24 or settings["sweeps"]!=150:
        raise RuntimeError("Incorrect benchmark setup")
    rows=[]; cal={m:[] for m in METHODS}; all_seeds=[]
    for ci,w in enumerate(GRID):
        bp=analysis["bank_provenance"][ci]
        bank=json.loads(verified(bp["path"],bp["sha256"],pins).read_text(encoding="utf-8"))
        if bank["status"]!="complete" or bank["class_index"]!=ci or bank["w"]!=float(w):
            raise RuntimeError("Incorrect completed bank")
        recs={split:sorted([r for r in bank["records"] if r["split"]==split],key=lambda r:int(r["seed"])) for split in ("calibration","test")}
        if any(len(rv)!=12 for rv in recs.values()):
            raise RuntimeError("Unexpected split counts")
        all_seeds.extend(r["seed"] for r in bank["records"])
        for m in METHODS:
            cal[m].append([r["features"][m] for r in recs["calibration"]])
        test_seeds=[int(r["seed"]) for r in recs["test"]]
        matching=[c for c in bp["cache_batches"] if c["seed_min"]==min(test_seeds) and c["seed_max"]==max(test_seeds)]
        if len(matching)!=1:
            raise RuntimeError("Could not uniquely identify held-out spin cache")
        cm=matching[0]; p=verified(cm["path"],cm["sha256"],pins)
        with np.load(p,allow_pickle=False) as ck:
            seeds=ck["seeds"].astype(int); spins=ck["spins"].copy()
            weights=np.zeros(12); weights[settings["nn_indices"]]=float(w)
            if set(seeds.tolist())!=set(test_seeds) or spins.shape!=(12,24,24) or float(ck["w"])!=float(w) or int(ck["sweeps"])!=150 or int(ck["n"])!=24 or not np.array_equal(ck["weights"],weights):
                raise RuntimeError("Spin cache metadata mismatch")
        if not np.all((spins==0)|(spins==1)) or not np.all(spins.sum(axis=(1,2))==round(24*24*.45)):
            raise RuntimeError("Spin cache content mismatch")
        spinmap={int(seed):s for seed,s in zip(seeds,spins)}
        for r in recs["test"]:
            rows.append({"record":r,"spin":spinmap[int(r["seed"])]})
    if len(rows)!=60 or len(all_seeds)!=120 or len(set(all_seeds))!=120:
        raise RuntimeError("Unexpected held-out seed counts")
    return setup,analysis,rows,{m:np.asarray(v,dtype=float) for m,v in cal.items()}

def main():
    parser=argparse.ArgumentParser()
    parser.add_argument("--output-dir",required=True)
    parser.add_argument("--repeats",type=int,default=5, choices=range(1,6))
    opt=parser.parse_args()
    out=Path(opt.output_dir).resolve()
    if out.exists() or any(out.is_relative_to(ROOT / folder) for folder in ("data","reports","src","config","tests")):
        raise RuntimeError("Output directory must be a fresh path outside archived inputs and source")
    pins={}
    for entry in MANIFEST["files"]:
        verified(entry["path"],entry["sha256"],pins)
    from ising_descriptors.learned_descriptors import _core
    from ising_descriptors.learned_descriptors.api import register_image,posterior_spins,describe_posterior,describe_raw_image
    from ising_descriptors.learned_descriptors.inference import fit_grid_discriminator,predict_grid
    setup,analysis,rows,cal=load_data(pins)
    groups=setup["groups"]; nn=[setup["settings"]["nn_indices"]]
    all_groups=[[i] for i in range(len(_core.raw_sets))]
    axis=np.asarray(setup["axis"],dtype=float)
    centers=np.asarray(setup["kmeans_centers"],dtype=float)
    assert axis.shape==(36,) and centers.shape==(12,324) and groups==[[7,11]] and nn==groups
    ph=physics_histogram
    def descriptor(m,x):
        if m=="learned_pair": return describe_posterior(x,groups)
        if m=="physics_pair_observed": return describe_posterior(x,nn)
        if m=="all_pair": return describe_posterior(x,all_groups)
        if m=="physics_codebook_observed": return np.asarray(ph((x>=.5).astype(np.int8)),dtype=float)
        if m=="pooled_kmeans12":
            p=patches(x)
            labels=np.argmin(((p[:,None,:]-centers[None,:,:])**2).sum(axis=2),axis=1)
            return np.bincount(labels,minlength=12)/float(len(labels))
        raise ValueError(m)
    to_ms=lambda t: t/1e6
    clock=time.perf_counter_ns
    times=[]; fit_ms={}; models={}; parity={m:{"max_abs_feature_error":0.0,"mismatched_feature_rows":0,"max_abs_public_api_error":None,"prediction_mismatches":None} for m in METHODS}
    perrow=[]; found={m:[] for m in METHODS}
    # All image methods share the same validated registration; the visual-codebook
    # comparator uses no posterior. Per-image GMM fitting is part of inference,
    # distinct from global discovery or training of a frozen representation.
    with threadpool_limits(limits=2):
        pools=threadpool_info()
        for m in METHODS:
            t=clock()
            models[m]=fit_grid_discriminator(cal[m],GRID,metric="bhattacharyya" if m in HIST else "mahalanobis")
            fit_ms[m]=to_ms(clock()-t)
        for obj in rows:
            r=obj["record"]; raw,shift=_core.render_shift({"s":obj["spin"],"seed":r["seed"]},r["pitch"],r["noise"],10_000_000)
            rect,meta=register_image(raw)
            if meta["estimated_lattice_shape"]!=(24,24):
                raise RuntimeError(f"Registration failure seed {r['seed']}")
            q=posterior_spins(rect,axis)
            obj.update(raw=raw,rect=rect,q=q)
            errors={}
            for m in METHODS:
                v=descriptor(m,rect if m=="pooled_kmeans12" else q)
                expected=np.asarray(r["features"][m],dtype=float)
                if v.shape!=expected.shape or not np.isfinite(v).all():
                    raise RuntimeError("Descriptor shape or validity mismatch")
                err=float(np.max(np.abs(v-expected)))
                errors[m]=err
                parity[m]["max_abs_feature_error"]=max(parity[m]["max_abs_feature_error"],err)
                parity[m]["mismatched_feature_rows"]+=int(not np.allclose(v,expected,rtol=0,atol=1e-8))
                found[m].append(v)
            api_v,_=describe_raw_image(raw,axis,groups)
            api_err=float(np.max(np.abs(api_v-found["learned_pair"][-1])))
            prev=parity["learned_pair"]["max_abs_public_api_error"]
            parity["learned_pair"]["max_abs_public_api_error"]=max(prev or 0.,api_err)
            perrow.append({"seed":r["seed"],"class_index":r["class_index"],"pitch":r["pitch"],"noise":r["noise"],"feature_max_abs_error":errors})
        truth=np.array([r["record"]["class_index"] for r in rows],dtype=int)
        for m in METHODS:
            feat=np.stack(found[m])
            pred=predict_grid(models[m],feat)
            old=np.asarray(analysis["results"][m]["predicted_w"],dtype=float)
            if old.shape!=pred.values.shape:
                raise RuntimeError("Saved prediction shape mismatch")
            parity[m]["prediction_mismatches"]=int(np.count_nonzero(pred.values!=old))
            parity[m]["accuracy"]=float(np.mean(pred.class_indices==truth))
            parity[m]["mae_w"]=float(np.mean(np.abs(pred.values-GRID[truth])))
            parity[m]["descriptor_dimension"]=int(feat.shape[1])
        valid=all(not v["mismatched_feature_rows"] and not v["prediction_mismatches"] for v in parity.values()) and parity["learned_pair"]["max_abs_public_api_error"]<=1e-8
        def full(m,obj):
            t0=clock()
            rect,_=register_image(obj["raw"]); t1=clock()
            x=rect if m=="pooled_kmeans12" else posterior_spins(rect,axis); t2=clock()
            vec=descriptor(m,x); t3=clock()
            pred=predict_grid(models[m],vec[None,:]); t4=clock()
            return vec,pred,(to_ms(t1-t0),0. if m=="pooled_kmeans12" else to_ms(t2-t1),to_ms(t3-t2),to_ms(t4-t3),to_ms(t3-t0),to_ms(t4-t0))
        if valid:
            # Warm every method on one full pitch/noise cycle before timing.
            for obj in rows[:6]:
                for m in METHODS:
                    descriptor(m,obj["rect"] if m=="pooled_kmeans12" else obj["q"])
                    full(m,obj)
            rng=np.random.default_rng(ORDER_SEED)
            for rep in range(opt.repeats):
                for i in rng.permutation(len(rows)):
                    obj=rows[int(i)]; r=obj["record"]
                    for mi in rng.permutation(len(METHODS)):
                        m=METHODS[int(mi)]; x=obj["rect"] if m=="pooled_kmeans12" else obj["q"]
                        # Independent descriptor-only timing on a cached common input.
                        td=clock(); fv=descriptor(m,x); desc_only=to_ms(clock()-td)
                        vec,pred,deltas=full(m,obj)
                        if not np.allclose(vec,found[m][int(i)],rtol=0,atol=1e-8) or not np.allclose(fv,vec,rtol=0,atol=1e-8) or float(pred.values[0])!=float(analysis["results"][m]["predicted_w"][int(i)]):
                            raise RuntimeError("Timed path diverged from verified descriptor/prediction")
                        reg,post,desc,clf,raw_desc,raw_pred=deltas
                        times.append({"rep":rep,"seed":int(r["seed"]),"class_index":int(r["class_index"]),"pitch":int(r["pitch"]),"noise":float(r["noise"]),"method":m,"descriptor_only_ms":desc_only,"registration_ms":reg,"posterior_ms":post,"pipeline_descriptor_ms":desc,"prediction_ms":clf,"raw_to_descriptor_ms":raw_desc,"raw_to_prediction_ms":raw_pred})
    # Verify inputs (including canonical release) still match; no modifications.
    for rel,digest in list(pins.items()):
        verified(rel,digest,pins)
    keys=("descriptor_only_ms","registration_ms","posterior_ms","pipeline_descriptor_ms","prediction_ms","raw_to_descriptor_ms","raw_to_prediction_ms")
    summary={m:{k:stat([r[k] for r in times if r["method"]==m]) for k in keys} for m in METHODS} if valid else {}
    result={"schema_version":1,"status":"VERIFIED_TIMING_COMPLETE" if valid else "PARITY_GATE_FAILED_NO_TIMING","created_utc":datetime.now(timezone.utc).isoformat(),"script_sha256":sha(__file__),"runtime":{"platform":platform.platform(),"processor":platform.processor(),"logical_cpu_count":os.cpu_count(),"python":sys.version,"numpy":np.__version__,"scipy":scipy.__version__,"scikit_learn":sklearn.__version__,"threadpool_info":pools,"thread_limit":2,"timer":str(time.get_clock_info("perf_counter"))},"protocol":{"heldout_images":60,"unique_calibration_and_test_seeds":120,"repeats":opt.repeats,"warmup_images_per_method":6,"order_seed":ORDER_SEED,"parity_absolute_tolerance":1e-8,"rendering":"deterministic existing held-out spin caches, original pitch/noise/seed/salt","raw_to_descriptor":"registration + per-image posterior when needed + descriptor; includes shared validation","raw_to_prediction":"raw to descriptor + calibration-fitted single-image classifier","descriptor_only":"one independent descriptor call on common precomputed posterior or registered grayscale image for k-means","excluded_from_timing":"disk I/O, rendering, global representation discovery, codebook construction, calibration-only fit, validation comparisons","calibration_fit_single_run_ms":fit_ms,"new_monte_carlo":0,"global_discovery_or_codebook_refit":0,"one_time_discovery_cost_not_measured":True,"note":"per-image deterministic GaussianMixture fitting is part of image posterior inference; calibration classifier fitted once from saved calibration features, not test labels."},"parity":parity,"per_image_parity":perrow,"input_sha256":pins,"preserved_release":True,"timing_summary":summary,"raw_timing_samples":times}
    report=["# Frozen-model raw-image descriptor computational efficiency audit","",f"Status: **{result['status']}**. 60 held-out synthetic images, reconstructed from the existing test spin caches and exact rendering seeds. No new Monte Carlo or global discovery/codebook training. Curated source/data hashes checked before and after.","","## Numerical parity", "", "| Method | Dim. | Max absolute feature error | Mismatched test predictions | Accuracy | MAE w |","|---|---:|---:|---:|---:|---:|"]
    for m in METHODS:
        v=parity[m]
        report.append(f"| {m} | {v['descriptor_dimension']} | {v['max_abs_feature_error']:.3g} | {v['prediction_mismatches']}/60 | {v['accuracy']:.1%} | {v['mae_w']:.4f} |")
    report.extend(["","The timing gate requires all 60 images for every method to reproduce saved features to absolute tolerance 1e-8 and exactly reproduce saved class predictions. Public learned raw-image API matched the staged representation to the same tolerance.",""])
    if valid:
        report.extend(["## Measured latency (milliseconds per image)","",f"Two numerical-library threads; warmed 6 images per method; {opt.repeats} shuffled repeats over 60 images, i.e. {60*opt.repeats} measurements per method. Repeats are not independent scientific test cases. Values are median [Q25–Q75] and p95. Throughput is 1000/mean end-to-end latency (sequential, not batch).","","| Method | Descriptor only median [IQR] | Raw → descriptor median [IQR] | Raw → prediction median [IQR] | Raw → prediction p95 | Images/s |","|---|---:|---:|---:|---:|---:|"])
        def cell(s):return f"{s['median_ms']:.3f} [{s['q25_ms']:.3f}–{s['q75_ms']:.3f}]"
        for m in METHODS:
            s=summary[m]; rp=s["raw_to_prediction_ms"]
            report.append(f"| {m} | {cell(s['descriptor_only_ms'])} | {cell(s['raw_to_descriptor_ms'])} | {cell(rp)} | {rp['p95_ms']:.3f} | {rp['throughput_images_s']:.1f} |")
        report.extend(["","## Stage medians", "", "| Method | Registration ms | Per-image posterior ms | Feature computation ms | Grid prediction ms |","|---|---:|---:|---:|---:|"])
        for m in METHODS:
            s=summary[m]; report.append("| "+m+" | "+" | ".join(f"{s[k]['median_ms']:.3f}" for k in ("registration_ms","posterior_ms","pipeline_descriptor_ms","prediction_ms"))+" |")
        report.extend(["","Stage medians need not add to the total median. K-means bypasses the segmentation posterior entirely and receives the same rectified grayscale image; its descriptor-only timing is therefore not a comparison of identical representations. The learned and physics pair groups are identical [7,11] for this specific anchor, and use the exact same computation; observed timing differences are measurement variation, not a basis for a speed claim between them. The 12-offset and physics-codebook descriptors use the same posterior as the learned pair.",""])
    else:
        report.extend(["## Timing withheld","","Frozen-model parity failed; do not make a speed claim from this run. Inspect the per-image errors and saved predictions in the JSON record.",""])
    report.extend(["## Scope and reproducibility","","Reconstructed raw render arrays before timing; excluded rendering, I/O, one-time discovery/codebook construction and calibration fit. The latter is separately recorded as a single-run calibration fit time; no full discovery speed measurement was attempted. Per-image GMM fitting is necessary for the pair/physics posterior and is included. This is a warmed single-machine CPU benchmark, not hardware-independent speed or evidence of efficiency for the one-time discovery stage. The k-means codebook comparator is the previously used pooled visual codebook, not the original notebook's exact pycroscopy implementation. All methods use image input (no privileged spin data in descriptor computation). Exact spin arrays are used only to reconstruct the saved synthetic images.","","Runtime, exact source/data hashes, per-image feature/prediction parity, raw samples, timing summaries, and calibration fit times are in timing_results.json. Original data and historical reports are not modified. To reproduce, run this script from the workspace root with a new output directory.",""])
    out.mkdir(parents=True,exist_ok=False)
    save_new(out/"timing_results.json",json.dumps(result,indent=2,allow_nan=False)+"\n")
    save_new(out/"TIMING_REPORT.md","\n".join(report))
    print(json.dumps({"status":result["status"],"result":str(out/"timing_results.json"),"report":str(out/"TIMING_REPORT.md"),"timing_samples":len(times),"parity":parity,"summary":summary},allow_nan=False))
if __name__=="__main__":
    main()
