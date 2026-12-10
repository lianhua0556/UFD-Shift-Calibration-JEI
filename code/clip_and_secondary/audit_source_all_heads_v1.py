"""Replay source predictions and exact blended heads in one frozen CLIP pass.

Run from the restored project root. --smoke is read-only; --full creates a new
versioned results directory without overwriting. This script does not train,
download, modify existing inputs, or evaluate an independent target dataset.
"""
import argparse
import copy
import csv
import hashlib
import importlib.metadata
import json
import math
import os
import sys
import traceback
from collections import Counter
from pathlib import Path

import numpy as np

OUT = Path('results/source_all_heads_audit_v1')
CONDITIONS = ('clean', 'jpeg50', 'blur1', 'resize05')
SEEDS = ('1234', '2025')
NAMES = ('bce', 'lambda2', 'lambda8', 'blend')
META1234 = Path('results/margin_strength_xaigd_v1/metadata.json')
META2025 = Path('results/lambda2_seed2025_progan_v1/metadata.json')
META_BLEND = Path('results/fixed_logit_blend_half_v1/metadata.json')
META_SHA = {
    str(META1234): 'bb05330d149b0c9b482f9ef500bb3b850b1799e8e3b72914ef149f46a825726f',
    str(META2025): '96acca8cb70f6481b04c7540e1b9909a1b66ac6ded8598cba8091a82e521e402',
    str(META_BLEND): 'f1c1f1b5bfdf8c73ac557f455f376916c607caf89ae9d513ed01497252715ba1',
}
P2025_SHA = {
    'clean': '2718d9c53ece1b0c9487ef8eb1e955ec147fb6380224e00e5d8c3f8d504f0512',
    'jpeg50': 'd370f640b720313b0ae21392572ce7c8af31d38e49f4f2d9150d123d74a927ed',
    'blur1': '459ce3d9615a13edaf4e19b1bf5b66156ce9c032255d07332d723d03c0a90b28',
    'resize05': '0b263fed84e1f3163c1c1db0ae9bfe3138ebddb5e36f50c12918d2bc1d54e3e5',
}
CODE_GIT_BLOBS = {
    'validate.py': '455ab3ae89c64d1ad96b870ca31d1d13c88272ea',
    'models/clip_models.py': '44de4db8ee4dd77690970fc76eb671b1b3a43882',
    'verify_fake_only_eval.py': 'e1c9010f1aa09997ac3645c664a6fdc56eeedd0c',
}
CLIP_SHA256 = 'b8cca3fd41ae0c99ba7e8951adf17d267cdb84cd88be6f7c2e0eca1737a03836'
BLEND_SHA256 = {
    '1234': '3cec619a85951b62c66a18ccaad64c1bf82c29158c5d383ec6690882ca04fcb6',
    '2025': '48b2cd3c6c85ca56a475b269cf132a29a21bc60f5db6c225727f999183b9d6e4',
}

def sha(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b''):
            h.update(chunk)
    return h.hexdigest()

def git_blob(path):
    raw = Path(path).read_bytes()
    return hashlib.sha1(b'blob ' + str(len(raw)).encode() + b'\0' + raw).hexdigest()

def check_sha(path, expected):
    path = Path(path)
    if not path.is_file():
        raise FileNotFoundError(f'Missing required file: {path}')
    actual = sha(path)
    if actual != expected:
        raise ValueError(f'SHA-256 mismatch: {path} actual={actual} expected={expected}')

def old_path_1234(condition, model):
    root = {'bce':'results/cached_bce_val',
            'lambda2':'results/margin_lam20','lambda8':'results/margin_lam80'}[model]
    suffix = '' if model == 'bce' and condition == 'clean' else '_' + condition
    return Path(root + suffix) / 'predictions.csv'

def image_relative(value):
    text = value.replace('\\', '/')
    marker = 'datasets/val/progan/'
    if text.count(marker) != 1:
        raise ValueError('Unexpected source image path')
    relative = Path(text.split(marker, 1)[1])
    if relative.is_absolute() or '..' in relative.parts:
        raise ValueError('Unsafe source image path')
    return relative.as_posix()

def old_table(path, columns):
    result = {}
    with Path(path).open(encoding='utf-8', newline='') as f:
        for row in csv.DictReader(f):
            key = image_relative(row['path'])
            label = int(row['label'])
            scores = {name: float(row[col]) for name, col in columns.items()}
            if key in result or label not in (0, 1) or any(not math.isfinite(v) or not 0 <= v <= 1 for v in scores.values()):
                raise ValueError(f'Duplicate/invalid saved prediction: {path}')
            result[key] = (label, scores)
    if len(result) != 8000 or Counter(x[0] for x in result.values()) != {0:4000, 1:4000}:
        raise ValueError(f'Expected 4000 real + 4000 generated images: {path}')
    return result

def compare(old, new, labels, threshold):
    a, b, y = np.asarray(old), np.asarray(new), np.asarray(labels)
    if len(a) != len(b) or len(a) != len(y) or not len(a):
        raise ValueError('Mismatched comparison lengths')
    delta = np.abs(a-b)
    return {'samples':len(a), 'max_abs_probability_difference':float(delta.max()),
            'mean_abs_probability_difference':float(delta.mean()),
            'above_1e-5':int((delta > 1e-5).sum()),
            'default_decision_disagreements':int(((a > .5) != (b > .5)).sum()),
            'fixed_decision_disagreements':int(((a > threshold) != (b > threshold)).sum()),
            'old_default_overall':float(100*np.mean((a > .5) == y)),
            'new_default_overall':float(100*np.mean((b > .5) == y))}

def approximate_blend(a, b):
    a,b = np.asarray(a),np.asarray(b)
    if not (((a>0)&(a<1)&(b>0)&(b<1)).all()):
        raise ValueError('Saved head probability at 0 or 1; cannot reconstruct logit')
    z=.5*(np.log(a/(1-a))+np.log(b/(1-b)))
    return 1/(1+np.exp(-z))

def run_images(paths, labels, condition, model, heads, torch, DataLoader, dataset_cls):
    dataset=dataset_cls(paths, 50 if condition=='jpeg50' else None)
    dataset.labels_dict=dict(zip(paths,labels))
    dataset.gaussian_sigma=1 if condition=='blur1' else None
    dataset.resize_scale=.5 if condition=='resize05' else None
    loader=DataLoader(dataset,batch_size=128,shuffle=False,num_workers=4,pin_memory=True)
    predictions={k:[] for k in heads}
    actual_paths,actual_labels=[],[]
    with torch.inference_mode():
        for inputs,ys,batched_paths in loader:
            feats=model(inputs.cuda(non_blocking=True),return_feature=True)
            actual_paths.extend(batched_paths)
            actual_labels.extend(int(x) for x in ys.tolist())
            for name,head in heads.items():
                predictions[name].extend(head(feats).sigmoid().flatten().cpu().tolist())
            if len(paths)>128 and (len(actual_paths)%1024==0 or len(actual_paths)==len(paths)):
                print(f'{condition}: {len(actual_paths)}/{len(paths)}',flush=True)
    if actual_paths != paths or actual_labels != labels:
        raise ValueError('Inference path/label ordering changed')
    for name,values in predictions.items():
        if len(values)!=len(paths) or any(not math.isfinite(x) or not 0<=x<=1 for x in values):
            raise ValueError(f'Invalid predictions: {name}')
    return {name:np.asarray(v,dtype=np.float64) for name,v in predictions.items()}

def load_models_and_thresholds():
    for p,digest in META_SHA.items(): check_sha(p,digest)
    for path,blob in CODE_GIT_BLOBS.items():
        if not Path(path).is_file() or git_blob(path)!=blob:
            raise ValueError(f'Code missing or Git blob differs: {path}')
    m1=json.loads(META1234.read_text(encoding='utf-8'))
    m2=json.loads(META2025.read_text(encoding='utf-8'))
    mb=json.loads(META_BLEND.read_text(encoding='utf-8'))
    models={
        ('1234','bce'):Path('cached_models/bce_control.pth'),
        ('1234','lambda2'):Path('cached_models/margin_lam20.pth'),
        ('1234','lambda8'):Path('cached_models/margin_lam80.pth'),
        ('2025','bce'):Path('cached_models/bce_control_seed2025.pth'),
        ('2025','lambda2'):Path('cached_models/margin_lam20_seed2025.pth'),
        ('2025','lambda8'):Path('cached_models/margin_lam80_seed2025.pth'),
    }
    for key,path in models.items():
        src=m1 if key[0]=='1234' else m2
        check_sha(path,src['input_sha256'][str(path)])
    for seed in SEEDS:
        p=Path(f'results/exact_blend_half_xaigd_v1/blend_half_seed{seed}.pth')
        check_sha(p,BLEND_SHA256[seed]);models[seed,'blend']=p
    clip=Path.home()/'.cache/clip/ViT-L-14.pt'
    check_sha(clip,CLIP_SHA256)
    thresholds={(seed,name):float((m1 if seed=='1234' else m2)['thresholds'][name])
                for seed in SEEDS for name in ('bce','lambda2','lambda8')}
    for seed in SEEDS: thresholds[seed,'blend']=float(mb['fixed_thresholds'][seed+'_blend'])
    return models,thresholds,m1

def metadata_and_inputs():
    models,thresholds,m1=load_models_and_thresholds()
    old={}
    baseline=None
    for cond in CONDITIONS:
        paths={name:old_path_1234(cond,name) for name in ('bce','lambda2','lambda8')}
        for p in paths.values(): check_sha(p,m1['input_sha256'][str(p)])
        tables={name:old_table(path,{name:'prob'}) for name,path in paths.items()}
        p=Path(f'results/lambda2_seed2025_progan_v1/{cond}_predictions.csv')
        check_sha(p,P2025_SHA[cond])
        tables['2025']=old_table(p,{x:x for x in ('bce','lambda2','lambda8')})
        ids={k:v[0] for k,v in tables['bce'].items()}
        if baseline is None: baseline=ids
        for label,t in tables.items():
            if {k:v[0] for k,v in t.items()}!=baseline:
                raise ValueError(f'Paths/labels differ: {cond} {label}')
        image_root=Path('datasets/val/progan').resolve()
        for rel in ids:
            target=(image_root/rel).resolve()
            if not target.is_relative_to(image_root) or not target.is_file():
                raise FileNotFoundError(f'Missing/unsafe validation image: {rel}')
        old[cond]=tables
    return models,old,baseline,thresholds

def main():
    parser=argparse.ArgumentParser()
    mode=parser.add_mutually_exclusive_group(required=True)
    mode.add_argument('--smoke',action='store_true')
    mode.add_argument('--full',action='store_true')
    args=parser.parse_args()
    if args.full and (OUT.exists() or OUT.is_symlink()):
        raise FileExistsError(f'Output exists; no overwrite: {OUT}')
    models,old,identity,thresholds=metadata_and_inputs()
    print('Inputs, checksums and 8000 source paths verified.',flush=True)
    sys.path.insert(0,str(Path.cwd().resolve()))
    import torch
    from torch.utils.data import DataLoader
    import validate as v
    from models import get_model
    from verify_fake_only_eval import FakeOnlyDataset
    if not torch.cuda.is_available(): raise RuntimeError('CUDA is not available')
    v.set_seed()
    model=get_model('CLIP:ViT-L/14').eval().cuda()
    heads={}
    for key,path in models.items():
        state=torch.load(path,map_location='cpu',weights_only=True)
        if set(state)!={'weight','bias'} or tuple(state['weight'].shape)!=(1,768) or tuple(state['bias'].shape)!=(1,):
            raise ValueError(f'Unexpected linear head: {path}')
        head=copy.deepcopy(model.fc);head.load_state_dict(state,strict=True);heads[key]=head.eval().cuda()
    if args.full: OUT.mkdir(parents=True,exist_ok=False)
    ids=list(old['clean']['bce'])
    if args.smoke:
        chosen=[next(k for k in ids if identity[k]==label) for label in (0,1)]
        chosen += [k for k in ids if k not in chosen][:14]
    else: chosen=ids
    image_root=Path('datasets/val/progan').resolve()
    if args.full:
        with (OUT/'restored_image_sha256.csv').open('x',encoding='utf-8',newline='') as f:
            w=csv.writer(f);w.writerow(['relative_path','label','sha256'])
            for rel in chosen: w.writerow([rel,identity[rel],sha(image_root/rel)])
    outputs={}; diagnostics=[]
    try:
        for cond in CONDITIONS:
            # Preserve per-condition BCE source order for the full pass.
            use=chosen if args.smoke else list(old[cond]['bce'])
            realpaths=[str((image_root/k).resolve()) for k in use]
            labels=[identity[k] for k in use]
            if args.smoke:
                repeat=(128+len(realpaths)-1)//len(realpaths)
                ipaths=(realpaths*repeat)[:128]; ilabels=(labels*repeat)[:128]
            else: ipaths,ilabels=realpaths,labels
            predictions=run_images(ipaths,ilabels,cond,model,heads,torch,DataLoader,FakeOnlyDataset)
            predictions={k:v[:len(use)] for k,v in predictions.items()}
            refs={('1234',name):[old[cond][name][k][1][name] for k in use]
                  for name in ('bce','lambda2','lambda8')}
            refs.update({('2025',name):[old[cond]['2025'][k][1][name] for k in use]
                         for name in ('bce','lambda2','lambda8')})
            for key,values in refs.items():
                d={'condition':cond,'seed':key[0],'model':key[1],
                   **compare(values,predictions[key],labels,thresholds[key])}
                diagnostics.append(d)
                print(json.dumps(d,ensure_ascii=False),flush=True)
            outputs[cond]={'ids':use,'labels':labels,'scores':predictions,'refs':refs}
            if args.full:
                with (OUT/f'{cond}_predictions.csv').open('x',encoding='utf-8',newline='') as f:
                    w=csv.writer(f);w.writerow(['relative_path','label']+[f'{s}_{n}' for s in SEEDS for n in NAMES])
                    for i,rel in enumerate(use):
                        w.writerow([rel,labels[i]]+[predictions[s,n][i] for s in SEEDS for n in NAMES])
        blend_checks=[]
        for seed in SEEDS:
            clean=outputs['clean']; real=sorted((float(p) for p,y in zip(clean['scores'][seed,'blend'],clean['labels']) if y==0),reverse=True)
            exact_threshold=real[20] if not args.smoke else None
            for cond,items in outputs.items():
                old_approx=approximate_blend(items['refs'][seed,'bce'],items['refs'][seed,'lambda8'])
                exact=items['scores'][seed,'blend']; labels=items['labels']
                check={'condition':cond,'seed':seed,'exact_clean_threshold':exact_threshold,
                       'previous_approx_threshold':thresholds[seed,'blend'],
                       'exact_head_at_previous_threshold_fpr':float(100*np.mean(exact[np.asarray(labels)==0]>thresholds[seed,'blend'])),
                       'exact_head_at_previous_threshold_tpr':float(100*np.mean(exact[np.asarray(labels)==1]>thresholds[seed,'blend']))}
                check.update(compare(old_approx,exact,labels,thresholds[seed,'blend']))
                if exact_threshold is not None:
                    check['exact_calibrated_fpr']=float(100*np.mean(exact[np.asarray(labels)==0]>exact_threshold))
                    check['exact_calibrated_tpr']=float(100*np.mean(exact[np.asarray(labels)==1]>exact_threshold))
                    check['decision_changes_if_recalibrated']=int(((exact>thresholds[seed,'blend']) != (exact>exact_threshold)).sum())
                blend_checks.append(check)
        if args.smoke:
            print('Smoke finished. No result files written. Review reference differences before full run.')
            return
        info={'mode':'full','conditions':CONDITIONS,'seeds':SEEDS,'head_count':len(heads),
              'score_comparisons':diagnostics,'exact_blend':blend_checks,
              'torch':torch.__version__,'cuda':torch.version.cuda,'python':sys.version,
              'tolerance_for_review':1e-5,'input_score_decision_rule':'probability > threshold',
              'limits':['Images were restored; matching predictions do not prove historical image bytes identical.',
                        'Previously observed development data; not an independent blind test.',
                        'Differences are reported, not silently accepted or attributed to a specific cause.']}
        (OUT/'audit_summary.json').write_text(json.dumps(info,ensure_ascii=False,indent=2)+'\n',encoding='utf-8')
        print(f'Full audit written to {OUT}. Compare all diagnostics before interpreting results.')
    except Exception:
        if args.full and OUT.is_dir():
            (OUT/'FAILED.txt').write_text(traceback.format_exc(),encoding='utf-8')
        raise

if __name__=='__main__':
    main()
