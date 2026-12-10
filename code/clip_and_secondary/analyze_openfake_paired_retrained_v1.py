"""Analyze locked OpenFake paired scores and compare replayed historical heads."""
import argparse
import csv
import hashlib
import io
import json
import math
import zipfile
from pathlib import Path

import numpy as np

ZIP_SHA = 'af69186c90621e0caef07ae1f52a4fe7b7683519a3066c9eb4e7ba76ebe2e567'
SELECTION_SHA = '458a8f98f564d59dbf8425484270ac2e273d65eaf05d9d8bdd87ddf14ddd1319'
SEEDS=('1234','2025'); MODELS=('bce','lambda2','lambda8','blend'); VERSIONS=('old','rebuilt')
GROUPS=('gpt-image-1.5','midjourney-7','z-image-turbo','illustrious')

def sha_bytes(raw): return hashlib.sha256(raw).hexdigest()
def sha(path): return sha_bytes(path.read_bytes())
def require(ok, reason):
    if not ok: raise ValueError(reason)
def read_csv(raw): return list(csv.DictReader(io.StringIO(raw.decode('utf-8-sig'),newline='')))
def auc(real,fake):
    n,m=len(real),len(fake); values=np.r_[real,fake]; order=np.argsort(values,kind='stable'); ordered=values[order]
    ends=np.r_[np.flatnonzero(ordered[1:]!=ordered[:-1])+1,len(order)]; starts=np.r_[0,ends[:-1]]
    counts=np.add.reduceat((order>=n).astype(int),starts)
    return float((np.sum((starts+1+ends)*.5*counts)-m*(m+1)/2)/(n*m))
def write_csv(path,rows):
    with path.open('x',encoding='utf-8',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]),lineterminator='\n');w.writeheader();w.writerows(rows)

def main():
    p=argparse.ArgumentParser(); p.add_argument('--historical-zip',type=Path,required=True)
    p.add_argument('--scores',type=Path,required=True); p.add_argument('--output',type=Path,required=True); args=p.parse_args()
    require(not args.output.exists() and not args.output.is_symlink(),'Output exists; no overwrite')
    require(sha(args.historical_zip)==ZIP_SHA,'Historical ZIP hash mismatch')
    complete_path=args.scores/'COMPLETE.json'; complete=json.loads(complete_path.read_text(encoding='utf-8'))
    require(complete.get('selection_sha256')==SELECTION_SHA and complete.get('rule')=='probability > threshold','Scoring metadata mismatch')
    with zipfile.ZipFile(args.historical_zip) as z:
        raw=z.read('external_benchmarks/openfake_holdout_v1/selection.csv')
        require(sha_bytes(raw)==SELECTION_SHA,'Selection hash mismatch')
        selection=read_csv(raw)
        historical={c:read_csv(z.read(f'results/openfake_holdout_v1/{c}_predictions.csv')) for c in ('clean','jpeg50')}
    ids=[r['row_id'] for r in selection]; require(len(ids)==len(set(ids))==1800,'Selection identities')
    outputs=[]; diagnostics=[]
    for cond in ('clean','jpeg50'):
        path=args.scores/f'{cond}_predictions.csv'; require(sha(path)==complete['prediction_sha256'][cond],'Scoring file hash')
        rows=read_csv(path.read_bytes()); index={r['row_id']:r for r in rows}
        ref={r['row_id']:r for r in historical[cond]}
        require(len(rows)==len(index)==len(ref)==1800 and set(index)==set(ref)==set(ids),'Sample identity mismatch')
        for item in selection:
            r=index[item['row_id']]; h=ref[item['row_id']]
            require((r['image_sha256'],r['label'],r['group'])==(item['image_sha256'],item['binary_label'],item['group']),'New sample metadata mismatch')
            require((h['label'],h['group'])==(item['binary_label'],item['group']),'Old sample metadata mismatch')
        for version in VERSIONS:
            for seed in SEEDS:
                for model in MODELS:
                    key=f'{version}_{seed}_{model}'; pvals=np.array([float(index[i][key]) for i in ids])
                    require(np.isfinite(pvals).all() and ((pvals>=0)&(pvals<=1)).all(),'Invalid score')
                    threshold=float(complete['source_thresholds'][version][f'{seed}_{model}'])
                    require(math.isfinite(threshold) and 0<=threshold<=1,'Invalid threshold')
                    if version=='old':
                        old=np.array([float(ref[i][f'{seed}_{model}']) for i in ids]); delta=np.abs(old-pvals)
                        require(np.isfinite(old).all() and ((old>=0)&(old<=1)).all(),'Invalid historical score')
                        diagnostics.append(dict(condition=cond,seed=seed,model=model,n=len(ids),max_abs_diff=float(delta.max()),mean_abs_diff=float(delta.mean()),above_1e_5=int((delta>1e-5).sum()),fixed_decision_disagreements=int(np.sum((old>threshold)!=(pvals>threshold)))))
                    for group in GROUPS:
                        indices=[i for i,r in enumerate(selection) if r['binary_label']=='0' or r['group']==group]
                        y=np.array([int(selection[i]['binary_label']) for i in indices]); q=pvals[indices]
                        real=q[y==0]; fake=q[y==1]; require(len(real)==1000 and len(fake)==200,'Unexpected group counts')
                        fp=int(np.sum(real>threshold));tp=int(np.sum(fake>threshold))
                        outputs.append(dict(condition=cond,version=version,seed=seed,model=model,group=group,n_real=len(real),n_fake=len(fake),source_threshold=threshold,accuracy_at_0_5=float(np.mean((q>.5)==y)),auroc=auc(real,fake),false_positives=fp,true_positives=tp,fpr_at_source_threshold=fp/len(real),tpr_at_source_threshold=tp/len(fake)))
    macro=[]
    for cond in ('clean','jpeg50'):
        for version in VERSIONS:
            for seed in SEEDS:
                for model in MODELS:
                    subset=[r for r in outputs if (r['condition'],r['version'],r['seed'],r['model'])==(cond,version,seed,model)]
                    macro.append(dict(condition=cond,version=version,seed=seed,model=model,groups=4,mean_group_auroc=sum(r['auroc'] for r in subset)/4))
    args.output.mkdir(parents=True,exist_ok=False)
    write_csv(args.output/'per_group.csv',outputs);write_csv(args.output/'macro_auroc.csv',macro);write_csv(args.output/'historical_replay_diagnostics.csv',diagnostics)
    info={'historical_zip_sha256':ZIP_SHA,'selection_sha256':SELECTION_SHA,'scores_complete_sha256':sha(complete_path),'prediction_sha256':complete['prediction_sha256'],'source_thresholds':complete['source_thresholds'],
          'limits':['Previously observed shard; exploratory.','Old predictions replayed under a new environment; inspect diagnostics before interpreting differences.','All groups share the same real images; do not treat group results as independent.','Thresholds are source-calibrated and not adjusted to this dataset.']}
    (args.output/'analysis_metadata.json').write_text(json.dumps(info,ensure_ascii=False,indent=2)+'\n',encoding='utf-8')
    print('Analysis saved. Review historical replay diagnostics, especially decision disagreements.')

if __name__=='__main__': main()
