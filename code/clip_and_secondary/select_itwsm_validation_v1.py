"""Score-free, stratified candidate selection for an authorized ITW-SM snapshot.

This script does not obtain gated access, download data, run models, or publish files.
Default quotas and salt are planning choices, not a power calculation. The selected
records and hashes may be restricted derived data; review the applicable terms.
"""
import argparse
import csv
import hashlib
import io
import json
import re
from collections import Counter, defaultdict
from pathlib import Path, PurePosixPath

PLATFORMS = {'facebook':'Facebook','instagram':'Instagram','linkedin':'LinkedIn','x':'X'}
SALT = 'UFD-ITWSM-20261031-v1'

def sha_file(path):
    h=hashlib.sha256()
    with path.open('rb') as f:
        for chunk in iter(lambda:f.read(1024*1024), b''):h.update(chunk)
    return h.hexdigest()

def run(args):
    root=Path(args.dataset).resolve(strict=True)
    output=Path(args.output)
    if output.exists() or output.is_symlink():raise FileExistsError('Output exists; refusing overwrite')
    if not re.fullmatch(r'[0-9a-f]{40}',args.revision):raise ValueError('Revision must be a full lowercase 40-character commit SHA')
    if args.quota <= 0 or args.fallback <= 0 or args.fallback > args.quota:raise ValueError('Invalid per-cell quotas')
    metadata=root/'metadata.csv'
    known_path=Path(args.known_hashes)
    if not metadata.is_file() or metadata.is_symlink():raise FileNotFoundError('Missing regular metadata.csv')
    with metadata.open(encoding='utf-8-sig',newline='') as f: rows=list(csv.DictReader(f))
    with known_path.open(encoding='utf-8-sig',newline='') as f: known_rows=list(csv.DictReader(f))
    if not rows or not {'file_name','label','target','platform'} <= set(rows[0]):raise ValueError('Unexpected ITW-SM metadata schema')
    if not known_rows or 'sha256' not in known_rows[0]:raise ValueError('Missing prior-hash list')
    known={r['sha256'].lower() for r in known_rows}
    if any(not re.fullmatch(r'[0-9a-f]{64}',s) for s in known):raise ValueError('Invalid prior SHA-256')
    canonical=[];seen_paths=set()
    for row in rows:
        name=row['file_name'].replace('\\','/')
        rel=PurePosixPath(name)
        if rel.is_absolute() or '..' in rel.parts or not rel.parts or ':' in rel.parts[0]:raise ValueError('Unsafe relative path')
        key=rel.as_posix()
        if key in seen_paths:raise ValueError('Duplicate metadata path')
        seen_paths.add(key)
        path=root.joinpath(*rel.parts)
        if path.is_symlink() or not path.is_file() or not path.resolve().is_relative_to(root):raise ValueError('Missing, symlinked or out-of-root image')
        label=row['label'].strip().lower();target=row['target'].strip();platform=PLATFORMS.get(row['platform'].strip().lower())
        if platform is None or (label,target) not in (('real','0'),('fake','1')):raise ValueError('Unexpected platform or inconsistent labels')
        canonical.append({'file_name':key,'label':label,'target':target,'platform':platform,'sha256':sha_file(path)})
    by_hash=defaultdict(list)
    for row in canonical:by_hash[row['sha256']].append(row)
    if any(len({x['target'] for x in group})>1 for group in by_hash.values()):raise ValueError('An exact image hash has conflicting class labels')
    # Deterministic canonical row for an identical image before any sampling.
    unique=[min(group,key=lambda x:(x['platform'],x['file_name'])) for group in by_hash.values()]
    candidates=[r for r in unique if r['sha256'] not in known]
    cells={(platform,target):[] for platform in PLATFORMS.values() for target in ('0','1')}
    for row in candidates:cells[row['platform'],row['target']].append(row)
    min_count=min(len(values) for values in cells.values())
    quota=args.quota if min_count>=args.quota else args.fallback if min_count>=args.fallback else 0
    if not quota:raise ValueError(f'Insufficient rows after exact de-duplication; minimum cell count {min_count}')
    def order(row):
        value=f"{SALT}\0{row['platform']}\0{row['target']}\0{row['sha256']}".encode()
        return hashlib.sha256(value).hexdigest()
    selected=[]
    for key in sorted(cells):selected.extend(sorted(cells[key],key=order)[:quota])
    # Fail closed rather than silently replacing undecodable sampled images.
    from PIL import Image
    for row in selected:
        with Image.open(root.joinpath(*PurePosixPath(row['file_name']).parts)) as image:image.verify()
    text=io.StringIO(newline='');w=csv.DictWriter(text,fieldnames=['file_name','label','target','platform','sha256']);w.writeheader();w.writerows(selected)
    encoded=text.getvalue().encode('utf-8')
    report={'dataset':'dkarageo/itw-sm','revision_user_supplied':args.revision,
            'revision_verification':'Not verified by this offline script; verify downloaded snapshot against provider revision separately.',
            'metadata_sha256':sha_file(metadata),'known_hashes_sha256':sha_file(known_path),'selection_script_sha256':sha_file(Path(__file__).resolve()),'selection_sha256':hashlib.sha256(encoded).hexdigest(),
            'salt':SALT,'quota_per_platform_and_class':quota,'used_fallback':quota!=args.quota,
            'metadata_rows':len(rows),'unique_byte_hashes':len(unique),'prior_overlap_unique_hashes':sum(r['sha256'] in known for r in unique),
            'within_snapshot_duplicate_rows_removed':len(canonical)-len(unique),
            'candidate_counts':{f'{p}/{t}':len(v) for (p,t),v in sorted(cells.items())},
            'selected_count':len(selected),'selected_counts':dict(sorted(Counter(f"{r['platform']}/{r['target']}" for r in selected).items())),
            'limits':['This is a fixed subset, not necessarily representative of platform or generator populations.', 'Only encoded-byte exact duplicates are screened; near duplicates and training/pretraining overlaps remain unknown.', 'Generator metadata may be unavailable; do not infer generator-specific generalization.', 'Use and sharing must follow gated dataset terms.']}
    output.mkdir(parents=True,exist_ok=False)
    (output/'selection.csv').write_bytes(encoded)
    (output/'selection_metadata.json').write_text(json.dumps(report,ensure_ascii=False,indent=2)+'\n',encoding='utf-8')
    print(json.dumps(report,ensure_ascii=False,indent=2))

if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--dataset',required=True,help='Locally obtained authorized snapshot folder')
    p.add_argument('--revision',required=True,help='Snapshot revision, independently verified by user')
    p.add_argument('--known-hashes',required=True,help='CSV containing a sha256 column')
    p.add_argument('--output',required=True,help='New local directory, never overwritten')
    p.add_argument('--quota',type=int,default=250,help='Per class and platform; default planning choice')
    p.add_argument('--fallback',type=int,default=200,help='Fallback per-cell quota if 250 is impossible')
    run(p.parse_args())
