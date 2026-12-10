"""Score the locked OpenFake images with historical and rebuilt UFD heads.

Smoke performs inference without writing scores. Full writes scores, source
thresholds and hashes, but does not calculate target metrics or tune thresholds.
"""
import argparse
import copy
import csv
import hashlib
import importlib.metadata
import json
import math
import os
import re
import sys
import traceback
from collections import Counter
from pathlib import Path, PurePosixPath

PROJECT = Path('/workspace/ufd-project-20261101')
PREP = Path('/workspace/ufd-preparation-20261101/retrain_v3')
RUN = Path('/workspace/ufd-retrain-run-20261101')
SELECTION = PROJECT / 'external_benchmarks/openfake_holdout_v1'
SELECTION_SHA = '458a8f98f564d59dbf8425484270ac2e273d65eaf05d9d8bdd87ddf14ddd1319'
TRAINING_SHA = '4ebdf641fbf1071f716350dbe3b1378a8b9142327969fb530456064f02feabc1'
CALIBRATION_SHA = '034af6f40d2b3befa2830586c42d82d4308d3c2d2cf10bd0222a7fb8f77c27f2'
SEEDS = ('1234', '2025')
NAMES = ('bce', 'lambda2', 'lambda8', 'blend')
KEYS = tuple(f'{s}_{n}' for s in SEEDS for n in NAMES)


def sha(path):
    h = hashlib.sha256()
    with path.open('rb') as f:
        for block in iter(lambda: f.read(1024 * 1024), b''):
            h.update(block)
    return h.hexdigest()


def load_selection(folder, expected_sha):
    folder = folder.resolve(strict=True)
    image_dir = folder / 'images'
    manifest = folder / 'selection.csv'
    meta_path = folder / 'selection_metadata.json'
    ready_path = folder / 'READY.json'
    for p in (manifest, meta_path, ready_path):
        if p.is_symlink() or not p.is_file():
            raise ValueError(f'Missing or symlinked selection file: {p}')
    if image_dir.is_symlink() or not image_dir.is_dir():
        raise ValueError('Image directory missing or symlinked')
    if sha(manifest) != expected_sha:
        raise ValueError('The historical selection is not identical')
    meta = json.loads(meta_path.read_text(encoding='utf-8'))
    ready = json.loads(ready_path.read_text(encoding='utf-8'))
    if (meta.get('selection_sha256') != expected_sha or ready.get('selection_sha256') != expected_sha
            or meta.get('repository') != 'ComplexDataLab/OpenFake'
            or meta.get('revision') != '3247b942f18d39d1fd476b1077852af033d35d8c'
            or meta.get('shard') != 'core/test-00000-of-00013.parquet'
            or meta.get('shard_sha256') != 'e08876bffe0b8641d705a0d7d55b9cfa547ad44649e6c300de3c32306054f698'):
        raise ValueError('Locked selection metadata mismatch')
    with manifest.open(encoding='utf-8-sig', newline='') as f:
        reader = csv.DictReader(f)
        required = {'row_id', 'binary_label', 'group', 'image_sha256', 'filename'}
        if not required.issubset(reader.fieldnames or []):
            raise ValueError('Missing selection fields')
        original = list(reader)
    if len(original) != 1800 or ready.get('image_count') != 1800 or meta.get('records') != 1800:
        raise ValueError('Unexpected number of samples')
    groups = Counter(r['group'] for r in original if r['binary_label'] == '1')
    expected_groups = {'gpt-image-1.5': 200, 'midjourney-7': 200, 'z-image-turbo': 200, 'illustrious': 200}
    if (Counter(r['binary_label'] for r in original) != {'0': 1000, '1': 800}
            or groups != expected_groups or meta.get('group_fake_counts') != expected_groups):
        raise ValueError('Unexpected label or generator counts')
    seen_ids, seen_hashes, seen_paths, rows, paths = set(), set(), set(), [], []
    for item in original:
        rid, label, group = item['row_id'], item['binary_label'], item['group']
        digest, name = item['image_sha256'], item['filename']
        if (not rid or rid in seen_ids or not re.fullmatch(r'[0-9a-f]{64}', digest)
                or digest in seen_hashes or name != hashlib.sha256(rid.encode('utf-8')).hexdigest() + '.img'
                or (label == '0' and group != 'real')):
            raise ValueError('Invalid or duplicate sample identity')
        path = image_dir / name
        if (path.is_symlink() or not path.is_file() or not path.resolve().is_relative_to(image_dir.resolve())
                or path.resolve() in seen_paths or sha(path) != digest):
            raise ValueError(f'Missing or changed image: {rid}')
        seen_ids.add(rid); seen_hashes.add(digest); seen_paths.add(path.resolve())
        rows.append({'sha256': digest, 'label': label, 'row_id': rid, 'group': group})
        paths.append(str(path.resolve()))
    return rows, paths, meta


def main():
    parser = argparse.ArgumentParser()
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument('--smoke', action='store_true')
    mode.add_argument('--full', action='store_true')
    args = parser.parse_args()
    output = RUN / 'openfake_paired_scores_v1'
    if args.full and (output.exists() or output.is_symlink()):
        raise FileExistsError('Output exists; refusing overwrite')

    rows, paths, selection_meta = load_selection(SELECTION, SELECTION_SHA)
    if sha(RUN / 'training_inventory/training_images.csv') != TRAINING_SHA:
        raise ValueError('Training inventory hash mismatch')
    cal_path = RUN / 'rebuilt_thresholds.json'
    if sha(cal_path) != CALIBRATION_SHA:
        raise ValueError('Rebuilt calibration hash mismatch')

    for path, expected in (
        (PREP / 'evaluate_ufd_rebuilt_v1.py', 'f9cdd25bbccfc3831ee5d1bbb94e71ab0ab4215467afd88b9ac4fb994e3109cd'),
        (PREP / 'calibrate_ufd_rebuilt_thresholds_v1.py', '89bac065251b425624854b518366412ac95a3f5f90b77d1a0eea2ba5c1c9412b'),
        (PROJECT / 'audit_source_all_heads_v1.py', 'da5deb6daf36502d53dad1a802f73584d5002dbc7d69f5f687f3b68f21529910'),
    ):
        if path.is_symlink() or not path.is_file() or sha(path) != expected:
            raise ValueError(f'Helper script identity mismatch: {path}')
    os.chdir(PROJECT)
    sys.path.insert(0, str(PROJECT))
    sys.path.insert(0, str(PREP))
    import evaluate_ufd_rebuilt_v1 as rebuilt
    import audit_source_all_heads_v1 as source
    project, commit = rebuilt.project_preflight(PROJECT)
    if commit != '81b1795c73ac60d33d705c8b8d3d94dbf05e1c32':
        raise ValueError('Unexpected project commit')
    for name, expected in source.CODE_GIT_BLOBS.items():
        if source.git_blob(project / name) != expected:
            raise ValueError(f'Project code identity mismatch: {name}')
    old_paths, old_thresholds, _ = source.load_models_and_thresholds()
    new_paths, new_hashes, training_hash = rebuilt.training_heads(
        RUN / 'repeat_1234', RUN / 'repeat_2025')
    if training_hash != TRAINING_SHA:
        raise ValueError('Rebuilt heads use a different training inventory')
    source_dir = RUN / 'source_rebuilt'
    complete = json.loads((source_dir / 'COMPLETE.json').read_text(encoding='utf-8'))
    calibration = json.loads(cal_path.read_text(encoding='utf-8'))
    for seed in SEEDS:
        p = source_dir / 'models' / f'{seed}_blend.pth'
        expected = complete['head_sha256'][f'{seed}_blend']
        if p.is_symlink() or not p.is_file() or sha(p) != expected:
            raise ValueError('Rebuilt blend head mismatch')
        new_paths[seed, 'blend'] = p
        new_hashes[f'{seed}_blend'] = expected
    if complete.get('head_sha256') != new_hashes or calibration.get('head_sha256') != new_hashes:
        raise ValueError('Rebuilt head bindings differ')
    if (calibration.get('source_manifest_sha256') != complete.get('source_manifest_sha256')
            or calibration.get('source_prediction_sha256') != sha(source_dir / 'clean_predictions.csv')
            or calibration.get('evaluation_metadata_sha256') != sha(source_dir / 'source_clean_metadata.json')):
        raise ValueError('Rebuilt source calibration binding mismatch')
    thresholds = {'old': {}, 'rebuilt': {}}
    for seed in SEEDS:
        for name in NAMES:
            key = f'{seed}_{name}'
            item = calibration['thresholds'][key]
            if item['strict_rule'] != 'probability > threshold':
                raise ValueError('Unexpected calibration rule')
            thresholds['old'][key] = float(old_thresholds[seed, name])
            thresholds['rebuilt'][key] = float(item['threshold'])
    if any(not math.isfinite(x) or not 0 <= x <= 1
           for vals in thresholds.values() for x in vals.values()):
        raise ValueError('Invalid source threshold')
    print('Selection, image bytes, project, checkpoints and source calibration verified.', flush=True)

    import torch
    from torch.utils.data import DataLoader
    import validate as v
    from models import get_model
    from verify_fake_only_eval import FakeOnlyDataset
    if not torch.cuda.is_available():
        raise RuntimeError('CUDA unavailable')
    v.set_seed()
    clip = get_model('CLIP:ViT-L/14').eval().cuda()
    heads, head_hashes = {}, {}
    for version, collection in (('old', old_paths), ('rebuilt', new_paths)):
        for (seed, name), path in collection.items():
            state = torch.load(path, map_location='cpu', weights_only=True)
            if (set(state) != {'weight', 'bias'} or tuple(state['weight'].shape) != (1, 768)
                    or tuple(state['bias'].shape) != (1,)
                    or not bool(torch.isfinite(state['weight']).all())
                    or not bool(torch.isfinite(state['bias']).all())):
                raise ValueError('Invalid head structure or values')
            head = copy.deepcopy(clip.fc)
            head.load_state_dict(state, strict=True)
            heads[version, seed, name] = head.eval().cuda()
            head_hashes[f'{version}_{seed}_{name}'] = sha(path)
    if len(heads) != 16:
        raise ValueError('Expected exactly 16 heads')
    labels = [int(r['label']) for r in rows]
    if args.smoke:
        indices = [next(i for i, y in enumerate(labels) if y == label) for label in (0, 1)]
        indices += [i for i in range(len(rows)) if i not in indices][:14]
        chosen_paths = [paths[i] for i in indices]
        chosen_labels = [labels[i] for i in indices]
        input_paths = (chosen_paths * 8)[:128]
        input_labels = (chosen_labels * 8)[:128]
    else:
        input_paths, input_labels = paths, labels
        output.mkdir(parents=True, exist_ok=False)
    try:
        prediction_hashes = {}
        for condition in ('clean', 'jpeg50'):
            scores = source.run_images(input_paths, input_labels, condition, clip, heads,
                                       torch, DataLoader, FakeOnlyDataset)
            if args.smoke:
                print(f'{condition}: smoke completed', flush=True)
                continue
            prediction = output / f'{condition}_predictions.csv'
            columns = [f'{v}_{s}_{n}' for v in ('old', 'rebuilt') for s in SEEDS for n in NAMES]
            with prediction.open('x', encoding='utf-8', newline='') as f:
                writer = csv.writer(f)
                writer.writerow(['image_sha256', 'label', 'row_id', 'group', *columns])
                for i, row in enumerate(rows):
                    writer.writerow([row['sha256'], row['label'], row['row_id'], row['group']] + [
                        float(scores[v, s, n][i]) for v in ('old', 'rebuilt')
                        for s in SEEDS for n in NAMES])
            prediction_hashes[condition] = sha(prediction)
        if args.smoke:
            print('Smoke passed; no scores or target metrics written.')
            return
        meta = {
            'dataset': selection_meta['repository'], 'revision': selection_meta['revision'],
            'subset': selection_meta['shard'], 'shard_sha256': selection_meta['shard_sha256'], 'selection_sha256': SELECTION_SHA,
            'selection_metadata_sha256': sha(SELECTION / 'selection_metadata.json'),
            'project_commit': commit, 'head_sha256': head_hashes,
            'rebuilt_calibration_sha256': CALIBRATION_SHA, 'source_thresholds': thresholds,
            'prediction_sha256': prediction_hashes, 'script_sha256': sha(Path(__file__).resolve()),
            'conditions': ['clean', 'jpeg50'], 'rule': 'probability > threshold',
            'torch': str(torch.__version__), 'cuda': torch.version.cuda,
            'torchvision': importlib.metadata.version('torchvision'),
            'pillow': importlib.metadata.version('Pillow'), 'python': sys.version,
            'limits': ['Exact-byte exclusions do not rule out near duplicates or unlisted historical and pretraining overlaps.',
                       'Previously observed OpenFake shard; exploratory repeat, not a blind test.',
                       'No target threshold tuning or target metrics performed here.'],
        }
        with (output / 'COMPLETE.json').open('x', encoding='utf-8') as f:
            json.dump(meta, f, ensure_ascii=False, indent=2)
            f.write('\n')
        print(f'Both conditions saved and hashed: {output}', flush=True)
    except Exception:
        if args.full and output.is_dir():
            (output / 'FAILED.txt').write_text(traceback.format_exc(), encoding='utf-8')
        raise


if __name__ == '__main__':
    main()
