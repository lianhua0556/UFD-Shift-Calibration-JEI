"""Score fixed source-real images and freeze a source-only DEAR threshold."""
import csv
import hashlib
import importlib.util
import json
import math
import os
import subprocess
import sys
import time
from pathlib import Path, PurePosixPath

CAL = Path('/workspace/ufd-dear-source-calibration-20261102-v1')
DEAR = Path('/workspace/ufd-dear-c-20261102-v1')
PROJECT = Path('/workspace/ufd-project-20261101')
OUT = CAL / 'source_calibration_scores_v1'
MANIFEST_SHA = '57e476ea2bfa17c7eb1f1873ebe23805c39240e6e3fec7e20926361f7ca0be54'
RESTORE_SUMMARY_SHA = '814ba915e26ef16331fe8f630f8834344b7e7155b3b489b35586e849a8d52dc8'
SMOKE_SHA = '0a552247b7e88181585612be5dfedbc6c950c22bd8072e6abe10523ef7628345'
SMOKE_SUMMARY_SHA = '15afa0f53f5be47eb544940ffdd1d2aa654702d66a658de8623249ee316eb217'
WEIGHT_SHA = 'c8fa321d0cac86d36def6508f787f65bf22420d4648722956ad00375a347c7bc'
COMMIT = '5e0dc665eee24b632c03be09a27a05319abc9e7f'
FIELDS = ('relative_path', 'image_sha256', 'logit')


def sha(path):
    h = hashlib.sha256()
    with path.open('rb') as f:
        for block in iter(lambda: f.read(1024 * 1024), b''):
            h.update(block)
    return h.hexdigest()


def require(ok, message):
    if not ok:
        raise ValueError(message)


def source_rows():
    manifest, image_root = CAL / 'source_manifest.csv', CAL / 'source_real_images'
    require(sha(manifest) == MANIFEST_SHA, 'Source manifest hash mismatch')
    with manifest.open(encoding='utf-8-sig', newline='') as f:
        rows = list(csv.DictReader(f))
    real = [r for r in rows if r['label'] == '0']
    require(len(rows) == 8000 and len(real) == 4000 and sum(r['label'] == '1' for r in rows) == 4000, 'Invalid source counts')
    require(len({r['relative_path'] for r in real}) == 4000 and len({r['sha256'] for r in real}) == 4000, 'Duplicate source identity')
    result = []
    for row in real:
        rel = PurePosixPath(row['relative_path'])
        require(not rel.is_absolute() and len(rel.parts) >= 3 and '0_real' in rel.parts and all(p not in ('', '.', '..') and ':' not in p for p in rel.parts), 'Unsafe source path')
        path = image_root.joinpath(*rel.parts)
        require(path.is_file() and not path.is_symlink() and path.resolve().is_relative_to(image_root.resolve()), f'Invalid source image: {rel}')
        require(sha(path) == row['sha256'], f'Source image hash mismatch: {rel}')
        result.append({'relative_path': rel.as_posix(), 'sha256': row['sha256'], 'path': str(path.resolve())})
    return result


def saved_rows(path, expected):
    if not path.exists():
        return []
    require(path.is_file() and not path.is_symlink(), 'Invalid saved prediction file')
    with path.open(encoding='utf-8', newline='') as f:
        reader = csv.DictReader(f)
        require(tuple(reader.fieldnames or ()) == FIELDS, 'Prediction header mismatch')
        rows = list(reader)
    require(len(rows) <= len(expected), 'Too many prediction rows')
    for row, source in zip(rows, expected):
        require(None not in row and all(value is not None for value in row.values()), 'Incomplete prediction row')
        require(row['relative_path'] == source['relative_path'] and row['image_sha256'] == source['sha256'], 'Prediction prefix identity mismatch')
        require(math.isfinite(float(row['logit'])), 'Invalid source logit')
    return rows


def source_threshold(values):
    require(len(values) == 4000 and all(math.isfinite(v) for v in values), 'Invalid source scores')
    threshold = sorted(values, reverse=True)[20]
    fp = sum(v > threshold for v in values)
    ties = sum(v == threshold for v in values)
    require(fp <= 20, 'Source threshold exceeds expected false-positive count')
    return threshold, fp, ties


def main():
    require(not OUT.is_symlink(), 'Output path must not be a symlink')
    require(not (OUT / 'COMPLETE.json').exists(), 'Completed output exists; do not overwrite')
    require(sha(CAL / 'source_real_restore_summary.json') == RESTORE_SUMMARY_SHA, 'Restore summary mismatch')
    require(sha(CAL / 'source_smoke_v1/smoke_source.py') == SMOKE_SHA, 'Smoke script mismatch')
    require(sha(CAL / 'source_smoke_v1/smoke_summary.json') == SMOKE_SUMMARY_SHA, 'Smoke summary mismatch')
    smoke = json.loads((CAL / 'source_smoke_v1/smoke_summary.json').read_text(encoding='utf-8'))
    require(smoke.get('status') == 'PASS' and smoke.get('scores_saved') is False, 'Smoke status mismatch')
    code, weight = DEAR / 'code', DEAR / 'weights/dear_c/model_best.pth'
    commit = subprocess.check_output(['git', '-C', str(code), 'rev-parse', 'HEAD'], text=True).strip()
    status = subprocess.check_output(['git', '-C', str(code), 'status', '--porcelain'], text=True).strip()
    require(commit == COMMIT and not status and sha(weight) == WEIGHT_SHA, 'DEAR code or weight mismatch')
    project_commit = subprocess.check_output(['git', '-C', str(PROJECT), 'rev-parse', 'HEAD'], text=True).strip()
    require(project_commit == '81b1795c73ac60d33d705c8b8d3d94dbf05e1c32', 'Project commit mismatch')
    for filename, wanted in [('validate.py', '455ab3ae89c64d1ad96b870ca31d1d13c88272ea'), ('verify_fake_only_eval.py', 'e1c9010f1aa09997ac3645c664a6fdc56eeedd0c')]:
        actual = subprocess.check_output(['git', '-C', str(PROJECT), 'hash-object', filename], text=True).strip()
        require(actual == wanted, f'Preprocessing mismatch: {filename}')
    rows = source_rows()
    print('Source manifest, 4000 image hashes, smoke, model and code: PASS', flush=True)

    sys.path.insert(0, str(PROJECT))
    import numpy as np
    import PIL
    import torch
    import torchvision
    import torchvision.transforms as transforms
    import validate as validation
    from verify_fake_only_eval import FakeOnlyDataset
    require(torch.cuda.is_available(), 'CUDA unavailable')
    validation.set_seed()

    metadata = {
        'source_manifest_sha256': MANIFEST_SHA, 'restore_summary_sha256': RESTORE_SUMMARY_SHA,
        'smoke_script_sha256': SMOKE_SHA, 'smoke_summary_sha256': SMOKE_SUMMARY_SHA,
        'scoring_script_sha256': sha(Path(__file__).resolve()), 'weight_sha256': WEIGHT_SHA,
        'dear_commit': COMMIT, 'project_commit': project_commit, 'condition': 'clean',
        'n_real': 4000, 'selection': 'all fixed source manifest label 0 in manifest order',
        'protocol': 'UFD image decoder; DEAR native input (up to 4MP) and ImageNet normalization',
        'rule': '21st highest source logit, strict logit > threshold; target scores not used',
        'torch': str(torch.__version__), 'torchvision': str(torchvision.__version__),
        'numpy': str(np.__version__), 'pillow': str(PIL.__version__), 'python': sys.version,
    }
    if OUT.exists():
        require(OUT.is_dir() and (OUT / 'run_metadata.json').is_file(), 'Existing output directory incomplete')
        require(json.loads((OUT / 'run_metadata.json').read_text(encoding='utf-8')) == metadata, 'Existing output metadata mismatch')
    else:
        OUT.mkdir()
        with (OUT / 'run_metadata.json').open('x', encoding='utf-8') as f:
            json.dump(metadata, f, indent=2, ensure_ascii=False)
            f.write('\n')

    scores_path = OUT / 'source_real_predictions.csv'
    saved = saved_rows(scores_path, rows)
    if not scores_path.exists():
        with scores_path.open('x', encoding='utf-8', newline='') as f:
            csv.writer(f, lineterminator='\n').writerow(FIELDS)

    sys.path.insert(0, str(code))
    spec = importlib.util.spec_from_file_location('dear_official_inference', code / 'scripts/inference.py')
    official = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(official)
    detector = official.build_detector('dear_c', str(weight), 'cuda')
    state = torch.load(weight, map_location='cpu', weights_only=True)['model']
    if not any(key.startswith('backbone.') for key in state):
        state = {f'backbone.{key}': value for key, value in state.items()}
    detector.model.load_state_dict(state, strict=True)
    detector.eval()
    transform = transforms.Compose([transforms.ToTensor(), transforms.Normalize(mean=official.IMAGENET_MEAN, std=official.IMAGENET_STD)])
    paths = [r['path'] for r in rows]
    view = FakeOnlyDataset(paths, None)
    view.labels_dict = {path: 0 for path in paths}
    view.transform = lambda image: image
    start = time.perf_counter()
    print(f'Source clean: resuming at {len(saved)}/4000', flush=True)
    with scores_path.open('a', encoding='utf-8', newline='') as f:
        writer = csv.writer(f, lineterminator='\n')
        for i in range(len(saved), len(rows)):
            image, label, path = view[i]
            require(str(Path(path).resolve()) == paths[i] and int(label) == 0, 'Source identity/order mismatch')
            require(0 < image.width * image.height <= 4_000_000, 'Unexpected source image size')
            tensor = transform(image).unsqueeze(0).cuda()
            with torch.inference_mode():
                logit = detector.predict(tensor)
            require(logit.numel() == 1 and bool(torch.isfinite(logit).all()), 'Invalid DEAR output')
            writer.writerow([rows[i]['relative_path'], rows[i]['sha256'], float(logit.item())])
            f.flush()
            del image, tensor, logit
            if (i + 1) % 500 == 0 or i + 1 == len(rows):
                print(f'Source clean: {i + 1}/4000; elapsed {time.perf_counter()-start:.1f}s', flush=True)

    scored = saved_rows(scores_path, rows)
    require(len(scored) == 4000, 'Incomplete source scores')
    values = [float(row['logit']) for row in scored]
    threshold, fp, ties = source_threshold(values)
    calibration = {
        'status': 'complete', 'source_manifest_sha256': MANIFEST_SHA,
        'source_predictions_sha256': sha(scores_path), 'run_metadata_sha256': sha(OUT / 'run_metadata.json'),
        'scoring_script_sha256': metadata['scoring_script_sha256'],
        'source_real_count': 4000, 'threshold_logit': threshold, 'threshold_rank_descending': 21,
        'strict_rule': 'logit > threshold', 'source_false_positives': fp,
        'source_fpr': fp / 4000, 'ties_at_threshold': ties,
        'default_threshold_logit': 0.0,
        'source_default_false_positives': sum(value > 0 for value in values),
        'target_predictions_used_to_choose_threshold': False,
        'limits': ['Source is a development set and may overlap DEAR training.', 'Threshold fitting followed observation of target results; exploratory only.', 'Source FPR is in-sample and does not guarantee target FPR.'],
    }
    calibration_path = OUT / 'calibration.json'
    if calibration_path.exists():
        require(json.loads(calibration_path.read_text(encoding='utf-8')) == calibration, 'Existing calibration does not match recomputation')
    else:
        with calibration_path.open('x', encoding='utf-8') as f:
            json.dump(calibration, f, indent=2, ensure_ascii=False)
            f.write('\n')
    complete = {'status': 'complete', 'calibration_sha256': sha(calibration_path), 'source_predictions_sha256': sha(scores_path), 'run_metadata_sha256': sha(OUT / 'run_metadata.json'), 'scoring_script_sha256': metadata['scoring_script_sha256']}
    with (OUT / 'COMPLETE.json').open('x', encoding='utf-8') as f:
        json.dump(complete, f, indent=2, ensure_ascii=False)
        f.write('\n')
    print(json.dumps(calibration, indent=2, ensure_ascii=False))
    print('calibration.json SHA-256:', sha(calibration_path))
    print('COMPLETE.json SHA-256:', sha(OUT / 'COMPLETE.json'))
    print('Output directory:', OUT)


if __name__ == '__main__':
    main()
