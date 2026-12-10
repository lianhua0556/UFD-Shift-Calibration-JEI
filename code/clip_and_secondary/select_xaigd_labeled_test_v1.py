"""Freeze the X-AIGD labeled test rows with real UIDs in the approved archive."""
import csv
import hashlib
import json
from collections import Counter
from pathlib import Path

import probe_xaigd_pairs_metadata_v1 as previous

REAL_PATH = Path('external_benchmarks/x_aigd_real_v1/data/train-00000-of-00001.parquet')
REAL_SHA = '5ed2d9e77904e2d3bc7f558af4cfd4afaa7dc6a5202c54d9274601d376016f51'
REAL_REV = 'e18a2963f7989466c3d0d9e5dfa2059b0e943120'
OUT = Path('external_benchmarks/x_aigd_selection_v1')
SCAN_SHA = '1692bcca1c6bcbdfed813a99b80eea3a0dcf72023b353a0855f799a770f5d010'


def sha_file(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b''):
            h.update(chunk)
    return h.hexdigest()


def main():
    import pyarrow.parquet as pq
    from huggingface_hub import HfApi, hf_hub_url
    import scan_communityforensics_metadata_v1 as scanner

    if OUT.exists():
        raise ValueError(f'清单目录已存在，不覆盖: {OUT}')
    scanner_bytes = Path('scan_communityforensics_metadata_v1.py').read_bytes().replace(b'\r\n', b'\n')
    if hashlib.sha256(scanner_bytes).hexdigest() != SCAN_SHA:
        raise ValueError('范围读取辅助脚本版本不符')
    if sha_file(REAL_PATH) != REAL_SHA:
        raise ValueError('真实图归档 SHA-256 不符')
    real = previous.unique_index(previous.read_csv('real_image_metadata.csv', previous.REAL_SHA))
    splits = previous.unique_index(previous.read_csv('uid_split.csv', previous.SPLIT_SHA))
    if len(real) != 4000 or set(real) != set(splits):
        raise ValueError('公开 UID 元数据不符')

    real_parquet = pq.ParquetFile(REAL_PATH)
    archive_rows = real_parquet.read(columns=['uid', 'source_dataset'], use_threads=False).to_pylist()
    archive = {}
    for i, r in enumerate(archive_rows):
        uid = str(r['uid'] or '').strip()
        if not uid or uid in archive or uid not in real or r['source_dataset'] != real[uid]['source_dataset']:
            raise ValueError('真实图归档 UID 或来源异常')
        archive[uid] = i
    if len(archive) != 1028:
        raise ValueError('真实图归档 UID 数量异常')
    available = {u for u in archive if splits[u]['split'] == 'test'}
    if len(available) != 545:
        raise ValueError('可用测试 UID 数量异常')

    info = HfApi().dataset_info(previous.REPO, revision=previous.REVISION, files_metadata=True)
    if info.sha != previous.REVISION:
        raise ValueError('公开生成图数据版本不符')
    found = [x for x in info.siblings if x.rfilename == previous.FAKE_FILE]
    if len(found) != 1 or not isinstance(found[0].size, int):
        raise ValueError('生成图分片大小或名称异常')
    url = hf_hub_url(repo_id=previous.REPO, filename=previous.FAKE_FILE,
                     repo_type='dataset', revision=previous.REVISION)
    source = scanner.CachedRangeFile(url, found[0].size, scanner.Budget())
    try:
        parquet = pq.ParquetFile(source)
        cols = ['uid', 'generator', 'width', 'height', 'image_format']
        if parquet.metadata.num_rows != 2419 or not set(cols).issubset(parquet.schema_arrow.names):
            raise ValueError('生成图分片行数或字段异常')
        data = parquet.read(columns=cols, use_threads=False).to_pylist()
        pairs, seen = [], set()
        for i, row in enumerate(data):
            uid = str(row['uid'] or '').strip()
            gen = str(row['generator'] or '').strip()
            if uid not in real or splits[uid]['split'] != 'test' or not gen:
                raise ValueError(f'生成图行 {i} 的 UID、划分或生成器异常')
            if (gen, uid) in seen:
                raise ValueError('同一生成器/UID 重复')
            seen.add((gen, uid))
            if uid in available:
                pairs.append({'generator': gen, 'uid': uid,
                    'source_dataset': real[uid]['source_dataset'], 'real_row_index': archive[uid],
                    'fake_row_index': i, 'fake_width': row['width'], 'fake_height': row['height'],
                    'fake_image_format': row['image_format']})
        if len(pairs) != 694:
            raise ValueError(f'可配对行数与旧元数据统计不同: {len(pairs)}')
        requests, byte_budget = source.requests, source.bytes_requested
    finally:
        source.close()

    pairs.sort(key=lambda r: (r['generator'], r['uid']))
    OUT.mkdir(parents=True, exist_ok=False)
    manifest = OUT / 'manifest.csv'
    with manifest.open('x', newline='', encoding='utf-8') as f:
        writer = csv.DictWriter(f, fieldnames=list(pairs[0]))
        writer.writeheader()
        writer.writerows(pairs)
    metadata = {'real_revision': REAL_REV, 'real_parquet_sha256': REAL_SHA,
                'fake_revision': previous.REVISION, 'fake_parquet_path': previous.FAKE_FILE,
                'fake_parquet_size': found[0].size, 'real_metadata_sha256': previous.REAL_SHA,
                'split_sha256': previous.SPLIT_SHA, 'manifest_sha256': sha_file(manifest),
                'selection': 'All labeled_test rows with matching UID in approved real archive; no target results used.',
                'records': len(pairs), 'unique_real_uids': len({r['uid'] for r in pairs}),
                'limitations': 'Row metadata only; embedded images not decoded or verified; UID can recur across generators.'}
    with (OUT / 'metadata.json').open('x', encoding='utf-8') as f:
        json.dump(metadata, f, ensure_ascii=False, indent=2)
        f.write('\n')
    print('===== 固定的候选配对清单 =====')
    print('生成图记录:', len(pairs), '| 不同真实图 UID:', metadata['unique_real_uids'])
    for generator, n in sorted(Counter(r['generator'] for r in pairs).items()):
        print(f'{generator}: {n}')
    print('真实图来源:', dict(sorted(Counter(r['source_dataset'] for r in pairs).items())))
    print('清单:', manifest)
    print('清单 SHA-256:', metadata['manifest_sha256'])
    print(f'生成图范围读取: {requests} 次，预留 {byte_budget / 1024**2:.2f} MiB')
    print('完成：只读取元数据，未提取图片或运行模型。UID 配对不排除尺寸、编码和数据重叠问题。')


if __name__ == '__main__':
    main()
