"""Train the cached-feature Margin baseline with a fixed BCE teacher.

Run from the UniversalFakeDetect project root. Checkpoints and cache shards
use the formats in the supplied train_cached.py and train_cached_harm.py.
"""

import argparse
import copy
import glob
import hashlib
import os
import random

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset


def seed_all(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def load_cache(root, convert_features):
    files = sorted(glob.glob(os.path.join(root, "shard_*.pt")))
    if not files:
        raise FileNotFoundError(f"No shard_*.pt files found in {root}")
    features, labels, paths = [], [], []
    for filename in files:
        shard = torch.load(filename, map_location="cpu")
        x, y, p = shard["features"], shard["labels"], shard["paths"]
        if x.ndim != 2 or x.shape[1] != 768 or y.ndim != 1:
            raise ValueError(f"Unexpected feature or label shape in {filename}")
        if len(x) != len(y) or len(x) != len(p):
            raise ValueError(f"Feature/label/path count mismatch in {filename}")
        features.append(x.float() if convert_features else x)
        labels.append(y.float())
        paths.extend(p)
    x, y = torch.cat(features), torch.cat(labels)
    if not torch.all((y == 0) | (y == 1)).item():
        raise ValueError(f"Non-binary labels in {root}")
    if len(set(paths)) != len(paths):
        raise ValueError(f"Duplicate paths in {root}")
    return x, y, paths


def checkpoint_hash(path):
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def aligned_targets(clean_labels, clean_paths, teacher_margins, aug_labels, aug_paths):
    # Preserve the augmented order used by train_cached.py, including the
    # mapping from DataLoader's shuffled indices to examples.
    if len(clean_paths) != len(aug_paths):
        raise ValueError("Clean and augmented caches have different sizes")
    clean_index = {path: i for i, path in enumerate(clean_paths)}
    try:
        indices = torch.tensor([clean_index[path] for path in aug_paths], dtype=torch.long)
    except KeyError as error:
        raise ValueError(f"Augmented path missing from clean cache: {error.args[0]}") from error
    if not torch.equal(clean_labels[indices], aug_labels):
        raise ValueError("Clean/augmented labels do not agree by path")
    return teacher_margins[indices]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--lambda_margin", type=float, default=8.0)
    parser.add_argument("--margin", type=float, default=1.0)
    parser.add_argument("--lambda_harm", type=float, default=0.1)
    parser.add_argument("--epochs", type=int, default=10)
    parser.add_argument("--batch_size", type=int, default=4096)
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--seed", type=int, default=1234)
    parser.add_argument("--teacher", default="cached_models/bce_control.pth")
    parser.add_argument("--out", required=True)
    parser.add_argument("--smoke_batches", type=int, default=0,
                        help="Run this many batches of epoch 0 and exit without saving")
    args = parser.parse_args()
    if args.smoke_batches < 0 or args.epochs < 1 or args.batch_size < 1:
        parser.error("epochs and batch_size must be positive; smoke_batches must be nonnegative")
    if args.lambda_harm < 0:
        parser.error("lambda_harm must be nonnegative")
    if not args.smoke_batches and os.path.exists(args.out):
        raise FileExistsError(f"Output already exists: {args.out}")

    seed_all(args.seed)
    print("Loading augmented caches...", flush=True)
    roots = ["cached_features/train_aug_seed123", "cached_features/train_aug_seed456"]
    caches = [load_cache(root, convert_features=True) for root in roots]
    print("Loading clean cache...", flush=True)
    clean_x, clean_y, clean_paths = load_cache("cached_features/train_clean", convert_features=False)
    print(f"clean: {tuple(clean_x.shape)}, labels: {tuple(clean_y.shape)}", flush=True)

    # Keep precisely the initialization sequence of train_cached.py.
    fc = nn.Linear(768, 1).cuda()
    torch.nn.init.normal_(fc.weight.data, 0.0, 0.02)
    # Deepcopy does not draw random numbers, preserving the subsequent shuffle.
    teacher = copy.deepcopy(fc)
    checkpoint = torch.load(args.teacher, map_location="cpu")
    if checkpoint["weight"].shape != fc.weight.shape or checkpoint["bias"].shape != fc.bias.shape:
        raise ValueError("Teacher checkpoint has incompatible weight or bias shape")
    teacher.load_state_dict({"weight": checkpoint["weight"], "bias": checkpoint["bias"]}, strict=True)
    teacher.eval()
    teacher.requires_grad_(False)
    print(f"Teacher: {args.teacher} | sha256={checkpoint_hash(args.teacher)}", flush=True)
    print(f"Arguments: {vars(args)}", flush=True)

    # Compute once: the frozen teacher and clean features never change.
    teacher_margins = []
    with torch.no_grad():
        for start in range(0, len(clean_y), args.batch_size):
            end = start + args.batch_size
            clean_batch = clean_x[start:end].float().cuda(non_blocking=True)
            labels = clean_y[start:end].cuda(non_blocking=True)
            margin = (2 * labels - 1) * teacher(clean_batch).squeeze(1)
            if not torch.isfinite(margin).all().item():
                raise ValueError("Teacher produced a non-finite margin")
            teacher_margins.append(margin.cpu())
    teacher_margins = torch.cat(teacher_margins)
    datasets = []
    for root, (x, y, paths) in zip(roots, caches):
        target = aligned_targets(clean_y, clean_paths, teacher_margins, y, paths)
        datasets.append(TensorDataset(x, y, target))
        print(f"{root}: {tuple(x.shape)} | path and label alignment OK", flush=True)
    del clean_x, clean_y, clean_paths, teacher_margins, caches

    optimizer = torch.optim.AdamW(fc.parameters(), lr=args.lr, betas=(0.9, 0.999), weight_decay=0.0)
    bce_fn = nn.BCEWithLogitsLoss()
    for epoch in range(args.epochs):
        loader = DataLoader(datasets[epoch % 2], batch_size=args.batch_size, shuffle=True,
                            num_workers=4, pin_memory=True)
        fc.train()
        sums = torch.zeros(7, device="cuda")
        count = 0
        for batch_number, (feat, label, target) in enumerate(loader, start=1):
            feat = feat.cuda(non_blocking=True)
            label = label.cuda(non_blocking=True)
            target = target.cuda(non_blocking=True)
            z = fc(feat).squeeze(1)
            bce = bce_fn(z, label)
            student_margin = (2 * label - 1) * z
            margin_loss = torch.relu(args.margin - student_margin).mean()
            harm = torch.relu(target - student_margin).mean()
            loss = bce + args.lambda_margin * margin_loss + args.lambda_harm * harm
            if not torch.isfinite(loss).item():
                raise ValueError("Non-finite training loss")
            optimizer.zero_grad()
            loss.backward()
            if args.smoke_batches:
                grads = [p.grad for p in fc.parameters()]
                if any(g is None or not torch.isfinite(g).all().item() for g in grads):
                    raise RuntimeError("Student gradients are missing or non-finite")
                if not any(torch.count_nonzero(g).item() for g in grads):
                    raise RuntimeError("Student gradients are all zero")
            optimizer.step()
            n = label.numel()
            with torch.no_grad():
                sums += torch.stack((loss.detach(), bce.detach(), margin_loss.detach(), harm.detach(),
                                     (target > student_margin).float().mean(), target.mean(),
                                     student_margin.mean())) * n
            count += n
            if args.smoke_batches and batch_number >= args.smoke_batches:
                break
        values = (sums / count).cpu().tolist()
        print(f"Epoch {epoch:02d} | samples={count} | loss={values[0]:.6f} | bce={values[1]:.6f} | "
              f"margin={values[2]:.6f} | harm={values[3]:.6f} | active={values[4]:.4f} | "
              f"teacher_margin={values[5]:.6f} | student_margin={values[6]:.6f}", flush=True)
        if args.smoke_batches:
            if any(p.grad is not None for p in teacher.parameters()):
                raise RuntimeError("Frozen teacher unexpectedly received gradients")
            print("Smoke test complete; no checkpoint saved.", flush=True)
            return
    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    torch.save({"weight": fc.weight.detach().cpu(), "bias": fc.bias.detach().cpu()}, args.out)
    print("Saved:", args.out, flush=True)


if __name__ == "__main__":
    main()
