

import argparse
import random
import re
import shutil
from pathlib import Path
from collections import defaultdict

AUG_PATTERN = re.compile(r"^(.*?)(_aug\d+)?(\.[^.]+)$", re.IGNORECASE)


def base_name_of(filename: str) -> str:
    m = AUG_PATTERN.match(filename)
    if not m:
        return filename
    stem, _aug_suffix, ext = m.groups()
    return f"{stem}{ext}"


def is_augmented(filename: str) -> bool:
    return "_aug" in filename.lower()


def split_class(train_class_dir: Path, val_class_dir: Path, val_ratio: float,
                 seed: int, dry_run: bool):
    files = [f for f in train_class_dir.iterdir() if f.is_file()]
    groups = defaultdict(list)
    for f in files:
        groups[base_name_of(f.name)].append(f)

    group_keys = sorted(groups.keys())
    rng = random.Random(seed)
    rng.shuffle(group_keys)

    n_val_groups = max(1, round(len(group_keys) * val_ratio))
    val_keys = set(group_keys[:n_val_groups])

    val_class_dir.mkdir(parents=True, exist_ok=True)

    moved_to_val = 0
    deleted_aug = 0
    kept_train = 0
    for key, group_files in groups.items():
        if key in val_keys:
            for f in group_files:
                if is_augmented(f.name):
                    if not dry_run:
                        f.unlink()
                    deleted_aug += 1
                else:
                    dest = val_class_dir / f.name
                    if not dry_run:
                        shutil.move(str(f), str(dest))
                    moved_to_val += 1
        else:
            kept_train += len(group_files)

    return {
        "class": train_class_dir.name,
        "total_groups": len(group_keys),
        "val_groups": len(val_keys),
        "originals_moved_to_val": moved_to_val,
        "augmented_deleted": deleted_aug,
        "files_remaining_in_train": kept_train,
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-root", required=True,
                     help=r"Path to dataset root containing train/ (e.g. data\drone_damage)")
    ap.add_argument("--val-ratio", type=float, default=0.2,
                     help="Fraction of ORIGINAL images (groups) to send to val (default 0.2)")
    ap.add_argument("--seed", type=int, default=42, help="Random seed for reproducibility")
    ap.add_argument("--dry-run", action="store_true",
                     help="Show what would happen without moving/deleting any files")
    args = ap.parse_args()

    data_root = Path(args.data_root)
    train_root = data_root / "train"
    val_root = data_root / "val"

    if not train_root.exists():
        raise SystemExit(f"train folder not found: {train_root}")

    class_dirs = [d for d in train_root.iterdir() if d.is_dir()]
    if not class_dirs:
        raise SystemExit(f"No class subfolders found in {train_root}")

    print(f"{'DRY RUN — ' if args.dry_run else ''}Splitting {len(class_dirs)} classes "
          f"(val_ratio={args.val_ratio})\n")

    results = []
    for class_dir in sorted(class_dirs):
        val_class_dir = val_root / class_dir.name
        res = split_class(
            train_class_dir=class_dir,
            val_class_dir=val_class_dir,
            val_ratio=args.val_ratio,
            seed=args.seed,
            dry_run=args.dry_run,
        )
        results.append(res)
        print(f"  [{res['class']}] {res['total_groups']} original images -> "
              f"{res['val_groups']} moved to val "
              f"({res['originals_moved_to_val']} originals moved, "
              f"{res['augmented_deleted']} augmented copies deleted, "
              f"{res['files_remaining_in_train']} files remain in train)")

    print("\nDone." + (" (dry run — no files were actually moved)" if args.dry_run else ""))
    print("\nSummary:")
    total_val = sum(r["originals_moved_to_val"] for r in results)
    total_train = sum(r["files_remaining_in_train"] for r in results)
    total_deleted = sum(r["augmented_deleted"] for r in results)
    print(f"  Total files in val:   {total_val}")
    print(f"  Total files in train: {total_train}")
    print(f"  Augmented copies deleted (leakage prevention): {total_deleted}")


if __name__ == "__main__":
    main()