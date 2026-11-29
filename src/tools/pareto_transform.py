"""Prune a saved Pareto front by sampling distinct members in objective space."""

from __future__ import annotations

import argparse
import random
import sys
from pathlib import Path
from typing import Sequence

import numpy as np

if __package__ in (None, "", "src.tools"):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from pareto_explorer import NoParetoCandidatesError, _raw_objective_matrix, load_candidates


def farthest_point_sampling(
    points: np.ndarray, count: int, *, seed: int | None = None
) -> list[int]:
    if count <= 0:
        return []
    if count >= len(points):
        return list(range(len(points)))

    rng = random.Random(seed)
    norms = np.linalg.norm(points, axis=1)
    first = rng.choice(np.flatnonzero(np.isclose(norms, norms.min())).tolist())
    selected = [first]
    available = np.ones(len(points), dtype=bool)
    available[first] = False
    distances = np.linalg.norm(points - points[first], axis=1)

    while len(selected) < count:
        max_distance = distances[available].max()
        tied = np.flatnonzero(available & np.isclose(distances, max_distance))
        index = rng.choice(tied.tolist())
        selected.append(index)
        available[index] = False
        distances = np.minimum(distances, np.linalg.norm(points - points[index], axis=1))

    return sorted(selected)


def _gather_targets(paths: Sequence[Path]) -> dict[Path, set[Path]]:
    directories: dict[Path, set[Path]] = {}
    for raw_path in paths:
        path = raw_path.expanduser()
        if path.is_symlink():
            raise ValueError(f"Refusing to prune a symlink: {path}")
        if path.is_dir():
            directory = path.resolve()
            directories.setdefault(directory, set()).update(directory.glob("*.json"))
        elif path.is_file() and path.suffix == ".json":
            path = path.resolve()
            directories.setdefault(path.parent, set()).add(path)
        else:
            raise ValueError(f"Expected a directory or JSON file: {path}")
    return directories


def _plan_prune(files: set[Path], target: int, seed: int | None) -> list[Path]:
    candidates = []
    specs = None
    for path in sorted(files):
        if not path.is_file() or path.is_symlink():
            continue
        try:
            _, members, candidate_specs = load_candidates(path)
        except NoParetoCandidatesError:
            # Bookkeeping and historical JSON without current scoring stay intact.
            continue
        if specs is None:
            specs = candidate_specs
        if candidate_specs != specs:
            raise ValueError(f"Inconsistent optimize.scoring in {path}")
        candidates.extend(members)

    if len(candidates) <= target:
        return []
    points = _raw_objective_matrix(candidates, specs)
    unbounded = np.isinf(points).any(axis=0)
    points[:, unbounded] = np.arctan(points[:, unbounded])
    # Rescale before standardization so large finite objectives cannot overflow.
    magnitudes = np.abs(points).max(axis=0)
    magnitudes[magnitudes == 0] = 1.0
    points /= magnitudes
    centered = points - points.mean(axis=0)
    scale = centered.std(axis=0)
    scale[scale == 0] = 1.0
    keep = set(farthest_point_sampling(centered / scale, target, seed=seed))
    return [candidate.path for i, candidate in enumerate(candidates) if i not in keep]


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("paths", nargs="+", help="Pareto directories or candidate JSON files.")
    parser.add_argument(
        "--convert-metrics",
        action="store_true",
        help="Retired. Replay saved configurations to produce current objectives.",
    )
    parser.add_argument(
        "--prune", type=int, metavar="N", help="Keep up to N valid candidates per directory."
    )
    parser.add_argument("--seed", type=int, help="Seed for reproducible pruning tie-breaks.")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--apply", action="store_true", help="Remove files. Preview is the default.")
    mode.add_argument("--dry-run", action="store_true", help=argparse.SUPPRESS)
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    if args.convert_metrics:
        parser.error("--convert-metrics is retired. Replay the saved configs for current metrics.")
    if args.prune is None or args.prune < 1:
        parser.error("--prune requires a value greater than zero.")

    try:
        directories = _gather_targets([Path(path) for path in args.paths])
        removals = [
            path
            for files in directories.values()
            for path in _plan_prune(files, args.prune, args.seed)
        ]
        for path in removals:
            if args.apply:
                path.unlink()
            print(f"{'Removed' if args.apply else 'Would remove'} {path}")
    except (OSError, ValueError, TypeError) as exc:
        parser.error(str(exc))

    mode = "Applied" if args.apply else "Dry-run"
    print(f"{mode} complete: {len(removals)} removals.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
