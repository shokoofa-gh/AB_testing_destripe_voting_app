"""
dataloader.py : Indexes the W&B sweep output directory and yields image pairs
for human comparison.

A pair is: same sample_id, same tile (x, y), same z-slice, different run params.

Index is cached to .index_cache.json on first scan (~1-2 min for 451K files)
and reused on subsequent runs. Delete the cache file to force a rebuild.

Density filtering:
  Each tile gets a density score = mean file size of its images (proxy for
  tissue content : compressed TIFFs with signal are larger than background).
  Scores are computed lazily per sample and cached in memory.
  density='high'  -> tiles above 67th percentile (sample-containing)
  density='low'   -> tiles below 33rd percentile (background/edge)
  density=None    -> no filter
"""

import json
import random
import re
import threading
from dataclasses import dataclass, asdict
from pathlib import Path
from typing import Optional

import numpy as np

SWEEP_ROOT = Path(
    '/mnt/flash/DEAP/users/shokoofa/post-processing/destripe_data/destripe_sweep_outputs_f'
)
CACHE_FILE = Path(__file__).parent / '.index_cache.json'

_RUN_RE = re.compile(
    r'^sigma(?P<sigma_fg>\d+)_(?P<sigma_bg>\d+)'
    r'__thridx(?P<thr_idx>\d+)'
    r'_pct(?P<thr_pct>[\d.]+)'
    r'_val(?P<thr_val>[\d.]+)$'
)
_TILE_RE = re.compile(r'^(\d+)_(\d+)$')


@dataclass
class RunMeta:
    run_label: str
    sigma_fg: int
    sigma_bg: int
    thr_idx: int
    thr_pct: float
    thr_val: float


@dataclass
class ImagePair:
    sample_id: str
    tile: tuple
    z_name: str
    meta_a: RunMeta
    meta_b: RunMeta
    path_a: Path
    path_b: Path


def _parse_run(run_label: str) -> Optional[RunMeta]:
    m = _RUN_RE.match(run_label)
    if not m:
        return None
    return RunMeta(
        run_label=run_label,
        sigma_fg=int(m.group('sigma_fg')),
        sigma_bg=int(m.group('sigma_bg')),
        thr_idx=int(m.group('thr_idx')),
        thr_pct=float(m.group('thr_pct')),
        thr_val=float(m.group('thr_val')),
    )


class SweepLoader:
    """
    Scans SWEEP_ROOT and builds a lookup:
      _index[sample_id][(tile_x, tile_y)][z_name] -> [run_label, ...]
    """

    def __init__(self, sweep_root: Path = SWEEP_ROOT, cache: bool = True):
        self.sweep_root = sweep_root
        self._index: dict[str, dict[tuple, dict[str, list[str]]]] = {}
        self._run_meta: dict[str, RunMeta] = {}
        self._seen: set[tuple] = set()
        self._density_cache: dict[str, dict] = {}
        self._density_lock = threading.Lock()

        if cache and CACHE_FILE.exists():
            self._load_cache()
        else:
            self._build_index()
            if cache:
                self._save_cache()

        # precompute density scores in background (file stats) so first filter is instant
        threading.Thread(target=self._precompute_all_density, daemon=True).start()

    # index build 

    def _build_index(self):
        print('Building index (scanning sweep outputs)…')
        for sample_dir in sorted(self.sweep_root.iterdir()):
            if not sample_dir.is_dir():
                continue
            sample_id = sample_dir.name
            self._index[sample_id] = {}

            for run_dir in sorted(sample_dir.iterdir()):
                if not run_dir.is_dir():
                    continue
                meta = _parse_run(run_dir.name)
                if meta is None:
                    continue
                self._run_meta[run_dir.name] = meta

                for tile_dir in sorted(run_dir.iterdir()):
                    if not tile_dir.is_dir():
                        continue
                    m = _TILE_RE.match(tile_dir.name)
                    if not m:
                        continue
                    tile_key = (int(m.group(1)), int(m.group(2)))
                    slot = self._index[sample_id].setdefault(tile_key, {})

                    for img in sorted(tile_dir.iterdir()):
                        if img.suffix.lower() not in {'.tif', '.tiff'}:
                            continue
                        slot.setdefault(img.name, []).append(run_dir.name)

        print(f'Index built: {sum(len(v) for v in self._index.values())} tiles '
              f'across {len(self._index)} samples')

    # cache 

    def _save_cache(self):
        serialisable = {
            'run_meta': {k: asdict(v) for k, v in self._run_meta.items()},
            'index': {
                sid: {
                    f'{tx}_{ty}': z_map
                    for (tx, ty), z_map in tiles.items()
                }
                for sid, tiles in self._index.items()
            },
        }
        with open(CACHE_FILE, 'w') as f:
            json.dump(serialisable, f)
        print(f'Index cached → {CACHE_FILE}')

    def _load_cache(self):
        with open(CACHE_FILE) as f:
            data = json.load(f)
        self._run_meta = {k: RunMeta(**v) for k, v in data['run_meta'].items()}
        for sid, tiles in data['index'].items():
            self._index[sid] = {}
            for tile_str, z_map in tiles.items():
                tx, ty = tile_str.split('_')
                self._index[sid][(int(tx), int(ty))] = z_map

    # density scoring 

    def _compute_density_scores(self, sample_id: str) -> dict:
        """
        Combined density score per (tile, z_name):
          z_centrality  = 1 − 2·|rank − 0.5|   (1.0 at centre, 0.0 at edges)
          file_rank     = percentile rank of file size within sample (0.0–1.0)
          density_score = 0.5·z_centrality + 0.5·file_rank

        Threshold at median : high = above median, low = below.
        File sizes collected via stat (no TIFF read), cached in memory.
        """
        with self._density_lock:
            if sample_id in self._density_cache:
                return self._density_cache[sample_id]

            # collect file sizes for all (tile, z_name)
            sizes: dict[tuple, int] = {}
            for tile, z_dict in self._index[sample_id].items():
                tile_str = f'{tile[0]}_{tile[1]}'
                for z_name, runs in z_dict.items():
                    if not runs:
                        continue
                    path = self.sweep_root / sample_id / runs[0] / tile_str / z_name
                    try:
                        sizes[(tile, z_name)] = path.stat().st_size
                    except OSError:
                        sizes[(tile, z_name)] = 0

            # ECDF rank per file size : handles ties, no index() bug
            all_keys = list(sizes.keys())
            all_vals = np.array([sizes[k] for k in all_keys], dtype=np.float64)
            scores: dict[tuple, float] = {}
            n = len(all_vals)
            for k, v in zip(all_keys, all_vals):
                below = float(np.sum(all_vals < v))
                equal = float(np.sum(all_vals == v))
                scores[k] = (below + 0.5 * equal) / n   # 0.0–1.0

            # Tight thresholds: top 25% = high density, bottom 25% = low density.
            # z-position is intentionally excluded : brain start-depth varies by sample,
            # so file size alone is a more reliable signal than z-rank.
            vals = list(scores.values())
            self._density_cache[sample_id] = {
                'scores':       scores,
                'hi_threshold': float(np.percentile(vals, 75)),
                'lo_threshold': float(np.percentile(vals, 25)),
            }
            return self._density_cache[sample_id]

    def _precompute_all_density(self):
        for sid in self._index:
            self._compute_density_scores(sid)

    # public API

    @property
    def sample_ids(self) -> list[str]:
        return sorted(self._index.keys())

    def get_pair(
        self,
        sample_id: Optional[str] = None,
        density: Optional[str] = None,   # 'high' | 'low' | None
    ) -> Optional[ImagePair]:
        pool = [sample_id] if sample_id else list(self._index.keys())
        random.shuffle(pool)

        for sid in pool:
            dt = self._compute_density_scores(sid) if density else None

            tiles = list(self._index[sid].keys())
            random.shuffle(tiles)

            for tile in tiles:
                z_items = list(self._index[sid][tile].items())
                random.shuffle(z_items)   # ← prevents always picking z=000000

                for z_name, run_labels in z_items:
                    if dt is not None:
                        score = dt['scores'].get((tile, z_name), 0.5)
                        if density == 'high' and score < dt['hi_threshold']:
                            continue
                        if density == 'low'  and score >= dt['lo_threshold']:
                            continue

                    if len(run_labels) < 2:
                        continue
                    candidates = [
                        (a, b) for i, a in enumerate(run_labels)
                        for b in run_labels[i + 1:]
                        if (sid, tile, z_name, a, b) not in self._seen
                    ]
                    if not candidates:
                        continue
                    run_a_lbl, run_b_lbl = random.choice(candidates)
                    self._seen.add((sid, tile, z_name, run_a_lbl, run_b_lbl))
                    tile_folder = f'{tile[0]}_{tile[1]}'
                    return ImagePair(
                        sample_id=sid,
                        tile=tile,
                        z_name=z_name,
                        meta_a=self._run_meta[run_a_lbl],
                        meta_b=self._run_meta[run_b_lbl],
                        path_a=self.sweep_root / sid / run_a_lbl / tile_folder / z_name,
                        path_b=self.sweep_root / sid / run_b_lbl / tile_folder / z_name,
                    )

        if self._seen:
            self._seen.clear()
            return self.get_pair(sample_id, density)
        return None

    def available_slots(self, sample_id: Optional[str] = None) -> int:
        samples = [sample_id] if sample_id else list(self._index.keys())
        return sum(
            1
            for sid in samples
            for tile in self._index[sid]
            for runs in self._index[sid][tile].values()
            if len(runs) >= 2
        )
