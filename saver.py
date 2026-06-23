"""
saver.py : Appends human-vote records to votes.csv and maintains stats_summary.json.
"""

import csv
import json
import re
import threading
from collections import defaultdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Optional

from dataloader import ImagePair

_RUN_RE = re.compile(
    r'^sigma(?P<fg>\d+)_(?P<bg>\d+)__thridx\d+_pct(?P<pct>[\d.]+)_val[\d.]+$'
)

VOTES_CSV     = Path(__file__).parent / 'votes.csv'
STATS_SUMMARY = Path(__file__).parent / 'stats_summary.json'

FIELDNAMES = [
    'timestamp',
    'sample_id',
    'tile_x', 'tile_y', 'z_name',
    'sigma_fg_a', 'sigma_bg_a', 'thr_idx_a', 'thr_pct_a', 'thr_val_a', 'run_label_a',
    'sigma_fg_b', 'sigma_bg_b', 'thr_idx_b', 'thr_pct_b', 'thr_val_b', 'run_label_b',
    'winner',
]


class VoteSaver:
    def __init__(self, csv_path: Path = VOTES_CSV):
        self.csv_path = csv_path
        self._lock = threading.Lock()
        if not csv_path.exists():
            with open(csv_path, 'w', newline='') as f:
                csv.DictWriter(f, fieldnames=FIELDNAMES).writeheader()
            self._count = 0
        else:
            with open(csv_path) as f:
                self._count = max(0, sum(1 for _ in f) - 1)

    def save(self, pair: ImagePair, winner: str):
        row = {
            'timestamp':   datetime.now(timezone.utc).isoformat(),
            'sample_id':   pair.sample_id,
            'tile_x':      pair.tile[0],
            'tile_y':      pair.tile[1],
            'z_name':      pair.z_name,
            'sigma_fg_a':  pair.meta_a.sigma_fg,
            'sigma_bg_a':  pair.meta_a.sigma_bg,
            'thr_idx_a':   pair.meta_a.thr_idx,
            'thr_pct_a':   pair.meta_a.thr_pct,
            'thr_val_a':   pair.meta_a.thr_val,
            'run_label_a': pair.meta_a.run_label,
            'sigma_fg_b':  pair.meta_b.sigma_fg,
            'sigma_bg_b':  pair.meta_b.sigma_bg,
            'thr_idx_b':   pair.meta_b.thr_idx,
            'thr_pct_b':   pair.meta_b.thr_pct,
            'thr_val_b':   pair.meta_b.thr_val,
            'run_label_b': pair.meta_b.run_label,
            'winner':      winner,
        }
        with self._lock:
            with open(self.csv_path, 'a', newline='') as f:
                csv.DictWriter(f, fieldnames=FIELDNAMES).writerow(row)
            self._count += 1
        threading.Thread(target=self._update_summary, daemon=True).start()

    def undo(self) -> Optional[dict]:
        """Remove the last vote row and return it, or None if no votes."""
        if not self.csv_path.exists():
            return None
        with self._lock:
            with open(self.csv_path, 'r', newline='') as f:
                rows = list(csv.DictReader(f))
            if not rows:
                return None
            last = rows[-1]
            with open(self.csv_path, 'w', newline='') as f:
                writer = csv.DictWriter(f, fieldnames=FIELDNAMES)
                writer.writeheader()
                writer.writerows(rows[:-1])
            self._count = max(0, self._count - 1)
        threading.Thread(target=self._update_summary, daemon=True).start()
        return last

    def vote_count(self) -> int:
        return self._count

    def compute_stats(self) -> dict:
        if not self.csv_path.exists():
            return {'total_votes': 0, 'by_sigma': [], 'by_threshold': [], 'by_sample': []}

        with open(self.csv_path, newline='') as f:
            rows = [r for r in csv.DictReader(f) if r['winner'] not in ('skip', '')]

        sigma_stats   = defaultdict(lambda: {'wins': 0, 'losses': 0, 'ties': 0})
        thr_stats     = defaultdict(lambda: {'wins': 0, 'losses': 0, 'ties': 0})
        sample_stats  = defaultdict(lambda: {'A': 0, 'B': 0, 'tie': 0})

        for r in rows:
            sig_a = f"{r['sigma_fg_a']}/{r['sigma_bg_a']}"
            sig_b = f"{r['sigma_fg_b']}/{r['sigma_bg_b']}"
            pct_a = f"pct {float(r['thr_pct_a']):.0f}"
            pct_b = f"pct {float(r['thr_pct_b']):.0f}"
            w     = r['winner']

            sample_stats[r['sample_id']][w] = sample_stats[r['sample_id']].get(w, 0) + 1

            if w == 'A':
                sigma_stats[sig_a]['wins']   += 1
                sigma_stats[sig_b]['losses'] += 1
                thr_stats[pct_a]['wins']     += 1
                thr_stats[pct_b]['losses']   += 1
            elif w == 'B':
                sigma_stats[sig_b]['wins']   += 1
                sigma_stats[sig_a]['losses'] += 1
                thr_stats[pct_b]['wins']     += 1
                thr_stats[pct_a]['losses']   += 1
            elif w == 'tie':
                for d in (sigma_stats[sig_a], sigma_stats[sig_b],
                          thr_stats[pct_a], thr_stats[pct_b]):
                    d['ties'] += 1

        # Per-tile champions: for each (sample, tile_x, tile_y, z_name),
        # track net score (wins - losses) per run label.
        # The tile champion is the run with the highest net score.
        # If run A beat B but C later beat A, A has net=0 and C has net=1 → C wins.
        tile_net: dict[tuple, dict[str, int]] = defaultdict(lambda: defaultdict(int))
        for r in rows:
            key = (r['sample_id'], r['tile_x'], r['tile_y'], r['z_name'])
            if r['winner'] == 'A':
                tile_net[key][r['run_label_a']] += 1
                tile_net[key][r['run_label_b']] -= 1
            elif r['winner'] == 'B':
                tile_net[key][r['run_label_b']] += 1
                tile_net[key][r['run_label_a']] -= 1

        sigma_tiles: dict[str, int] = defaultdict(int)
        thr_tiles:   dict[str, int] = defaultdict(int)
        for net_map in tile_net.values():
            best_run = max(net_map, key=net_map.get)
            if net_map[best_run] <= 0:
                continue  # no clear winner yet for this tile
            m = _RUN_RE.match(best_run)
            if m:
                sigma_tiles[f"{m.group('fg')}/{m.group('bg')}"] += 1
                thr_tiles[f"pct {float(m.group('pct')):.0f}"] += 1

        def ranked(d):
            out = []
            for key, s in d.items():
                total = s['wins'] + s['losses'] + s['ties']
                out.append({
                    'key':      str(key),
                    'wins':     s['wins'],
                    'ties':     s['ties'],
                    'losses':   s['losses'],
                    'total':    total,
                    'win_rate': round(s['wins'] / total * 100, 1) if total else 0,
                })
            return sorted(out, key=lambda x: -x['win_rate'])

        def tile_ranked(d):
            total = sum(d.values())
            return sorted(
                [{'key': k, 'tiles': v,
                  'pct': round(v / total * 100, 1) if total else 0}
                 for k, v in d.items()],
                key=lambda x: -x['tiles'],
            )

        return {
            'total_votes':    len(rows),
            'by_sigma':       ranked(sigma_stats),
            'by_threshold':   ranked(thr_stats),
            'by_sample':      [{'sample': k, **v} for k, v in sample_stats.items()],
            'tile_champions': {
                'by_sigma':     tile_ranked(sigma_tiles),
                'by_threshold': tile_ranked(thr_tiles),
                'total_tiles':  len(tile_net),
            },
        }

    def _update_summary(self):
        with self._lock:
            stats = self.compute_stats()
        stats['updated_at'] = datetime.now(timezone.utc).isoformat()
        with open(STATS_SUMMARY, 'w') as f:
            json.dump(stats, f, indent=2)
