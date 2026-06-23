"""
app.py : Flask arena UI for comparing destripe sweep outputs side by side.

Features:
  - Sigma/threshold values from user saved to CSV
  - Back button to undo the last vote
  - Per-image contrast adjustment via Ctrl+click (Canvas-based, independent per side)
  - Stats modal showing win rates by sigma combo and threshold value
  - Density filter: 'high' (tissue-containing tiles) | 'low' | 'both'

Usage:
    conda activate lct-deap
    cd AB_testing_destripe_voting_app/
    python app.py
    # open http://localhost:5000
"""

import csv
import io
import sys
from functools import lru_cache
from pathlib import Path

import numpy as np
from flask import Flask, jsonify, request, send_file
from tifffile import imread

sys.path.insert(0, str(Path(__file__).parent))
from dataloader import SweepLoader, ImagePair, RunMeta
from saver import VoteSaver

app = Flask(__name__)
loader = SweepLoader()
saver  = VoteSaver()

# seed _seen from votes.csv so already-voted pairs are never reshown after restart
import csv as _csv
if saver.csv_path.exists():
    with open(saver.csv_path) as _f:
        for _row in _csv.DictReader(_f):
            if _row.get('winner') in ('A', 'B', 'tie'):
                loader._seen.add((
                    _row['sample_id'],
                    (int(_row['tile_x']), int(_row['tile_y'])),
                    _row['z_name'],
                    _row['run_label_a'],
                    _row['run_label_b'],
                ))

SWEEP_ROOT   = loader.sweep_root
vote_history = []   # list of {'pair': dict, 'winner': str}  - for undo
MAX_HISTORY  = 20


# image helpers 

MAX_PX = 1024   # downsample to this before sending - 4× fewer pixels than 2048

@lru_cache(maxsize=128)
def _render_jpeg(path_str: str) -> bytes:
    """Read TIFF, normalize, resize, encode as JPEG. Cached by path string."""
    from PIL import Image
    img = imread(path_str).astype(np.float32)
    p1, p99 = np.percentile(img, (1, 99))
    img = np.clip((img - p1) / max(p99 - p1, 1e-9), 0, 1)
    pil = Image.fromarray((img * 255).astype(np.uint8))
    if max(pil.size) > MAX_PX:
        pil.thumbnail((MAX_PX, MAX_PX), Image.BILINEAR)
    buf = io.BytesIO()
    pil.save(buf, format='JPEG', quality=85, optimize=False)
    buf.seek(0)
    return buf.read()


def pair_to_dict(pair: ImagePair) -> dict:
    return {
        'sample_id': pair.sample_id,
        'tile':      list(pair.tile),
        'z_name':    pair.z_name,
        'path_a':    str(pair.path_a),
        'path_b':    str(pair.path_b),
        'meta_a':    {'run_label': pair.meta_a.run_label,
                      'sigma_fg': pair.meta_a.sigma_fg,
                      'sigma_bg': pair.meta_a.sigma_bg,
                      'thr_idx':  pair.meta_a.thr_idx,
                      'thr_pct':  pair.meta_a.thr_pct,
                      'thr_val':  pair.meta_a.thr_val},
        'meta_b':    {'run_label': pair.meta_b.run_label,
                      'sigma_fg': pair.meta_b.sigma_fg,
                      'sigma_bg': pair.meta_b.sigma_bg,
                      'thr_idx':  pair.meta_b.thr_idx,
                      'thr_pct':  pair.meta_b.thr_pct,
                      'thr_val':  pair.meta_b.thr_val},
    }


#  routes  

@app.get('/api/pair')
def api_pair():
    sample  = request.args.get('sample') or None
    density = request.args.get('density') or None
    pair    = loader.get_pair(sample, density)
    if pair is None:
        return jsonify({'error': 'No pairs available'}), 404
    return jsonify(pair_to_dict(pair))


@app.get('/api/image')
def api_image():
    path = Path(request.args.get('path', ''))
    try:
        path.relative_to(SWEEP_ROOT)
    except ValueError:
        return 'Forbidden', 403
    if not path.exists():
        return 'Not found', 404
    return send_file(io.BytesIO(_render_jpeg(str(path))), mimetype='image/jpeg')


@app.post('/api/vote')
def api_vote():
    body    = request.get_json()
    winner  = body.get('winner')
    pair_raw = body.get('pair')
    sample  = body.get('sample') or None
    density = body.get('density') or None

    if winner not in ('A', 'B', 'tie', 'skip'):
        return jsonify({'error': 'invalid winner'}), 400

    if winner != 'skip':
        pair = ImagePair(
            sample_id=pair_raw['sample_id'],
            tile=tuple(pair_raw['tile']),
            z_name=pair_raw['z_name'],
            meta_a=RunMeta(**pair_raw['meta_a']),
            meta_b=RunMeta(**pair_raw['meta_b']),
            path_a=Path(pair_raw['path_a']),
            path_b=Path(pair_raw['path_b']),
        )
        saver.save(pair, winner)
        vote_history.append({'pair': pair_raw, 'winner': winner})
        if len(vote_history) > MAX_HISTORY:
            vote_history.pop(0)

    next_pair = loader.get_pair(sample, density)
    return jsonify({
        'votes':     saver.vote_count(),
        'next_pair': pair_to_dict(next_pair) if next_pair else None,
    })


@app.post('/api/undo')
def api_undo():
    if not vote_history:
        return jsonify({'error': 'nothing to undo'}), 400
    last = vote_history.pop()
    saver.undo()
    return jsonify({
        'votes':      saver.vote_count(),
        'prev_pair':  last['pair'],
        'prev_winner': last['winner'],
    })


@app.get('/api/stats-detail')
def api_stats_detail():
    return jsonify(saver.compute_stats())


@app.get('/api/stats')
def api_stats():
    sample  = request.args.get('sample') or None
    density = request.args.get('density') or None
    return jsonify({
        'samples': loader.sample_ids,
        'slots':   loader.available_slots(sample),
        'votes':   saver.vote_count(),
    })


@app.get('/')
def index():
    return HTML


#  frontend 

HTML = r"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="UTF-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>Destripe Arena</title>
<style>
* { box-sizing: border-box; margin: 0; padding: 0; }
body { background: #0f0f0f; color: #e0e0e0; font-family: system-ui, sans-serif;
       height: 100vh; display: flex; flex-direction: column; overflow: hidden; }

/*  header  */
header { display: flex; align-items: center; gap: 12px; padding: 10px 16px;
         background: #1a1a1a; border-bottom: 1px solid #2a2a2a; flex-shrink: 0; flex-wrap: wrap; }
header h1 { font-size: 1rem; font-weight: 700; color: #fff; margin-right: 4px; }
.hdr-group { display: flex; align-items: center; gap: 6px; }
.hdr-group label { font-size: 0.75rem; color: #888; }
select { background: #2a2a2a; color: #e0e0e0; border: 1px solid #3a3a3a;
         border-radius: 6px; padding: 3px 7px; font-size: 0.78rem; }
#stats-btn { margin-left: auto; background: #2a2a2a; color: #aaa; border: 1px solid #3a3a3a;
             border-radius: 6px; padding: 4px 12px; font-size: 0.78rem; cursor: pointer; }
#stats-btn:hover { background: #3a3a3a; color: #fff; }
#help-btn { background: #2a2a2a; color: #aaa; border: 1px solid #3a3a3a;
            border-radius: 6px; padding: 4px 12px; font-size: 0.78rem; cursor: pointer; }
#help-btn:hover { background: #3a3a3a; color: #fff; }
#vote-count { font-size: 0.75rem; color: #666; white-space: nowrap; }

/*  context bar  */
#context { text-align: center; padding: 6px; font-size: 0.75rem;
           color: #555; flex-shrink: 0; min-height: 24px; }
#context span { color: #999; }

/*  arena  */
#arena { display: flex; flex: 1; gap: 4px; padding: 4px; overflow: hidden; min-height: 0; }

.panel { flex: 1; display: flex; flex-direction: column; background: #141414;
         border-radius: 8px; overflow: hidden; border: 2px solid transparent;
         transition: border-color 0.15s; position: relative; }
.panel:hover { border-color: #3a6ea8; }
.panel.selected { border-color: #4a9eff; background: #0d1a2e; }

.img-wrap { flex: 1; display: flex; align-items: center; justify-content: center;
            overflow: hidden; position: relative; min-height: 0; cursor: pointer; }
.img-wrap canvas { max-width: 100%; max-height: 100%; object-fit: contain; display: block; }

.panel-label { position: absolute; top: 8px; left: 10px; font-size: 0.9rem;
               font-weight: 700; color: #fff; background: rgba(0,0,0,0.5);
               padding: 2px 8px; border-radius: 4px; pointer-events: none; }

/*  contrast panel  */
.cp { position: absolute; top: 8px; right: 8px; width: 210px;
      background: #1e1e1e; border: 1px solid #3a3a3a; border-radius: 8px;
      padding: 10px; z-index: 10; box-shadow: 0 4px 20px rgba(0,0,0,0.6); }
.cp-header { display: flex; justify-content: space-between; align-items: center;
             margin-bottom: 10px; font-size: 0.8rem; font-weight: 600; color: #ccc; }
.cp-header button { background: none; border: none; color: #888; font-size: 1rem;
                    cursor: pointer; line-height: 1; padding: 0 2px; }
.cp-header button:hover { color: #fff; }
.cp-row { display: flex; align-items: center; gap: 6px; margin-bottom: 6px;
          font-size: 0.72rem; color: #888; }
.cp-row label { width: 20px; text-align: right; flex-shrink: 0; }
.cp-row input[type=range] { flex: 1; accent-color: #4a9eff; }
.cp-row .val { width: 34px; text-align: right; font-size: 0.7rem;
               color: #aaa; font-variant-numeric: tabular-nums; }
.cp-presets { display: flex; gap: 4px; margin-top: 8px; }
.cp-presets button { flex: 1; background: #2a2a2a; color: #aaa; border: 1px solid #3a3a3a;
                     border-radius: 4px; padding: 3px 0; font-size: 0.68rem; cursor: pointer; }
.cp-presets button:hover { background: #3a3a3a; color: #fff; }
.cp-hint { font-size: 0.65rem; color: #555; margin-top: 6px; text-align: center; }

/*  buttons  */
#buttons { display: flex; gap: 8px; padding: 10px 16px; background: #1a1a1a;
           border-top: 1px solid #2a2a2a; flex-shrink: 0; justify-content: center; }
button.vote { padding: 9px 24px; border: none; border-radius: 8px; font-size: 0.88rem;
              font-weight: 600; cursor: pointer; transition: opacity 0.15s, transform 0.1s; }
button.vote:hover { opacity: 0.85; transform: translateY(-1px); }
button.vote:active { transform: translateY(0); }
#btn-a    { background: #4a9eff; color: #fff; }
#btn-b    { background: #4a9eff; color: #fff; }
#btn-tie  { background: #3a3a3a; color: #ccc; }
#btn-skip { background: #2a2a2a; color: #888; }
#btn-back { background: #2a2a2a; color: #888; border: 1px solid #3a3a3a; }
#btn-back:hover { background: #3a3a3a; color: #ccc; }

/*  stats modal  */
#stats-overlay { display: none; position: fixed; inset: 0; background: rgba(0,0,0,0.7);
                 z-index: 100; align-items: center; justify-content: center; }
#stats-overlay.open { display: flex; }
#stats-box { background: #1a1a1a; border: 1px solid #3a3a3a; border-radius: 12px;
             padding: 20px; width: 620px; max-height: 80vh; overflow-y: auto; }
#stats-box h2 { font-size: 1rem; margin-bottom: 14px; color: #fff; }
#stats-box h3 { font-size: 0.8rem; color: #aaa; margin: 14px 0 6px; }
.stats-table { width: 100%; border-collapse: collapse; font-size: 0.78rem; }
.stats-table th { text-align: left; color: #666; font-weight: 500;
                  padding: 4px 8px; border-bottom: 1px solid #2a2a2a; }
.stats-table td { padding: 4px 8px; color: #ccc; }
.stats-table tr:hover td { background: #222; }
.win-bar { display: inline-block; height: 6px; background: #4a9eff;
           border-radius: 3px; vertical-align: middle; margin-left: 4px; }
.stats-close { float: right; background: none; border: none; color: #888;
               font-size: 1.2rem; cursor: pointer; }
.stats-close:hover { color: #fff; }

/*  help modal  */
#help-overlay { display: none; position: fixed; inset: 0; background: rgba(0,0,0,0.7);
                z-index: 100; align-items: center; justify-content: center; }
#help-overlay.open { display: flex; }
#help-box { background: #1a1a1a; border: 1px solid #3a3a3a; border-radius: 12px;
            padding: 20px; width: 620px; max-height: 80vh; overflow-y: auto; }
#help-box h2 { font-size: 1rem; margin-bottom: 14px; color: #fff; }
#help-box h3 { font-size: 0.82rem; color: #aaa; margin: 14px 0 5px; }
#help-box p  { font-size: 0.78rem; color: #bbb; line-height: 1.6; margin-bottom: 6px; }
#help-box ul { padding-left: 16px; margin-bottom: 6px; }
#help-box li { font-size: 0.78rem; color: #bbb; line-height: 1.7; }
#help-box li strong { color: #ddd; }

/*  loading  */
#loading { position: fixed; inset: 0; background: #0f0f0f;
           display: flex; align-items: center; justify-content: center;
           font-size: 0.9rem; color: #555; z-index: 200; }
</style>
</head>
<body>

<div id="loading">Building index… this takes ~1–2 min on first run</div>

<!-- Help modal -->
<div id="help-overlay">
  <div id="help-box">
    <button class="stats-close" onclick="closeHelp()">×</button>
    <h2>Quick Guide</h2>
    <p>This is a blind A/B comparison tool for picking the best destripe parameters. You see the same brain slice processed two different ways (same tile, same z-depth, different sigma/threshold) and just pick which one looks better. The parameter labels are hidden so you're judging the image, not the config.</p>
    <h3>Buttons</h3>
    <ul>
      <li><strong>A is better / B is better</strong> : vote for that side. You can also click directly on the image.</li>
      <li><strong>Skip</strong> : if the slice is uninformative (both dark, both artifact-heavy), skip it without recording a vote.</li>
      <li><strong>Back</strong> : undo the last vote if you mis-clicked.</li>
      <li><strong>Stats</strong> : shows win/loss breakdown by sigma pair and threshold percentile.</li>
      <li><strong>Ctrl+click on each image</strong> : opens a contrast adjustment panel for that side (1-99%, 5-95%, or manual sliders). Each side is independent.</li>
    </ul>
    <h3>Filters (top bar)</h3>
    <ul>
      <li><strong>Sample</strong> : restrict to one brain if you want to focus.</li>
      <li><strong>Density</strong> : <em>high</em> shows tissue-dense slices (large file size = more signal), <em>low</em> shows background/edge tiles. Leave <em>both</em> for random across everything.</li>
    </ul>
    <h3>How comparisons work and what the stats mean</h3>
    <p>Each vote is one head-to-head matchup between two destripe configs on the same tile and z-slice. The same pair won't repeat, but any config can face multiple opponents over time.</p>
    <p>The stats track two things separately:</p>
    <ul>
      <li><strong>Tile leaders (main section)</strong> : for each tile that's been compared, we compute a net score per run (wins minus losses on that tile specifically). The run with the highest net score leads that tile. So if run A beat run B, but run C later beat run A on the same tile, A's net drops to 0 and C leads. The table shows how many tiles each sigma/threshold config is currently leading.</li>
      <li><strong>Full breakdown (collapsed)</strong> : aggregate win rates across all comparisons regardless of tile. Useful for a quick sanity check but less meaningful, since a config can pad its win rate by repeatedly facing weak opponents on easy tiles.</li>
    </ul>
    <p>The ★ in either table marks the current leader. The ranking shifts as more votes come in; a config that looked good early can get displaced once it faces stronger competition.</p>
  </div>
</div>

<!-- Stats modal -->
<div id="stats-overlay">
  <div id="stats-box">
    <button class="stats-close" onclick="closeStats()">×</button>
    <h2>Results so far</h2>
    <div id="stats-content">Loading…</div>
  </div>
</div>

<header>
  <h1>Destripe Arena</h1>
  <div class="hdr-group">
    <label>Sample</label>
    <select id="sample-sel"><option value="">(any)</option></select>
  </div>
  <div class="hdr-group">
    <label>Density</label>
    <select id="density-sel">
      <option value="">both</option>
      <option value="high">high (tissue)</option>
      <option value="low">low (background)</option>
    </select>
  </div>
  <button id="stats-btn" onclick="openStats()">Stats</button>
  <button id="help-btn" onclick="openHelp()">Help</button>
  <span id="vote-count">votes: 0</span>
</header>

<div id="context"></div>

<div id="arena">
  <!-- Panel A -->
  <div class="panel" id="panel-a">
    <div class="img-wrap" id="wrap-a">
      <canvas id="canvas-a"></canvas>
      <div class="panel-label">A</div>
      <!-- contrast panel -->
      <div class="cp" id="cp-a" style="display:none">
        <div class="cp-header">
          Contrast - A
          <button onclick="closeCP('a')">×</button>
        </div>
        <div class="cp-row">
          <label>Lo</label>
          <input type="range" id="lo-a" min="0" max="254" value="0"
                 oninput="onSlider('a')">
          <span class="val" id="lo-a-val">0</span>
        </div>
        <div class="cp-row">
          <label>Hi</label>
          <input type="range" id="hi-a" min="1" max="255" value="255"
                 oninput="onSlider('a')">
          <span class="val" id="hi-a-val">255</span>
        </div>
        <div class="cp-presets">
          <button onclick="pctContrast('a',1,99)">1-99%</button>
          <button onclick="pctContrast('a',5,95)">5-95%</button>
          <button onclick="resetContrast('a')">Reset</button>
        </div>
        <div class="cp-hint">Ctrl+click image to toggle</div>
      </div>
    </div>
  </div>

  <!-- Panel B -->
  <div class="panel" id="panel-b">
    <div class="img-wrap" id="wrap-b">
      <canvas id="canvas-b"></canvas>
      <div class="panel-label">B</div>
      <div class="cp" id="cp-b" style="display:none">
        <div class="cp-header">
          Contrast - B
          <button onclick="closeCP('b')">×</button>
        </div>
        <div class="cp-row">
          <label>Lo</label>
          <input type="range" id="lo-b" min="0" max="254" value="0"
                 oninput="onSlider('b')">
          <span class="val" id="lo-b-val">0</span>
        </div>
        <div class="cp-row">
          <label>Hi</label>
          <input type="range" id="hi-b" min="1" max="255" value="255"
                 oninput="onSlider('b')">
          <span class="val" id="hi-b-val">255</span>
        </div>
        <div class="cp-presets">
          <button onclick="pctContrast('b',1,99)">1-99%</button>
          <button onclick="pctContrast('b',5,95)">5-95%</button>
          <button onclick="resetContrast('b')">Reset</button>
        </div>
        <div class="cp-hint">Ctrl+click image to toggle</div>
      </div>
    </div>
  </div>
</div>

<div id="buttons">
  <button class="vote" id="btn-back"  onclick="undoVote()">← Back</button>
  <button class="vote" id="btn-a"     onclick="vote('A')"> A is better</button>
  <button class="vote" id="btn-b"     onclick="vote('B')">B is better </button>
  <button class="vote" id="btn-skip"  onclick="vote('skip')">Skip</button>
</div>

<script>
//  state 
let currentPair = null;
const origData  = {a: null, b: null};   // raw ImageData per side
let _prefetchImgs = [];                 // held to prevent GC; warms browser cache

//  filters 
const selSample  = () => document.getElementById('sample-sel').value  || null;
const selDensity = () => document.getElementById('density-sel').value || null;

//  canvas helpers          
function loadCanvas(side, url) {
  const img = new Image();
  img.onload = () => {
    const cv  = document.getElementById(`canvas-${side}`);
    const ctx = cv.getContext('2d');
    cv.width  = img.naturalWidth;
    cv.height = img.naturalHeight;
    ctx.drawImage(img, 0, 0);
    origData[side] = ctx.getImageData(0, 0, cv.width, cv.height);
    resetContrast(side);
  };
  img.src = url;
}

function applyContrast(side) {
  const src = origData[side];
  if (!src) return;
  const lo  = parseInt(document.getElementById(`lo-${side}`).value);
  const hi  = parseInt(document.getElementById(`hi-${side}`).value);
  const cv  = document.getElementById(`canvas-${side}`);
  const ctx = cv.getContext('2d');
  const dst = new ImageData(new Uint8ClampedArray(src.data), src.width, src.height);
  const scale = 255.0 / Math.max(hi - lo, 1);
  for (let i = 0; i < dst.data.length; i += 4) {
    dst.data[i]   = Math.min(255, Math.max(0, (src.data[i]   - lo) * scale));
    dst.data[i+1] = Math.min(255, Math.max(0, (src.data[i+1] - lo) * scale));
    dst.data[i+2] = Math.min(255, Math.max(0, (src.data[i+2] - lo) * scale));
  }
  ctx.putImageData(dst, 0, 0);
}

function onSlider(side) {
  document.getElementById(`lo-${side}-val`).textContent =
    document.getElementById(`lo-${side}`).value;
  document.getElementById(`hi-${side}-val`).textContent =
    document.getElementById(`hi-${side}`).value;
  applyContrast(side);
}

function resetContrast(side) {
  document.getElementById(`lo-${side}`).value = 0;
  document.getElementById(`hi-${side}`).value = 255;
  onSlider(side);
}

function autoContrast(side) {
  const src = origData[side];
  if (!src) return;
  let lo = 255, hi = 0;
  for (let i = 0; i < src.data.length; i += 4) {
    lo = Math.min(lo, src.data[i]);
    hi = Math.max(hi, src.data[i]);
  }
  document.getElementById(`lo-${side}`).value = lo;
  document.getElementById(`hi-${side}`).value = hi;
  onSlider(side);
}

function pctContrast(side, loPct, hiPct) {
  const src = origData[side];
  if (!src) return;
  const vals = [];
  for (let i = 0; i < src.data.length; i += 4) vals.push(src.data[i]);
  vals.sort((a, b) => a - b);
  const lo = vals[Math.floor(vals.length * loPct / 100)];
  const hi = vals[Math.floor(vals.length * hiPct / 100)];
  document.getElementById(`lo-${side}`).value = lo;
  document.getElementById(`hi-${side}`).value = hi;
  onSlider(side);
}

//  contrast panel toggle (Ctrl+click)    
function toggleCP(side) {
  const cp = document.getElementById(`cp-${side}`);
  cp.style.display = cp.style.display === 'none' ? 'block' : 'none';
}
function closeCP(side) {
  document.getElementById(`cp-${side}`).style.display = 'none';
}

['a', 'b'].forEach(side => {
  document.getElementById(`canvas-${side}`).addEventListener('click', e => {
    if (e.ctrlKey) { e.preventDefault(); toggleCP(side); }
    else            { vote(side === 'a' ? 'A' : 'B'); }
  });
});

//  pair display      
function imgUrl(path) {
  return '/api/image?path=' + encodeURIComponent(path);
}

function prefetchPair(pair) {
  _prefetchImgs = [pair.path_a, pair.path_b].map(p => {
    const img = new Image();
    img.src = imgUrl(p);
    return img;
  });
}

function applyPair(pair) {
  currentPair = pair;
  loadCanvas('a', imgUrl(pair.path_a));
  loadCanvas('b', imgUrl(pair.path_b));
  closeCP('a'); closeCP('b');
  document.getElementById('panel-a').classList.remove('selected');
  document.getElementById('panel-b').classList.remove('selected');
  document.getElementById('context').innerHTML =
    `<span>${pair.sample_id}</span> &nbsp;·&nbsp; ` +
    `tile (${pair.tile[0]}, ${pair.tile[1]}) &nbsp;·&nbsp; z: ${pair.z_name}`;
}

function updateVotes(n) {
  document.getElementById('vote-count').textContent = `votes: ${n}`;
}

//  voting 
async function vote(winner) {
  if (!currentPair) return;
  if (winner === 'A') document.getElementById('panel-a').classList.add('selected');
  if (winner === 'B') document.getElementById('panel-b').classList.add('selected');

  const r = await fetch('/api/vote', {
    method: 'POST',
    headers: {'Content-Type': 'application/json'},
    body: JSON.stringify({
      winner, pair: currentPair,
      sample: selSample(), density: selDensity()
    }),
  });
  const data = await r.json();
  updateVotes(data.votes);
  if (data.next_pair) {
    prefetchPair(data.next_pair);
    setTimeout(() => applyPair(data.next_pair), winner === 'skip' ? 0 : 280);
  }
}

async function undoVote() {
  const r = await fetch('/api/undo', { method: 'POST' });
  if (!r.ok) { alert('Nothing to undo.'); return; }
  const data = await r.json();
  updateVotes(data.votes);
  applyPair(data.prev_pair);
}

//  help modal 
function openHelp()  { document.getElementById('help-overlay').classList.add('open'); }
function closeHelp() { document.getElementById('help-overlay').classList.remove('open'); }
document.getElementById('help-overlay').addEventListener('click', e => {
  if (e.target === document.getElementById('help-overlay')) closeHelp();
});

//  stats modal 
async function openStats() {
  document.getElementById('stats-overlay').classList.add('open');
  const r    = await fetch('/api/stats-detail');
  const data = await r.json();
  renderStats(data);
}
function closeStats() {
  document.getElementById('stats-overlay').classList.remove('open');
}
document.getElementById('stats-overlay').addEventListener('click', e => {
  if (e.target === document.getElementById('stats-overlay')) closeStats();
});

function renderStats(d) {
  if (d.total_votes === 0) {
    document.getElementById('stats-content').innerHTML =
      '<p style="color:#666;font-size:.85rem">No votes yet.</p>';
    return;
  }

  function table(rows, keyLabel) {
    if (!rows.length) return '<p style="color:#555;font-size:.8rem">No data.</p>';
    const candidates = rows.filter(r => r.wins > r.losses);
    const beaten     = rows.filter(r => r.wins <= r.losses);
    function row(r, i, isBeaten) {
      const prefix = (!isBeaten && i === 0) ? '★ ' : '';
      const style  = isBeaten ? 'opacity:0.4' : (i === 0 ? 'color:#ffd700' : '');
      return `<tr style="${style}">
        <td>${prefix}${r.key}</td>
        <td>${r.wins}</td><td>${r.losses}</td><td>${r.total}</td>
        <td>${r.win_rate}%
          <span class="win-bar" style="width:${Math.round(r.win_rate)}px;background:${isBeaten?'#555':'#4a9eff'}"></span>
        </td>
      </tr>`;
    }
    return `<table class="stats-table">
      <tr><th>${keyLabel}</th><th>W</th><th>L</th><th>Total</th><th>Win %</th></tr>
      ${candidates.map((r,i) => row(r,i,false)).join('')}
      ${beaten.length ? `<tr><td colspan="5" style="color:#444;font-size:.75rem;padding:4px 6px"> beaten </td></tr>` : ''}
      ${beaten.map((r,i) => row(r,i,true)).join('')}
    </table>`;
  }

  const tc = d.tile_champions || {};
  function tileTable(rows, keyLabel, totalTiles) {
    if (!rows || !rows.length) return '<p style="color:#555;font-size:.8rem">No clear tile leaders yet.</p>';
    return `<table class="stats-table">
      <tr><th>${keyLabel}</th><th>Tiles leading</th><th>Share</th></tr>
      ${rows.map((r,i) => `<tr style="${i===0?'color:#ffd700':''}">
        <td>${i===0?'★ ':''}${r.key}</td>
        <td>${r.tiles} / ${totalTiles}</td>
        <td>${r.pct}%<span class="win-bar" style="width:${Math.round(r.pct)}px"></span></td>
      </tr>`).join('')}
    </table>`;
  }

  document.getElementById('stats-content').innerHTML = `
    <p style="color:#888;font-size:.8rem;margin-bottom:4px">
      Total votes: <strong style="color:#fff">${d.total_votes}</strong>
      &nbsp;·&nbsp; tiles compared: <strong style="color:#fff">${tc.total_tiles||0}</strong>
    </p>
    <h3>Tile leaders (by sigma)</h3>
    <p style="color:#555;font-size:.75rem;margin:-6px 0 6px">per tile: the run with highest net score (wins-losses) is the current champion</p>
    ${tileTable(tc.by_sigma, 'Sigma', tc.total_tiles)}
    <h3>Tile leaders (by threshold)</h3>
    ${tileTable(tc.by_threshold, 'Threshold', tc.total_tiles)}
    <details style="margin-top:12px">
      <summary style="color:#555;font-size:.8rem;cursor:pointer">Full win-rate breakdown</summary>
      <h3>By sigma (fg / bg)</h3>
      ${table(d.by_sigma, 'Sigma')}
      <h3>By threshold percentile</h3>
      ${table(d.by_threshold, 'Threshold')}
    </details>
  `;
}

//  init  
async function loadPair() {
  const url = '/api/pair'
    + '?sample='  + encodeURIComponent(selSample()  || '')
    + '&density=' + encodeURIComponent(selDensity() || '');
  const r = await fetch(url);
  if (!r.ok) { alert('No pairs available for this filter.'); return; }
  applyPair(await r.json());
}

async function init() {
  const r    = await fetch('/api/stats');
  const data = await r.json();
  updateVotes(data.votes);

  const sel = document.getElementById('sample-sel');
  data.samples.forEach(s => {
    const opt = document.createElement('option');
    opt.value = s; opt.textContent = s;
    sel.appendChild(opt);
  });

  sel.addEventListener('change', loadPair);
  document.getElementById('density-sel').addEventListener('change', loadPair);

  await loadPair();
  document.getElementById('loading').style.display = 'none';
}

init();
</script>
</body>
</html>"""


if __name__ == '__main__':
    app.run(host='0.0.0.0', port=5000, debug=False, threaded=True)
