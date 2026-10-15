"""Step 7  attention heatmaps.

Two maps per patient, both drawn from work/<experiment>/scores/<patient>.npz, both on the tile grid
the patient's own tiles define:

  score       every tile colored by its single-tile score s_i, blue for non-proliferative and red
              for proliferative, white where the tile argues for neither. This is the map the
              reports show.
  attention   every tile colored by the rank of its attention weight a_i among that patient's
              tiles, pale where the head looked least and dark where it looked most.

The two answer different questions. The score map says which way a tile argues; the attention map
says how much the head let it count. Read the second one with the measurement in mind: over our
cohort the tiles CONCH called tumor drew 42.9 % of the attention against a tissue share of 37.1 %,
so the bright regions are only slightly more often tumor than the slide at large. A bright region
is where the head looked, not a region the model has identified as anything.

If the slide is still in wsi/<experiment>/, the map is laid over a thumbnail of it and a plain
image of the slide is written next to it. If it is not, the map is drawn on white, which is what
happens when the tiles were brought from somewhere else.

    python step7_maps.py --root PROJECT [-e EXPERIMENT] [--patients a,b] [--px-per-tile 6]

Writes results/<experiment>/maps/<patient>_score.png and <patient>_attention.png.
"""
import os, sys, glob, argparse
import numpy as np
sys.path.insert(0, os.path.dirname(__file__))
from common import layout, add_project_args, experiments, TILE_PX, SLIDE_EXT


def ramp(stops, t):
    """Linear interpolation through a list of (position, (r, g, b)) stops, t in 0..1."""
    t = np.clip(t, 0, 1)
    pos = np.array([p for p, _ in stops], float)
    col = np.array([c for _, c in stops], float)
    out = np.empty(t.shape + (3,), float)
    for k in range(3):
        out[..., k] = np.interp(t, pos, col[:, k])
    return out


SCORE_COLORS = [(0.0, (0.05, 0.19, 0.49)), (0.25, (0.42, 0.62, 0.86)), (0.5, (1.0, 1.0, 1.0)),
                (0.75, (0.94, 0.54, 0.38)), (1.0, (0.60, 0.05, 0.08))]
ATTN_COLORS  = [(0.0, (1.0, 0.98, 0.94)), (0.5, (0.99, 0.68, 0.38)), (1.0, (0.50, 0.15, 0.02))]


def slide_path(L, key):
    for f in glob.glob(os.path.join(L['wsi'], key + '.*')):
        if f.lower().endswith(SLIDE_EXT): return f
    return None


def thumbnail(path, nx, ny, x0, y0, px):
    """The slide itself, cropped to the tile grid and scaled to px pixels per tile."""
    import openslide
    s = openslide.OpenSlide(path)
    w, h = nx * TILE_PX, ny * TILE_PX
    lvl = s.get_best_level_for_downsample(max(1.0, TILE_PX / px))
    d = s.level_downsamples[lvl]
    reg = s.read_region((x0, y0), lvl, (max(1, int(w / d)), max(1, int(h / d)))).convert('RGB')
    s.close()
    return np.asarray(reg.resize((nx * px, ny * px)), np.float32) / 255.0


def draw(values, colors, coords, px, base, alpha):
    """Paint one value per tile onto base (h, w, 3) in 0..1 and return the result."""
    x0, y0 = coords[:, 0].min(), coords[:, 1].min()
    ix, iy = (coords[:, 0] - x0) // TILE_PX, (coords[:, 1] - y0) // TILE_PX
    img = base.copy()
    col = ramp(colors, values)
    for i in range(len(values)):
        a, b = iy[i] * px, ix[i] * px
        img[a:a + px, b:b + px] = (1 - alpha) * img[a:a + px, b:b + px] + alpha * col[i]
    return img


def figure(img, title, sub, colors, ticks, out, bar_label):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from matplotlib.colors import LinearSegmentedColormap
    cm = LinearSegmentedColormap.from_list('x', [(p, c) for p, c in colors])
    h, w = img.shape[:2]
    fig, ax = plt.subplots(figsize=(min(14, max(5, w / 110)), min(14, max(4, h / 110)) + 1.1), dpi=150)
    ax.imshow(img); ax.set_axis_off()
    ax.set_title(title + '\n' + sub, fontsize=10, linespacing=1.5)
    cb = fig.colorbar(plt.cm.ScalarMappable(cmap=cm), ax=ax, orientation='horizontal',
                      fraction=0.045, pad=0.02)
    cb.set_ticks([0, 0.5, 1]); cb.set_ticklabels(ticks)
    cb.set_label(bar_label, fontsize=8); cb.ax.tick_params(labelsize=8)
    fig.savefig(out, bbox_inches='tight', facecolor='white'); plt.close(fig)


def one_patient(L, f, px, rng_score, alpha, want_slide):
    key = os.path.splitext(os.path.basename(f))[0]
    z = np.load(f, allow_pickle=True)
    coords, a, s = z['coords'], z['a'], z['s']
    if coords.ndim != 2 or len(coords) != len(a):
        print(f'  {key}: coordinates and scores do not match, skipped'); return
    x0, y0 = int(coords[:, 0].min()), int(coords[:, 1].min())
    nx = int((coords[:, 0].max() - x0) // TILE_PX) + 1
    ny = int((coords[:, 1].max() - y0) // TILE_PX) + 1
    if nx * px > 12000 or ny * px > 12000:
        px = max(1, min(12000 // max(nx, 1), 12000 // max(ny, 1)))
    base = np.ones((ny * px, nx * px, 3), np.float32)
    path = slide_path(L, key) if want_slide else None
    if path:
        try:
            base = thumbnail(path, nx, ny, x0, y0, px)
        except Exception as e:
            print(f'  {key}: could not read {os.path.basename(path)} ({e}), drawing on white')
            path = None
    score = float(z['patient_score']) if 'patient_score' in z.files else float((a * s).sum())
    p = 1 / (1 + np.exp(-score))
    head = f'{key}   {len(a)} tiles   head p(proliferative) = {p:.2f}'

    draw_score = draw(0.5 + np.clip(s, -rng_score, rng_score) / (2 * rng_score),
                      SCORE_COLORS, coords, px, base, alpha)
    figure(draw_score, head,
           f'color: single-tile score, the head run on one tile at a time',
           SCORE_COLORS, [f'-{rng_score:g}', '0', f'+{rng_score:g}'],
           os.path.join(L['maps'], key + '_score.png'),
           'argues non-proliferative        argues proliferative')

    rank = np.empty(len(a), float)
    rank[np.argsort(a)] = np.linspace(0, 1, len(a))
    top = np.argsort(a)[-max(1, len(a) // 10):]
    draw_attn = draw(rank, ATTN_COLORS, coords, px, base, alpha)
    figure(draw_attn, head,
           f'color: rank of the attention weight; the heaviest tenth of the tiles carries '
           f'{100 * a[top].sum():.0f} % of the weight',
           ATTN_COLORS, ['least', 'middle', 'most'],
           os.path.join(L['maps'], key + '_attention.png'),
           'how much the head let the tile count, not what it found there')
    print(f'  {key}: {len(a)} tiles, {nx} x {ny} grid at {px} px'
          f'{" on the slide" if path else " on white"}', flush=True)


def main():
    ap = argparse.ArgumentParser()
    add_project_args(ap)
    ap.add_argument('--patients', default='', help='comma separated; default every scored patient')
    ap.add_argument('--px-per-tile', type=int, default=6)
    ap.add_argument('--score-range', type=float, default=8.0,
                    help='single-tile score at which the color saturates')
    ap.add_argument('--alpha', type=float, default=0.75, help='opacity of the overlay')
    ap.add_argument('--no-slide', action='store_true', help='draw on white even when the slide is there')
    a = ap.parse_args()
    for exp in experiments(a.root, a.experiment):
        L = layout(a.root, exp); os.makedirs(L['maps'], exist_ok=True)
        print(f'experiment {exp}')
        files = sorted(glob.glob(os.path.join(L['scores'], '*.npz')))
        if a.patients:
            want = {p.strip() for p in a.patients.split(',')}
            files = [f for f in files if os.path.splitext(os.path.basename(f))[0] in want]
        if not files:
            print(f'  nothing scored in {L["scores"]}, run step5 first'); continue
        for f in files:
            one_patient(L, f, a.px_per_tile, a.score_range, a.alpha, not a.no_slide)
        print(f'   written to {L["maps"]}')
    print('STEP 7 DONE')


if __name__ == '__main__':
    main()
