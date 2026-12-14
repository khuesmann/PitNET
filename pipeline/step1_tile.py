"""Step 1  slides -> tiles.

Reads every slide in wsi/<experiment>/, cuts it into TILE_PX squares at level 0, keeps the ones
that pass the fixed tissue rule, and writes them as PNG under tiles/<experiment>/<patient>/.

This step is optional. If you already have tiles, put them in tiles/<experiment>/<patient>/ named
{x}_{y}.png and start at step 2.

The grid and the filter run together: a tile is cut, tested, and only then written, so the blank
glass around the section never reaches the disk. The rule in common.is_tissue keeps a tile when at
least TISSUE_FRAC of its pixels are coloured enough (HSV saturation above SAT_MIN) and dark enough
(below VAL_MAX), and when the tile as a whole is not flat. On H&E that keeps the pink and purple
squares and drops white glass, air bubbles and the faint halo at the edge of the section.

Before that, a coarse pre-screen skips the glass without decoding it. The smallest pyramid level of the
slide is checked with a looser form of the same pixel rule, the mask is widened by a margin, and only
grid squares that touch it are read at full resolution and tested with is_tissue. The pre-screen can
skip squares but never admit one, so the kept tiles are those of a full pass (verified on our slides).
--no-prescreen reads every square at full resolution. With --keep-rejected, squares skipped by the
pre-screen are not written, only those that is_tissue rejected.

Tiles cover 64 um of tissue, 256 px at 0.25 um per pixel. A slide scanned at another resolution
(read from its metadata, or --mpp) is cut into squares of the same physical size and each one is
scaled to 256 px, so every later step sees the same magnification. A slide that reports no
resolution is taken to be 0.25 um per pixel, with a warning.

--all-slides tiles every slide in wsi/<experiment>/ whether or not the label sheet lists it. That
is what a set of new slides to be scored needs, since they come without labels.

Pass --keep-rejected to write the discarded tiles to tiles/<experiment>/<patient>/rejected/ as well; that is
worth doing once on two or three slides to see what the thresholds do to your own staining.
Resumable: a slide whose folder already holds a done.json is skipped.

    python step1_tile.py --root PROJECT [-e EXPERIMENT] [--workers 4] [--keep-rejected] [--all-slides] [--mpp 0.25]
"""
import os, sys, json, glob, argparse
import numpy as np
from PIL import Image
sys.path.insert(0, os.path.dirname(__file__))
from common import layout, read_labels, is_tissue, add_project_args, experiments, TILE_PX, SLIDE_EXT, SAT_MIN, VAL_MAX

PNG_LEVEL = 3   # writing time grows fast beyond this and the files barely shrink


# Pre-screen. Most of a slide is glass, and decoding it at full resolution is what makes tiling slow.
# The smallest pyramid level (a few megapixels) is checked first with a looser version of the pixel
# rule of common.is_tissue, the mask is widened by a margin, and only grid squares that touch it are
# read at full resolution. Those squares still go through the unchanged is_tissue, so the pre-screen
# can only skip squares, never admit one. The looser thresholds and the margin keep it from skipping
# a square the full rule would keep (checked against --no-prescreen on our slides: identical tiles).
PRE_MAX_DOWN = 64      # use the coarsest level that is at most this much smaller than level 0
PRE_SAT = SAT_MIN / 2  # looser than SAT_MIN, a coarse pixel mixes tissue with glass
PRE_VAL = VAL_MAX + 10 # looser than VAL_MAX for the same reason
PRE_MARGIN = 2         # coarse pixels added on every side of the mask


def tissue_nearby(s, step):
    """A function (x, y) -> bool: may the level-0 square at x, y of size step hold tissue?"""
    lv = max([i for i, d in enumerate(s.level_downsamples) if d <= PRE_MAX_DOWN] or [0])
    ds = float(s.level_downsamples[lv])
    if lv == 0 or step / ds < 1: return None            # no useful coarse level, read everything
    w, h = s.level_dimensions[lv]
    a = np.asarray(s.read_region((0, 0), lv, (w, h)).convert('RGB'), dtype=np.float32)
    mx, mn = a.max(2), a.min(2)
    sat = np.where(mx > 0, (mx - mn) / np.maximum(mx, 1e-6), 0.0)
    m = (sat > PRE_SAT) & (mx < PRE_VAL)
    r = PRE_MARGIN                                      # widen by r coarse pixels (box dilation)
    p = np.pad(m, r)
    d = np.zeros_like(m)
    for dy in range(2 * r + 1):
        for dx in range(2 * r + 1):
            d |= p[dy:dy + h, dx:dx + w]
    c = np.pad(np.cumsum(np.cumsum(d, 0), 1), ((1, 0), (1, 0)))   # summed-area table
    def near(x, y):
        x0, y0 = int(x / ds), int(y / ds)
        x1, y1 = min(w, int(np.ceil((x + step) / ds))), min(h, int(np.ceil((y + step) / ds)))
        if x1 <= x0 or y1 <= y0: return True
        return c[y1, x1] - c[y0, x1] - c[y1, x0] + c[y0, x0] > 0
    return near


def tile_one(path, out_dir, keep_rejected=False, mpp=None, no_prescreen=False):
    import openslide
    from mean_common import slide_mpp, nominal, TILE_MPP
    os.makedirs(out_dir, exist_ok=True)
    rej = os.path.join(out_dir, 'rejected')
    if keep_rejected: os.makedirs(rej, exist_ok=True)
    s = openslide.OpenSlide(path)
    W, H = s.dimensions
    try:
        res = slide_mpp(s, mpp)
    except SystemExit:
        res = TILE_MPP
        print(f'  {os.path.basename(path)}: no resolution in the metadata, taken as {TILE_MPP} um/px', flush=True)
    step = TILE_PX if nominal(res) == TILE_MPP else int(round(TILE_PX * TILE_MPP / res))
    kept = 0; total = 0; read = 0
    near = None if no_prescreen else tissue_nearby(s, step)
    for y in range(0, H - step + 1, step):
        for x in range(0, W - step + 1, step):
            total += 1
            if near is not None and not near(x, y): continue
            read += 1
            im = s.read_region((x, y), 0, (step, step)).convert('RGB')
            if step != TILE_PX: im = im.resize((TILE_PX, TILE_PX), Image.BILINEAR)
            if is_tissue(im):
                im.save(os.path.join(out_dir, f'{x}_{y}.png'), compress_level=PNG_LEVEL); kept += 1
            elif keep_rejected:
                im.save(os.path.join(rej, f'{x}_{y}.png'), compress_level=PNG_LEVEL)
    s.close()
    meta = dict(slide=os.path.basename(path), width=W, height=H, mpp=res,
                tile_px=TILE_PX, tile_px_level0=step, tiles_examined=total, tiles_read=read, tiles_kept=kept,
                prescreen=not no_prescreen)
    json.dump(meta, open(os.path.join(out_dir, 'done.json'), 'w'), indent=1)
    return meta


def main():
    ap = argparse.ArgumentParser()
    add_project_args(ap)
    ap.add_argument('--workers', type=int, default=1,
                    help='slides tiled at the same time; each one needs a core and about 300 MB')
    ap.add_argument('--keep-rejected', action='store_true',
                    help='also write the discarded tiles, to check the rule on your own stain')
    ap.add_argument('--all-slides', action='store_true',
                    help='tile every slide, also those without a row in the label sheet (new slides to score)')
    ap.add_argument('--no-prescreen', action='store_true',
                    help='read every grid square at full resolution, without the coarse tissue check (slower, same tiles)')
    ap.add_argument('--mpp', type=float, default=None,
                    help='micrometres per level-0 pixel, when the slide metadata lacks or misstates it')
    a = ap.parse_args()
    for exp in experiments(a.root, a.experiment):
        run(a, layout(a.root, exp))
    print('STEP 1 DONE')


def run(a, L):
    print(f'experiment {L["experiment"]}')
    labels = None if a.all_slides else read_labels(L)
    slides = sorted(f for f in glob.glob(os.path.join(L['wsi'], '*'))
                    if f.lower().endswith(SLIDE_EXT))
    if not slides:
        print(f'  no slides in {L["wsi"]}, nothing to cut'); return
    todo = []
    for p in slides:
        key = os.path.splitext(os.path.basename(p))[0]
        if labels is not None and key not in labels:
            print(f'  skip {key}: not in the label sheet'); continue
        out = os.path.join(L['tiles'], key)
        if os.path.exists(os.path.join(out, 'done.json')):
            print(f'  {key}: already tiled'); continue
        todo.append((p, out, key))
    if a.workers > 1 and len(todo) > 1:
        from concurrent.futures import ProcessPoolExecutor
        with ProcessPoolExecutor(a.workers) as ex:
            futures = {ex.submit(tile_one, p, out, a.keep_rejected, a.mpp, a.no_prescreen): key for p, out, key in todo}
            for fut in futures:
                m = fut.result()
                print(f'  {futures[fut]}: kept {m["tiles_kept"]} of {m["tiles_examined"]} tiles', flush=True)
    else:
        for p, out, key in todo:
            m = tile_one(p, out, a.keep_rejected, a.mpp, a.no_prescreen)
            print(f'  {key}: kept {m["tiles_kept"]} of {m["tiles_examined"]} tiles', flush=True)


if __name__ == '__main__':
    main()
