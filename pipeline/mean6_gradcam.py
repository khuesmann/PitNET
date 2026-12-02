"""Step m6  Grad-CAM for the mean-embedding model: which parts of a tile drive its share of the decision.

The model is linear on the mean embedding, so a patient's score splits exactly into one share per
averaged tile:

    score = b + mean over the averaged tiles of t_i,   t_i = v . (x_i - mu),   v = coef / scale

where x_i is the tile's UNI2 embedding, mu and scale the standardisation and coef the logistic
regression weights of the saved model. t_i > 0 pushes toward the positive class. These shares need
no gradient and are written for every averaged tile.

For the tiles with the largest shares in each direction the step goes one level deeper. UNI2 and
the logistic regression form one chain from the pixels to t_i, so Grad-CAM can follow the gradient
of t_i (taken in its own direction) back to the last block of UNI2, whose 16 x 16 patch tokens
cover the 224 px window. The map is ReLU(sum_k alpha_k A_k) with alpha_k the mean gradient of
channel k over the patches. The window is re-cut from the slide exactly as in step m2, so the
tile sits in its centre with its surroundings, which UNI2 also sees.

--check adds a deletion test per tile: the top tenth of the patches by the map, and a random tenth,
are covered with the window's mean colour and t is recomputed. If the map is informative, covering
its top patches moves t more than covering random ones.

How to read the maps: a tile is a small part of a decision that averages hundreds of tiles, and in
our cohort the top tenth of the patches carried about a sixth of a tile's share, with the map
resting as much on the surroundings as on the tile. The maps show what the model responds to, not
what the tissue is.

Patients of the training experiment were seen by the final model during training. Their maps
explain that model, they are not held-out results.

    python mean6_gradcam.py --root PROJECT -e EXPERIMENT --trained-on TRAINING_EXPERIMENT
           [--patients a,b] [--top 3] [--check] [--weights UNI2.bin] [--device cuda]

Writes results/<experiment>/gradcam/<patient>.png, <patient>_shares.csv (every averaged tile) and
gradcam_tiles.csv (the explained tiles, with the deletion test when --check is given).
"""
import os, sys, csv, glob, pickle, argparse
import numpy as np
sys.path.insert(0, os.path.dirname(__file__))
from common import layout, add_project_args, experiments
from mean_common import mean_layout, tumor_mask, EMB_PX
from mean2_embed import find_slide, geometry

GRID, PATCH, FRAC = 16, 14, 0.10


def linear_parts(m):
    """(v, mu, b): the saved pipeline as score = b + v . (x - mu)."""
    pipe = m['pipeline']
    sc, lr = pipe.steps[0][1], pipe.steps[-1][1]
    v = lr.coef_[0] / sc.scale_
    return v, sc.mean_, float(lr.intercept_[0])


def main():
    import torch, openslide
    from PIL import Image
    import matplotlib; matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from matplotlib.patches import Rectangle
    from step2_embed import build_encoder
    from mean_common import hf_setup, check_access
    ap = argparse.ArgumentParser()
    add_project_args(ap)
    ap.add_argument('--trained-on', default=None, help='the experiment whose step m4 model to explain')
    ap.add_argument('--model', default=None, help='path to a model.pkl, instead of --trained-on')
    ap.add_argument('--patients', default=None, help='comma-separated patient keys (default: all)')
    ap.add_argument('--top', type=int, default=3, help='tiles explained per direction and patient')
    ap.add_argument('--check', action='store_true', help='deletion test: top tenth vs random tenth of patches')
    ap.add_argument('--device', default='cuda')
    ap.add_argument('--weights', default=None, help='a local copy of the UNI2-h weights')
    ap.add_argument('--hf-token', default=None)
    a = ap.parse_args()
    if bool(a.trained_on) == bool(a.model): raise SystemExit('give exactly one of --trained-on and --model')
    path = a.model or os.path.join(mean_layout(layout(a.root, a.trained_on))['model'], 'model.pkl')
    if not os.path.exists(path): raise SystemExit(f'no model at {path}; run mean4_train.py first')
    m = pickle.load(open(path, 'rb')); meta = m['meta']
    v_np, mu_np, b = linear_parts(m)
    hf_setup(a.hf_token)
    if not a.weights: check_access(['uni2'])
    dev = a.device if torch.cuda.is_available() else 'cpu'
    enc, spec = build_encoder(dev, a.weights)
    enc = enc.float()                                   # gradients in full precision
    for p in enc.parameters(): p.requires_grad_(False)
    store = {}
    enc.blocks[-1].norm1.register_forward_hook(lambda mod, i, o: store.__setitem__('A', o))
    npre = enc.num_prefix_tokens                        # class token + 8 register tokens
    MEAN = torch.tensor(spec['mean']).view(3, 1, 1); STD = torch.tensor(spec['std']).view(3, 1, 1)
    v = torch.tensor(v_np, dtype=torch.float32, device=dev); mu = torch.tensor(mu_np, dtype=torch.float32, device=dev)
    to_t = lambda arr: (torch.from_numpy(arr).permute(2, 0, 1) - MEAN) / STD
    share = lambda xb: (enc(xb.to(dev)) - mu) @ v
    rng = np.random.default_rng(0)
    if a.trained_on: print(f'note: maps for experiment {a.trained_on} explain a model trained on those patients')

    for exp in experiments(a.root, a.experiment):
        L = layout(a.root, exp); M = mean_layout(L); out = os.path.join(L['out'], 'gradcam'); os.makedirs(out, exist_ok=True)
        keys = sorted(os.path.basename(f)[:-4] for f in glob.glob(os.path.join(M['emb'], '*.npz')))
        if a.patients: keys = [k for k in keys if k in set(a.patients.split(','))]
        rows = []
        print(f'experiment {exp}: {len(keys)} patients')
        for key in keys:
            e = np.load(os.path.join(M['emb'], key + '.npz'), allow_pickle=True)
            tiles, tum, _ = tumor_mask(M['zs'], key, meta['labellers'], meta['tumor_classes'], meta['min_votes'])
            if not np.array_equal(tiles, e['tiles']): raise SystemExit(f'{key}: embeddings and labels cover different tiles')
            avg = tum if tum.sum() >= meta['min_tumor_tiles'] else np.ones_like(tum)
            t_all = (e['emb'].astype(np.float64) - mu_np) @ v_np
            score = b + t_all[avg].mean()
            idx = np.where(avg)[0]
            with open(os.path.join(out, f'{key}_shares.csv'), 'w', newline='') as h:
                w = csv.writer(h); w.writerow(['tile', 'x', 'y', 'share'])
                for i in idx: w.writerow([e['tiles'][i], *e['coords'][i], f'{t_all[i]:.4f}'])
            order = idx[np.argsort(t_all[idx])]
            pick = [(i, 'toward') for i in order[::-1][:a.top]] + [(i, 'away') for i in order[:a.top]]
            slide_file = find_slide(L, key)
            if slide_file is None: print(f'  {key}: no slide, shares only'); continue
            sl = openslide.OpenSlide(slide_file)
            tile0, win, _ = geometry(os.path.join(L['tiles'], key), sl, None)
            off = (win - tile0) // 2
            panels = []
            for i, direction in pick:
                x0, y0 = e['coords'][i]
                im = sl.read_region((int(x0) - off, int(y0) - off), 0, (win, win))
                im = Image.alpha_composite(Image.new('RGBA', im.size, (255, 255, 255, 255)), im)
                rgb = np.asarray(im.convert('RGB').resize((EMB_PX, EMB_PX), Image.BILINEAR), np.float32) / 255.
                xin = to_t(rgb)[None].to(dev).requires_grad_(True)
                t = share(xin)[0]
                sign = 1.0 if float(t.detach()) >= 0 else -1.0
                A = store['A']; A.retain_grad(); (sign * t).backward()
                cam = torch.relu((A[0, npre:].detach() * A.grad[0, npre:].mean(0)).sum(1)).cpu().numpy()
                t = t.detach()
                row = dict(experiment=exp, patient=key, tile=e["tiles"][i], direction=direction,
                           share_stored=round(float(t_all[i]), 4), share_recut=round(float(t), 4),
                           patient_score=round(float(score), 4), averaged_tiles=int(avg.sum()))
                if a.check:
                    k = int(round(FRAC * GRID * GRID)); fill = rgb.reshape(-1, 3).mean(0); cov = []
                    for sel in (np.argsort(cam)[::-1][:k], rng.choice(GRID * GRID, k, replace=False)):
                        r = rgb.copy()
                        for p_ in sel:
                            q, c = divmod(int(p_), GRID); r[q*PATCH:(q+1)*PATCH, c*PATCH:(c+1)*PATCH] = fill
                        cov.append(to_t(r))
                    with torch.no_grad(): tc = share(torch.stack(cov)).cpu().numpy()
                    row.update(drop_top10=round(sign * (float(t) - tc[0]), 4), drop_random10=round(sign * (float(t) - tc[1]), 4))
                rows.append(row); panels.append((rgb, cam, float(t), direction))
            sl.close()
            n = len(panels); frame = (EMB_PX * off / win, EMB_PX * tile0 / win)
            fig, ax = plt.subplots(2, n, figsize=(1.6 * n, 3.5)); ax = np.atleast_2d(ax).reshape(2, n)
            for j, (rgb, cam, t, d) in enumerate(panels):
                c = cam.reshape(GRID, GRID); c = c / c.max() if c.max() > 0 else c
                up = np.asarray(Image.fromarray((c * 255).astype(np.uint8)).resize((EMB_PX, EMB_PX), Image.BILINEAR), np.float32) / 255.
                over = 0.45 * rgb.mean(2, keepdims=True).repeat(3, 2) + 0.55 * plt.get_cmap('viridis')(up)[..., :3]
                for r_, img in enumerate((rgb, over)):
                    ax[r_, j].imshow(img); ax[r_, j].set_xticks([]); ax[r_, j].set_yticks([])
                    ax[r_, j].add_patch(Rectangle((frame[0], frame[0]), frame[1], frame[1], fill=False, ec='white', lw=0.8, ls='--'))
                ax[0, j].set_title(f'{d}, t = {t:+.1f}', fontsize=7)
            ax[0, 0].set_ylabel('tile', fontsize=7); ax[1, 0].set_ylabel('Grad-CAM', fontsize=7)
            fig.suptitle(f'{key}: score {score:+.2f}, {int(avg.sum())} averaged tiles', fontsize=8)
            fig.tight_layout(pad=0.3)
            H = fig.get_figheight(); fig.subplots_adjust(bottom=0.85 / H)
            cax = fig.add_axes([0.2, 0.45 / H, 0.6, 0.09 / H])
            cb = fig.colorbar(plt.cm.ScalarMappable(cmap='viridis', norm=plt.Normalize(0, 1)), cax=cax,
                              orientation='horizontal', ticks=[0, 0.5, 1])
            cb.ax.tick_params(labelsize=6)
            cb.set_label('Grad-CAM, scaled to the maximum of each tile (0 none, 1 strongest)', fontsize=7)
            fig.savefig(os.path.join(out, f'{key}.png'), dpi=200); plt.close(fig)
            print(f'  {key}: score {score:+.3f}, {len(panels)} tiles explained', flush=True)
        if rows:
            with open(os.path.join(out, 'gradcam_tiles.csv'), 'w', newline='') as h:
                w = csv.DictWriter(h, fieldnames=list(rows[-1])); w.writeheader(); w.writerows(rows)
            if a.check:
                d = np.array([[r['drop_top10'], r['drop_random10']] for r in rows])
                print(f'  deletion test over {len(d)} tiles: median drop {np.median(d[:, 0]):.2f} (top tenth) vs '
                      f'{np.median(d[:, 1]):.2f} (random tenth), larger in {int((d[:, 0] > d[:, 1]).sum())}')
    print('STEP M6 DONE')


if __name__ == '__main__':
    main()
