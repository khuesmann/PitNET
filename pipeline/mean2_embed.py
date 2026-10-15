"""Step m2  tiles -> UNI2 embeddings at 0.50 um per pixel.

The mean model does not embed the 256 px tile itself. For every tile from step 1 it reads a window
twice as wide around the tile's centre from the slide (448 px at 0.25 um/px, 112 um of tissue)
and scales it to 224 px, so UNI2 sees the tile with its surroundings at 0.50 um/px. The tile
list and the tile order stay those of step 1, so the labels of step m3 line up with these rows.

One .npz per patient under work/<experiment>/emb050/ with the tile names, their level-0
coordinates and a float16 matrix of 1536-D embeddings. The encoder is never trained.

Needs the slides in wsi/<experiment>/, since the window reaches beyond the tile.

    python mean2_embed.py --root PROJECT [-e EXPERIMENT] [--batch-size 32] [--hf-token TOKEN]
"""
import os, sys, glob, json, argparse
import numpy as np
sys.path.insert(0, os.path.dirname(__file__))
from common import layout, add_project_args, experiments, TILE_PX, SLIDE_EXT
from mean_common import mean_layout, slide_mpp, nominal, hf_setup, check_access, EMB_MPP, EMB_PX, TILE_MPP


def find_slide(L, key):
    for f in glob.glob(os.path.join(L['wsi'], key + '.*')):
        if f.lower().endswith(SLIDE_EXT): return f
    return None


def geometry(tile_dir, slide, mpp_override):
    """-> (level-0 size of one tile, level-0 size of the embedding window, resolution)."""
    done = os.path.join(tile_dir, 'done.json')
    meta = json.load(open(done)) if os.path.exists(done) else {}
    mpp = mpp_override or meta.get('mpp')
    if mpp is None:
        try: mpp = slide_mpp(slide)
        except SystemExit: mpp = TILE_MPP
    if nominal(mpp) == TILE_MPP:
        return TILE_PX, int(round(EMB_PX * EMB_MPP / TILE_MPP)), mpp      # 256 and 448
    tile0 = meta.get('tile_px_level0', int(round(TILE_PX * TILE_MPP / mpp)))
    return tile0, int(round(EMB_PX * EMB_MPP / mpp)), mpp


def main():
    import torch, openslide
    from PIL import Image
    from torch.utils.data import Dataset, DataLoader
    from step2_embed import build_encoder
    ap = argparse.ArgumentParser()
    add_project_args(ap)
    ap.add_argument('--batch-size', type=int, default=32)
    ap.add_argument('--workers', type=int, default=4)
    ap.add_argument('--device', default='cuda')
    ap.add_argument('--weights', default=None, help='a local copy of the UNI2-h weights')
    ap.add_argument('--mpp', type=float, default=None, help='override the resolution in the slide metadata')
    ap.add_argument('--hf-token', default=None, help='Hugging Face token, or set HF_TOKEN')
    a = ap.parse_args()
    hf_setup(a.hf_token)
    if not a.weights: check_access(['uni2'])
    dev = a.device if torch.cuda.is_available() else 'cpu'
    model, spec = build_encoder(dev, a.weights)
    mean = torch.tensor(spec['mean']).view(3, 1, 1); std = torch.tensor(spec['std']).view(3, 1, 1)

    class Windows(Dataset):
        """The slide is opened lazily, once per loader worker, because OpenSlide handles do not pickle."""
        def __init__(self, path, xy, tile0, win): self.path, self.xy, self.tile0, self.win, self.s = path, xy, tile0, win, None
        def __len__(self): return len(self.xy)
        def __getitem__(self, i):
            if self.s is None: self.s = openslide.OpenSlide(self.path)
            x, y = self.xy[i]; off = (self.win - self.tile0) // 2
            im = self.s.read_region((int(x) - off, int(y) - off), 0, (self.win, self.win))
            im = Image.alpha_composite(Image.new('RGBA', im.size, (255, 255, 255, 255)), im)
            arr = np.asarray(im.convert('RGB').resize((EMB_PX, EMB_PX), Image.BILINEAR), np.float32) / 255.
            return (torch.from_numpy(arr).permute(2, 0, 1) - mean) / std, i

    for exp in experiments(a.root, a.experiment):
        L = layout(a.root, exp); M = mean_layout(L); os.makedirs(M['emb'], exist_ok=True)
        print(f'experiment {exp}')
        for d in sorted(glob.glob(os.path.join(L['tiles'], '*'))):
            key = os.path.basename(d); out = os.path.join(M['emb'], key + '.npz')
            if not os.path.isdir(d): continue
            if os.path.exists(out): print(f'  {key}: already embedded'); continue
            fs = [f for f in sorted(os.listdir(d)) if f.endswith('.png')]
            if not fs: print(f'  {key}: no tiles'); continue
            path = find_slide(L, key)
            if path is None:
                print(f'  {key}: skipped, no slide in {L["wsi"]} (the 0.50 um/px window needs it)'); continue
            sl = openslide.OpenSlide(path); tile0, win, mpp = geometry(d, sl, a.mpp); sl.close()
            xy = np.array([[int(f.split('_')[0]), int(f.split('_')[1].split('.')[0])] for f in fs])
            emb = np.zeros((len(fs), spec['dim']), np.float16)
            dl = DataLoader(Windows(path, xy, tile0, win), batch_size=a.batch_size, num_workers=a.workers)
            with torch.inference_mode():
                for x, idx in dl:
                    xb = x.to(dev)
                    if dev != 'cpu': xb = xb.half()
                    emb[idx.numpy()] = model(xb).float().cpu().numpy().astype(np.float16)
            tmp = out[:-4] + '.tmp.npz'
            np.savez_compressed(tmp, slide=key, tiles=np.array(fs), coords=xy, emb=emb, mpp=mpp, window=win)
            os.replace(tmp, out)
            print(f'  {key}: {len(fs)} tiles embedded, window {win} px at {mpp:.4f} um/px', flush=True)
    print('STEP M2 DONE')


if __name__ == '__main__':
    main()
