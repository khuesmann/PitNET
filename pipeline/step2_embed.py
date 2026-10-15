"""Step 2  tiles -> frozen UNI2 embeddings.

One .npz per patient under work/<experiment>/embeddings/, holding the tile names, their level-0 coordinates and a
float16 matrix of 1536-dimensional embeddings. The encoder is never trained.

    python step2_embed.py --root PROJECT [-e EXPERIMENT] [--batch-size 48] [--device cuda]

Needs the UNI2 weights. Either log in with `huggingface-cli login` and accept the model terms, or
point --weights at a local copy.
"""
import os, sys, glob, argparse
import numpy as np
sys.path.insert(0, os.path.dirname(__file__))
from common import layout, add_project_args, experiments, ENCODER_PX


def build_encoder(device, weights=None):
    import torch, timm
    from huggingface_hub import hf_hub_download
    cfg = dict(img_size=224, patch_size=14, depth=24, num_heads=24, init_values=1e-5,
               embed_dim=1536, mlp_ratio=2.66667 * 2, num_classes=0, no_embed_class=True,
               mlp_layer=timm.layers.SwiGLUPacked, act_layer=torch.nn.SiLU,
               reg_tokens=8, dynamic_img_size=True)
    model = timm.create_model('vit_giant_patch14_224', pretrained=False, **cfg)
    path = weights or hf_hub_download('MahmoodLab/UNI2-h', 'pytorch_model.bin')
    model.load_state_dict(torch.load(path, map_location='cpu'), strict=True)
    model = model.eval().to(device)
    if device != 'cpu': model = model.half()   # the tiles are fed as half too, see main()
    return model, dict(mean=(0.485, 0.456, 0.406), std=(0.229, 0.224, 0.225), dim=1536)


def main():
    import torch
    from PIL import Image
    from torch.utils.data import Dataset, DataLoader
    ap = argparse.ArgumentParser()
    add_project_args(ap)
    ap.add_argument('--batch-size', type=int, default=48)
    ap.add_argument('--workers', type=int, default=4)
    ap.add_argument('--device', default='cuda' if os.environ.get('CUDA_VISIBLE_DEVICES', '0') else 'cpu')
    ap.add_argument('--weights', default=None)
    a = ap.parse_args()
    dev = a.device if torch.cuda.is_available() or a.device == 'cpu' else 'cpu'
    model, spec = build_encoder(dev, a.weights)
    mean = torch.tensor(spec['mean']).view(3, 1, 1); std = torch.tensor(spec['std']).view(3, 1, 1)

    class Tiles(Dataset):
        def __init__(self, d, fs): self.d, self.fs = d, fs
        def __len__(self): return len(self.fs)
        def __getitem__(self, i):
            arr = np.asarray(Image.open(os.path.join(self.d, self.fs[i])).convert('RGB'), np.float32) / 255.0
            x = torch.from_numpy(arr).permute(2, 0, 1)
            c = (x.shape[1] - ENCODER_PX) // 2
            return (x[:, c:c + ENCODER_PX, c:c + ENCODER_PX] - mean) / std, i

    def one_patient(d, out):
        fs = sorted(f for f in os.listdir(d) if f.endswith('.png'))
        if not fs: return 0
        emb = np.zeros((len(fs), spec['dim']), np.float16)
        dl = DataLoader(Tiles(d, fs), batch_size=a.batch_size, num_workers=a.workers, shuffle=False)
        with torch.inference_mode():
            for x, idx in dl:
                xb = x.to(dev)
                if dev != 'cpu': xb = xb.half()
                emb[idx.numpy()] = model(xb).float().cpu().numpy().astype(np.float16)
        coords = np.array([[int(f.split('_')[0]), int(f.split('_')[1].split('.')[0])] for f in fs])
        np.savez_compressed(out, slide=os.path.basename(d), tiles=np.array(fs), coords=coords, emb=emb)
        return len(fs)

    for exp in experiments(a.root, a.experiment):
        L = layout(a.root, exp); os.makedirs(L['emb'], exist_ok=True)
        print(f'experiment {exp}')
        for d in sorted(glob.glob(os.path.join(L['tiles'], '*'))):
            key = os.path.basename(d)
            out = os.path.join(L['emb'], key + '.npz')
            if os.path.exists(out): print(f'  {key}: already embedded'); continue
            n = one_patient(d, out)
            print(f'  {key}: {n} tiles embedded' if n else f'  {key}: no tiles', flush=True)
    print('STEP 2 DONE')


if __name__ == '__main__':
    main()
