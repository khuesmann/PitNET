"""Step m3  tiles -> zero-shot tissue labels from three vision-language models.

Every tile from step 1 is shown, at its own 256 px and 0.25 um/px, to CONCH v1, KEEP and MUSK.
Each model compares the tile with the text descriptions in <project>/prompts.csv and gives a
probability per class. How a class vector is made, the same for all three models:

    every description is put into five templates ("an H&E image of ...", see TEMPLATES),
    every prompt is embedded and scaled to length one, the prompts of a class are averaged, and
    the average is scaled to length one again. A tile gets the cosine to each class vector and a
    softmax with the model's own temperature.

The labels learn nothing from the patient labels. The mean model uses them only to decide which
tiles are tumor (step m4: at least two of the three models must say so).

After labelling, the step draws one page of example tiles per model and class into
results/<experiment>/label_check/, plus two pages for the vote itself. Nobody gets a ground truth
from these models, so look at the pages: a class whose examples do not show what its name says
needs better descriptions in prompts.csv. Changing prompts.csv relabels every slide on the next run.

Writes work/<experiment>/zeroshot/<model>/<patient>.npz with tiles, classes, cos and probs.

    python mean3_label.py --root PROJECT [-e EXPERIMENT] [--labellers conch,keep,musk] [--hf-token TOKEN]

Installing the models: pip install -r requirements.txt brings CONCH and MUSK at pinned commits.
KEEP loads through transformers with trust_remote_code.
"""
import os, sys, glob, argparse
os.environ.setdefault('TOKENIZERS_PARALLELISM', 'false')   # the loaders fork after the tokenizer ran
import numpy as np
sys.path.insert(0, os.path.dirname(__file__))
from common import layout, add_project_args, experiments
from mean_common import mean_layout, read_prompts, hf_setup, check_access, tile_names, conch_texts, musk_tokenizer_file, \
    LABELLERS, MIN_VOTES, TEMPLATES, HF_REPOS


def load(name, dev):
    """-> (transform(PIL) -> tensor, image(x) -> (n, d), text(list[str]) -> (n, d), temperature)."""
    import torch
    if name == 'conch':
        from conch.open_clip_custom import create_model_from_pretrained, get_tokenizer, tokenize
        m, tf = create_model_from_pretrained('conch_ViT-B-16', 'hf_hub:' + HF_REPOS['conch'],
                                             hf_auth_token=os.environ.get('HF_TOKEN'))
        m = m.to(dev).eval(); tok = get_tokenizer()
        return (tf, lambda x: m.encode_image(x, proj_contrast=True, normalize=False),
                lambda t: m.encode_text(tokenize(texts=conch_texts(tok, t), tokenizer=tok).to(dev)),
                m.logit_scale.exp().item())
    if name == 'keep':
        from transformers import AutoModel, AutoTokenizer
        from torchvision import transforms as T
        m = AutoModel.from_pretrained(HF_REPOS['keep'], trust_remote_code=True).to(dev).eval()
        tok = AutoTokenizer.from_pretrained(HF_REPOS['keep'], trust_remote_code=True)
        tf = T.Compose([T.Resize(224, interpolation=T.InterpolationMode.BICUBIC), T.CenterCrop((224, 224)),
                        T.ToTensor(), T.Normalize((0.485, 0.456, 0.406), (0.229, 0.224, 0.225))])
        def text(t):
            ti = tok(t, max_length=256, padding='max_length', truncation=True, return_tensors='pt')
            return m.encode_text({k: v.to(dev) for k, v in ti.items()})
        ls = getattr(m, 'logit_scale', None)
        return tf, m.encode_image, text, (ls.exp().item() if ls is not None else 100.0)
    if name == 'musk':
        from timm.models import create_model
        from timm.data.constants import IMAGENET_INCEPTION_MEAN, IMAGENET_INCEPTION_STD
        from torchvision import transforms as T
        from transformers import XLMRobertaTokenizer
        from musk import utils, modeling  # noqa: F401  (registers the timm model)
        m = create_model('musk_large_patch16_384')
        # MUSK's loader saves to a generic model.safetensors; give it a folder of its own
        local = os.path.join(os.environ.get('HF_HOME', os.path.expanduser('~/.cache/huggingface')), 'musk')
        utils.load_model_and_may_interpolate('hf_hub:' + HF_REPOS['musk'], m, 'model|module', '', local_dir=local)
        m = m.to(dev).eval()
        tok = XLMRobertaTokenizer(musk_tokenizer_file())
        tf = T.Compose([T.Resize(384, interpolation=3, antialias=True), T.CenterCrop((384, 384)), T.ToTensor(),
                        T.Normalize(IMAGENET_INCEPTION_MEAN, IMAGENET_INCEPTION_STD)])
        def text(t):  # as in MUSK's own zero-shot benchmark: one prompt at a time, head on
            ids, pad = zip(*[utils.xlm_tokenizer(s, tok, max_len=100) for s in t])
            return m(text_description=torch.tensor(ids, device=dev), padding_mask=torch.tensor(pad, device=dev),
                     with_head=True, out_norm=True, ms_aug=False, return_global=True)[1]
        def image(x):
            return m(image=x, with_head=True, out_norm=True, ms_aug=False, return_global=True)[0]
        ls = getattr(m, 'logit_scale', None)
        return tf, image, text, (ls.exp().item() if ls is not None else 100.0)
    raise ValueError(name)


def class_matrix(text, classes, desc, dev):
    import torch
    W = []
    with torch.inference_mode(), torch.autocast(dev, dtype=torch.float16, enabled=dev == 'cuda'):
        for c in classes:
            e = text([t.replace('CLASSNAME', d) for d in desc[c] for t in TEMPLATES]).float()
            e = e / e.norm(dim=-1, keepdim=True)     # each prompt first, then the average: a long
            mu = e.mean(0); W.append(mu / mu.norm())  # sentence must not outweigh a short one
    return torch.stack(W, 1)


def label_experiment(name, L, M, classes, desc, sha, a, dev):
    import torch
    from PIL import Image
    from torch.utils.data import Dataset, DataLoader
    out_dir = os.path.join(M['zs'], name); os.makedirs(out_dir, exist_ok=True)
    todo = []
    for d in sorted(glob.glob(os.path.join(L['tiles'], '*'))):
        if not os.path.isdir(d): continue
        key = os.path.basename(d); out = os.path.join(out_dir, key + '.npz')
        if os.path.exists(out) and str(np.load(out, allow_pickle=True)['prompts_sha']) == sha:
            continue
        todo.append((d, key, out))
    if not todo:
        print(f'  {name}: every slide already labelled with these prompts'); return
    tf, image, text, scale = load(name, dev)
    W = class_matrix(text, classes, desc, dev)
    print(f'  {name}: temperature {scale:.1f}, {len(classes)} classes, {len(todo)} slides to label', flush=True)

    class Tiles(Dataset):
        def __init__(self, d, fs): self.d, self.fs = d, fs
        def __len__(self): return len(self.fs)
        def __getitem__(self, i): return tf(Image.open(os.path.join(self.d, self.fs[i])).convert('RGB')), i

    for d, key, out in todo:
        fs = tile_names(d)
        if not fs: continue
        cos = np.zeros((len(fs), len(classes)), np.float32)
        dl = DataLoader(Tiles(d, fs), batch_size=a.batch_size, num_workers=a.workers)
        with torch.inference_mode(), torch.autocast(dev, dtype=torch.float16, enabled=dev == 'cuda'):
            for x, idx in dl:
                e = image(x.to(dev)).float(); e = e / e.norm(dim=-1, keepdim=True)
                cos[idx.numpy()] = (e @ W).cpu().numpy()
        probs = torch.softmax(torch.from_numpy(cos) * scale, 1).numpy()
        tmp = out[:-4] + '.tmp.npz'
        np.savez_compressed(tmp, slide=key, tiles=np.array(fs), classes=np.array(classes), cos=cos,
                            probs=probs, model=name, temperature=scale, prompts_sha=sha)
        os.replace(tmp, out)
        top = probs.argmax(1)
        print(f'    {key}: {len(fs)} tiles, ' + ', '.join(f'{c} {100 * (top == i).mean():.0f} %'
              for i, c in enumerate(classes)), flush=True)
    del image, text
    if dev == 'cuda': torch.cuda.empty_cache()


def contact_sheets(L, M, classes, tumor, labellers, min_votes, n=25, px=128, seed=0):
    """One page of n random example tiles per model and class, and two for the vote."""
    from PIL import Image, ImageDraw
    os.makedirs(M['check'], exist_ok=True)
    rng = np.random.default_rng(seed)
    pools = {}                                  # page name -> list of (tile folder, file)
    keys = [os.path.basename(d) for d in sorted(glob.glob(os.path.join(L['tiles'], '*'))) if os.path.isdir(d)]
    for key in keys:
        votes, tiles = 0, None
        for m in labellers:
            f = os.path.join(M['zs'], m, key + '.npz')
            if not os.path.exists(f): break
            z = np.load(f, allow_pickle=True); tiles = z['tiles']; top = z['probs'].argmax(1)
            cls = [str(c) for c in z['classes']]
            for i, c in enumerate(cls):
                pools.setdefault(f'{m}_{c}', []).extend((key, t) for t in tiles[top == i])
            votes = votes + np.isin(top, [cls.index(c) for c in tumor])
        else:
            pools.setdefault('vote_tumor', []).extend((key, t) for t in tiles[votes >= min_votes])
            pools.setdefault('vote_not_tumor', []).extend((key, t) for t in tiles[votes < min_votes])
    cols = 5
    for page, pool in sorted(pools.items()):
        pick = [pool[i] for i in rng.choice(len(pool), min(n, len(pool)), replace=False)] if pool else []
        rows = max(1, (len(pick) + cols - 1) // cols)
        sheet = Image.new('RGB', (cols * px, rows * px + 28), 'white')
        ImageDraw.Draw(sheet).text((6, 7), f'{page}: {len(pick)} of {len(pool)} tiles, drawn at random', fill='black')
        for j, (key, t) in enumerate(pick):
            im = Image.open(os.path.join(L['tiles'], key, str(t))).convert('RGB').resize((px, px))
            sheet.paste(im, ((j % cols) * px, 28 + (j // cols) * px))
        sheet.save(os.path.join(M['check'], page + '.jpg'), quality=88)
    print(f'  example pages in {M["check"]} ({len(pools)} pages)')


def main():
    import torch
    ap = argparse.ArgumentParser()
    add_project_args(ap)
    ap.add_argument('--labellers', default=','.join(LABELLERS),
                    help='comma-separated subset of conch,keep,musk; the published rule uses all three')
    ap.add_argument('--min-votes', type=int, default=MIN_VOTES, help='only used to draw the vote pages')
    ap.add_argument('--batch-size', type=int, default=64)
    ap.add_argument('--workers', type=int, default=4)
    ap.add_argument('--device', default='cuda')
    ap.add_argument('--hf-token', default=None, help='Hugging Face token, or set HF_TOKEN')
    a = ap.parse_args()
    names = [n.strip() for n in a.labellers.split(',') if n.strip()]
    if not set(names) <= set(LABELLERS): raise SystemExit(f'--labellers must be drawn from {LABELLERS}')
    hf_setup(a.hf_token); check_access(names)
    dev = a.device if torch.cuda.is_available() else 'cpu'
    classes, desc, tumor, sha = read_prompts(a.root)
    print(f'prompts {sha}: {len(classes)} classes, tumor = {sorted(tumor)}')
    for exp in experiments(a.root, a.experiment):
        L = layout(a.root, exp); M = mean_layout(L)
        print(f'experiment {exp}')
        for name in names:
            label_experiment(name, L, M, classes, desc, sha, a, dev)
        contact_sheets(L, M, classes, tumor, names, a.min_votes)
    print('STEP M3 DONE')


if __name__ == '__main__':
    main()
