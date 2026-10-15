"""Step 3  tiles -> CONCH tissue labels.

Zero-shot: every tile is compared with short text descriptions of six tissue kinds and gets the
label whose description fits best. This plays no part in the proliferation model. It is used only to
split a patient's tiles into two groups for the analysis in step 6.

    python step3_label.py --root PROJECT [-e EXPERIMENT] [--device cuda]

Writes work/conch/<slide>.npz with the six probabilities per tile. Needs the CONCH weights from
MahmoodLab/CONCH, which are gated on Hugging Face.
"""
import os, sys, glob, argparse
import numpy as np
sys.path.insert(0, os.path.dirname(__file__))
from common import layout, add_project_args, experiments, CLASSES, ENCODER_PX
from mean_common import conch_texts   # transformers-version-proof tokenisation, see there

DESCRIPTIONS = {
    'adenoma':  ['pituitary adenoma', 'pituitary neuroendocrine tumor', 'adenoma tumor tissue',
                 'sheets of monomorphic neuroendocrine tumor cells',
                 'uniform round tumor cells with stippled salt-and-pepper chromatin',
                 'densely packed monotonous tumor cells'],
    'normal':   ['normal anterior pituitary gland', 'normal adenohypophysis',
                 'normal pituitary tissue with acinar pattern and reticulin network'],
    'blood':    ['blood', 'hemorrhage', 'red blood cells'],
    'stroma':   ['fibrous connective tissue', 'dura mater', 'fibrous capsule', 'collagenous stroma'],
    'necrosis': ['necrosis', 'necrotic tissue', 'coagulative necrosis'],
    'artefact': ['tissue folding artifact', 'crushed tissue artifact', 'smeared crush artifact'],
}
TEMPLATES = ['CLASSNAME.', 'an image of CLASSNAME.', 'a photomicrograph of CLASSNAME.',
             'an H&E image of CLASSNAME.', 'histopathology image of CLASSNAME.']


def text_matrix(model, tokenizer, device):
    """One averaged text vector per class: every description in every template."""
    import torch
    from conch.open_clip_custom import tokenize
    cols = []
    for c in CLASSES:
        prompts = [t.replace('CLASSNAME', d) for d in DESCRIPTIONS[c] for t in TEMPLATES]
        with torch.inference_mode():
            e = model.encode_text(tokenize(texts=conch_texts(tokenizer, prompts), tokenizer=tokenizer).to(device))
        e = e / e.norm(dim=-1, keepdim=True)   # each prompt first, then the average: a long
        m = e.mean(0)                          # sentence must not outweigh a short one
        cols.append(m / m.norm())
    return torch.stack(cols, 1)


def main():
    import torch
    from PIL import Image
    from conch.open_clip_custom import create_model_from_pretrained, get_tokenizer
    ap = argparse.ArgumentParser()
    add_project_args(ap)
    ap.add_argument('--batch-size', type=int, default=64)
    ap.add_argument('--device', default='cuda')
    a = ap.parse_args()
    dev = a.device if torch.cuda.is_available() else 'cpu'
    model, preprocess = create_model_from_pretrained('conch_ViT-B-16', 'hf_hub:MahmoodLab/conch')
    model = model.eval().to(dev)
    if dev != 'cpu': model = model.half()
    W = text_matrix(model, get_tokenizer(), dev)
    scale = model.logit_scale.exp().item()

    for exp in experiments(a.root, a.experiment):
        L = layout(a.root, exp); os.makedirs(L['conch'], exist_ok=True)
        print(f'experiment {exp}')
        for d in sorted(glob.glob(os.path.join(L['tiles'], '*'))):
            key = os.path.basename(d)
            out = os.path.join(L['conch'], key + '.npz')
            if os.path.exists(out): print(f'  {key}: already labelled'); continue
            fs = sorted(f for f in os.listdir(d) if f.endswith('.png'))
            if not fs: continue
            probs = np.zeros((len(fs), len(CLASSES)), np.float32)
            for i in range(0, len(fs), a.batch_size):
                chunk = fs[i:i + a.batch_size]
                xb = torch.stack([preprocess(Image.open(os.path.join(d, f)).convert('RGB')) for f in chunk]).to(dev)
                if dev != 'cpu': xb = xb.half()
                with torch.inference_mode():
                    e = model.encode_image(xb, proj_contrast=True, normalize=True)
                    probs[i:i + len(chunk)] = torch.softmax(scale * (e @ W), -1).float().cpu().numpy()
            np.savez_compressed(out, slide=key, tiles=np.array(fs), classes=np.array(CLASSES), probs=probs)
            print(f'  {key}: {len(fs)} tiles, {100 * (probs.argmax(1) == 0).mean():.0f} % called tumor', flush=True)
    print('STEP 3 DONE')


if __name__ == '__main__':
    main()
