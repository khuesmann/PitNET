"""Step 5  per-tile attention weights and single-tile scores.

For every patient, the copy of the head that never saw them is run twice.
  once on the whole stack   -> the attention weight a_i of every tile, and the patient's own score
  once on each tile alone   -> the single-tile score s_i, bypassing the pooling

If step 3 was skipped, the tiles carry no tissue label (-1) and step 6 leaves out everything that
compares tumor with the rest of the slide. Step 7 draws its maps either way.

Writes work/<experiment>/scores/<patient>.npz with a, s, the CONCH label of each tile and its
coordinates. Those files are what step 6 reports on and what step 7 draws.

    python step5_scores.py --root PROJECT [-e EXPERIMENT]
"""
import os, sys, csv, json, glob, argparse
import numpy as np
sys.path.insert(0, os.path.dirname(__file__))
from common import layout, GatedAttentionMIL, add_project_args, experiments


def main():
    import torch
    ap = argparse.ArgumentParser()
    add_project_args(ap)
    ap.add_argument('--device', default='cpu')
    a = ap.parse_args()
    for exp in experiments(a.root, a.experiment):
        print(f'experiment {exp}')
        run(layout(a.root, exp))
    print('STEP 5 DONE')


def run(L):
    import torch
    os.makedirs(L['scores'], exist_ok=True)
    cfg = json.load(open(os.path.join(L['folds'], 'settings.json')))
    rows = list(csv.DictReader(open(os.path.join(L['folds'], 'predictions.csv'))))
    heads = {}
    for r in rows:
        key, k = r['slide'], int(r['fold'])
        out = os.path.join(L['scores'], key + '.npz')
        if os.path.exists(out): continue
        z = np.load(os.path.join(L['emb'], key + '.npz'), allow_pickle=True)
        x = torch.from_numpy(z['emb'].astype(np.float32))
        if k not in heads:
            m = GatedAttentionMIL(x.shape[1], 2, cfg['hidden'], cfg['attn'], cfg['dropout'])
            m.net.load_state_dict(torch.load(os.path.join(L['folds'], f'fold{k}', 'head.pt'), map_location='cpu'))
            m.net.eval(); heads[k] = m
        m = heads[k]
        with torch.no_grad():
            logits, att = m(x)
        s = m.per_tile(x)
        cf = os.path.join(L['conch'], key + '.npz')
        cls = np.load(cf, allow_pickle=True)['probs'].argmax(1) if os.path.exists(cf) \
              else np.full(len(s), -1)   # step 3 is optional: -1 means no tissue label
        np.savez_compressed(out, slide=key, coords=z['coords'], tiles=z['tiles'],
                            a=att.numpy(), s=s, conch=cls,
                            patient_score=float(logits[1] - logits[0]))
        print(f'  {key}: {len(s)} tiles scored', flush=True)


if __name__ == '__main__':
    main()
