"""Step 4  five-fold cross-validated attention head.

The only part that is trained. One copy per fold, each trained on four fifths of the patients with a
further 15 percent of those held back for early stopping. Every patient is scored once, by the copy
that never saw them.

    python step4_train.py --root PROJECT [-e EXPERIMENT] [--folds 5] [--epochs 60] [--bag-size 1000]

Writes work/<experiment>/folds/fold<k>/head.pt and work/<experiment>/folds/predictions.csv.
"""
import os, sys, csv, json, glob, random, argparse
import numpy as np
sys.path.insert(0, os.path.dirname(__file__))
from common import layout, read_labels, GatedAttentionMIL, stratified_folds, auc, add_project_args, experiments


def load_patients(L, labels):
    out = []
    for f in sorted(glob.glob(os.path.join(L['emb'], '*.npz'))):
        key = os.path.splitext(os.path.basename(f))[0]
        if key not in labels: continue
        out.append(dict(slide=key, path=f, y=labels[key]))
    if not out: raise SystemExit('no embeddings found, run step2 first')
    return out


def train_fold(a, L, pts, fold_of, k, dev):
    import torch, torch.nn.functional as F
    torch.manual_seed(a.seed + k); np.random.seed(a.seed + k); rng = random.Random(a.seed + k)
    test  = [p for p in pts if fold_of[p['slide']] == k]
    rest  = [p for p in pts if fold_of[p['slide']] != k]
    rng.shuffle(rest)
    n_in  = max(1, int(round(len(rest) * a.inner_val)))
    inner, train = rest[:n_in], rest[n_in:]
    for p in pts:
        if 'emb' not in p: p['emb'] = np.load(p['path'])['emb'].astype(np.float32)
    model = GatedAttentionMIL(train[0]['emb'].shape[1], 2, a.hidden, a.attn, a.dropout)
    model.net.to(dev)
    opt = torch.optim.AdamW(model.net.parameters(), lr=a.lr, weight_decay=a.weight_decay)
    cnt = np.bincount([p['y'] for p in train], minlength=2).astype(np.float32)
    w = torch.tensor(cnt.sum() / np.maximum(cnt, 1), device=dev)   # inverse class frequency

    def bag(p):
        e = p['emb']
        if a.bag_size and len(e) > a.bag_size:
            e = e[np.random.choice(len(e), a.bag_size, replace=False)]
        return torch.from_numpy(e).to(dev)

    def evaluate(group):
        model.net.eval(); v, y = [], []
        with torch.no_grad():
            for p in group:
                lo, _ = model(torch.from_numpy(p['emb']).to(dev))
                v.append(float(torch.softmax(lo, 0)[1])); y.append(p['y'])
        return v, y

    best, best_state, bad, warned = -1, None, 0, False
    for ep in range(a.epochs):
        model.net.train(); order = list(train); rng.shuffle(order)
        for p in order:
            lo, _ = model(bag(p))
            # reduction='sum' and not the default 'mean': one patient is one step, and with a
            # single case 'mean' divides by that case's own weight, so the weighting cancels out
            loss = F.cross_entropy(lo.unsqueeze(0), torch.tensor([p['y']], device=dev),
                                   weight=w, label_smoothing=a.label_smoothing, reduction='sum')
            opt.zero_grad(); loss.backward(); opt.step()
        v, y = evaluate(inner); s = auc(v, y)
        if s != s:                      # the inner split holds one class only, so it cannot be
            if not warned:              # ranked: keep training and take the last epoch
                print(f'  fold {k}: the patients held back for early stopping ({len(inner)}) all '
                      f'carry the same label, so this fold runs the full {a.epochs} epochs', flush=True)
                warned = True
            best_state = {kk: vv.detach().cpu().clone() for kk, vv in model.net.state_dict().items()}
            continue
        if s > best:
            best, bad = s, 0
            best_state = {kk: vv.detach().cpu().clone() for kk, vv in model.net.state_dict().items()}
        else:
            bad += 1
            if bad >= a.patience: break
    model.net.load_state_dict(best_state)
    v, y = evaluate(test)
    torch.save(model.net.state_dict(), os.path.join(L['folds'], f'fold{k}', 'head.pt'))
    return [dict(slide=p['slide'], y=p['y'], p=pi, fold=k) for p, pi in zip(test, v)], auc(v, y)


def main():
    import torch
    ap = argparse.ArgumentParser()
    add_project_args(ap)
    ap.add_argument('--folds', type=int, default=5)
    ap.add_argument('--epochs', type=int, default=60)
    ap.add_argument('--patience', type=int, default=12)
    ap.add_argument('--inner-val', type=float, default=0.15)
    ap.add_argument('--bag-size', type=int, default=1000)
    ap.add_argument('--hidden', type=int, default=256)
    ap.add_argument('--attn', type=int, default=128)
    ap.add_argument('--dropout', type=float, default=0.3)
    ap.add_argument('--lr', type=float, default=2e-4)
    ap.add_argument('--weight-decay', type=float, default=1e-2)
    ap.add_argument('--label-smoothing', type=float, default=0.05)
    ap.add_argument('--seed', type=int, default=1337)
    ap.add_argument('--device', default='cuda')
    a = ap.parse_args()
    dev = a.device if torch.cuda.is_available() else 'cpu'
    for exp in experiments(a.root, a.experiment):
        print(f'experiment {exp}')
        run(a, layout(a.root, exp), dev)
    print('STEP 4 DONE')


def run(a, L, dev):
    import torch
    labels = read_labels(L); pts = load_patients(L, labels)
    fold_of = stratified_folds([p['slide'] for p in pts], {p['slide']: p['y'] for p in pts}, a.folds, a.seed)
    rows = []
    for k in range(a.folds):
        os.makedirs(os.path.join(L['folds'], f'fold{k}'), exist_ok=True)
        r, s = train_fold(a, L, pts, fold_of, k, dev)
        rows += r
        print(f'  fold {k}: {len(r)} test patients, AUC {s:.3f}')
    with open(os.path.join(L['folds'], 'predictions.csv'), 'w', newline='') as f:
        wcsv = csv.DictWriter(f, fieldnames=['slide', 'y', 'p', 'fold']); wcsv.writeheader(); wcsv.writerows(rows)
    json.dump(dict(vars(a), experiment=L['experiment']),
              open(os.path.join(L['folds'], 'settings.json'), 'w'), indent=1)
    print(f'  pooled over all {len(rows)} patients: AUC {auc([r["p"] for r in rows], [r["y"] for r in rows]):.3f}')


if __name__ == '__main__':
    main()
