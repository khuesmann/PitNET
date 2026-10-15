"""Step 6  every number the reports quote.

Reads work/<experiment>/scores/ and the label sheet and prints, in the order the reports use them:

  1  the patient-level AUC of the head
  2  where the attention goes: share of tumor tiles, share of attention, the paired difference,
     and the baseline obtained by drawing that many tiles at random
  3  how concentrated the decision is: what the heaviest tenth of the tiles contributes
  4  the two per-patient averages, their AUCs on their own, their correlation
  5  the same two after partialling out the other, with a stratified check that fits nothing
  6  the logistic regression, its coefficients and the likelihood-ratio tests

    python step6_report.py --root PROJECT [-e EXPERIMENT] [--reps 2000] [--min-tiles 20]

Writes results/<experiment>/report.json and results/<experiment>/report.txt.
"""
import os, sys, csv, glob, json, argparse
import numpy as np
sys.path.insert(0, os.path.dirname(__file__))
from common import layout, read_labels, auc, boot_ci, add_project_args, experiments


def collect(L, labels, min_tiles):
    P = []
    for f in sorted(glob.glob(os.path.join(L['scores'], '*.npz'))):
        key = os.path.splitext(os.path.basename(f))[0]
        if key not in labels: continue
        z = np.load(f, allow_pickle=True)
        a, s, cls = z['a'], z['s'], z['conch']
        P.append(dict(slide=key, y=labels[key], a=a, s=s, cls=cls, tum=cls == 0,
                      score=float(z['patient_score'])))
    if not P: raise SystemExit('no scored patients, run step5 first')
    labelled = all((p['cls'] >= 0).all() for p in P)
    use = [p for p in P if p['tum'].sum() >= min_tiles and (~p['tum']).sum() >= min_tiles] if labelled else []
    return P, use, labelled


def logistic(X, y, iters=100, tol=1e-9):
    """Plain maximum likelihood by Newton steps, halved when they overshoot.

    Returns the coefficients, the log-likelihood and the standard errors. The third return value
    is meaningless when the two groups are perfectly separable; main() says so when it happens.
    """
    X = np.column_stack([np.ones(len(y))] + X); w = np.zeros(X.shape[1])
    ll = lambda v: float(np.sum(y * v - np.logaddexp(0, v)))
    cur = ll(X @ w)
    for _ in range(iters):
        p = 1 / (1 + np.exp(-X @ w)); W = np.clip(p * (1 - p), 1e-10, None)
        step = np.linalg.solve(X.T @ (X * W[:, None]) + 1e-8 * np.eye(X.shape[1]), X.T @ (y - p))
        t = 1.0
        while t > 1e-4 and ll(X @ (w + t * step)) < cur: t /= 2
        w = w + t * step; new = ll(X @ w)
        if new - cur < tol: cur = new; break
        cur = new
    p = 1 / (1 + np.exp(-X @ w))
    cov = np.linalg.inv(X.T @ (X * np.clip(p * (1 - p), 1e-10, None)[:, None]) + 1e-8 * np.eye(X.shape[1]))
    return w, cur, np.sqrt(np.diag(cov))


def main():
    ap = argparse.ArgumentParser()
    add_project_args(ap)
    ap.add_argument('--reps', type=int, default=2000)
    ap.add_argument('--min-tiles', type=int, default=20)
    ap.add_argument('--seed', type=int, default=0)
    a = ap.parse_args()
    for exp in experiments(a.root, a.experiment):
        print(f'\nexperiment {exp}')
        run(a, layout(a.root, exp))


def run(a, L):
    from scipy.stats import chi2
    os.makedirs(L['out'], exist_ok=True)
    labels = read_labels(L)
    P, use, labelled = collect(L, labels, a.min_tiles)
    rng = np.random.default_rng(a.seed)
    R, lines = {}, []
    def say(t): lines.append(t); print(t)

    # 1  the model itself
    pred = np.array([p['score'] for p in P]); yy = np.array([p['y'] for p in P], bool)
    A = auc(pred, yy); lo, hi = boot_ci(lambda i: auc(pred[i], yy[i]), len(P), a.reps, a.seed)
    R['patients'] = len(P); R['proliferative'] = int(yy.sum())
    R['model_auc'] = [A, lo, hi]
    say(f'patients {len(P)}, of them proliferative {int(yy.sum())}')
    say(f'1  {"patient-level AUC of the head":<44}  {A:.3f} [{lo:.2f}, {hi:.2f}]')

    if labelled:
        # 2  where the attention goes
        tile = np.array([p['tum'].mean() for p in P])
        wt   = np.array([p['a'][p['tum']].sum() for p in P])
        dif  = wt - tile
        f = lambda v: (lambda i: v[i].mean())
        for nm, v, key in [('share of tumor tiles', tile, 'tile_share'),
                           ('share of the attention', wt, 'attention_share'),
                           ('difference, per patient', dif, 'attention_excess')]:
            lo, hi = boot_ci(f(v), len(v), a.reps, a.seed)
            R[key] = [float(v.mean()), lo, hi]
            say(f'2  {nm:<44}{v.mean()*100:6.1f} % [{lo*100:.1f}, {hi*100:.1f}]')
        null = np.array([np.mean([p['a'][rng.choice(len(p['a']), int(p['tum'].sum()), replace=False)].sum()
                                  for p in P]) for _ in range(min(a.reps, 1000))])
        R['attention_baseline'] = [float(null.mean()), float(np.percentile(null, 2.5)), float(np.percentile(null, 97.5))]
        say(f'2  {"baseline, same number of tiles drawn at random":<44}{null.mean()*100:6.1f} % '
            f'[{np.percentile(null,2.5)*100:.1f}, {np.percentile(null,97.5)*100:.1f}], '
            f'draws reaching the observed value {100*(null>=wt.mean()).mean():.1f} %')
        say(f'2  patients whose tumor tiles get more than their share {100*(dif>0).mean():.0f} %')
        R['attention_excess_patients'] = float((dif > 0).mean())

    # 3  how concentrated the decision is
    top = []
    for p in P:
        c = p['a'] * p['s']; k = max(1, len(c) // 10)
        idx = np.argsort(p['a'])[-k:]
        if abs(c.sum()) > 1e-9: top.append(abs(c[idx].sum() / c.sum()))
    R['top_decile_contribution'] = float(np.median(top))
    say(f'3  heaviest tenth of the tiles, median share of the patient score {np.median(top)*100:.0f} %')

    if not labelled:
        say('   the tiles carry no tissue label, so sections 2 and 4 to 6 are left out.')
        say('   run step3_label.py for the comparison between tumor and the rest of the slide.')
        json.dump(R, open(os.path.join(L['out'], 'report.json'), 'w'), indent=1)
        open(os.path.join(L['out'], 'report.txt'), 'w').write('\n'.join(lines) + '\n')
        print(f'   written to {L["out"]}'); return

    # 4  the two averages
    b = np.array([p['s'][p['tum']].mean() for p in use])
    c = np.array([p['s'][~p['tum']].mean() for p in use])
    y = np.array([p['y'] for p in use], bool)
    say(f'4  patients with at least {a.min_tiles} tiles of each kind: {len(use)}')
    for nm, v, key in [('tumor tiles alone', b, 'tumor_alone'), ('the rest alone', c, 'rest_alone')]:
        A = auc(v, y); lo, hi = boot_ci(lambda i: auc(v[i], y[i]), len(v), a.reps, a.seed)
        R[key] = [A, lo, hi]; say(f'4  AUC, {nm:<39}{A:.3f} [{lo:.2f}, {hi:.2f}]')
    r = float(np.corrcoef(b, c)[0, 1]); R['correlation'] = r
    say(f'4  {"correlation of the two averages":<44}  {r:.3f}')

    # 5  partialling out
    def resid(u, v):
        s_ = np.cov(u, v, ddof=1)[0, 1] / np.var(v, ddof=1)
        return u - (s_ * v + (u.mean() - s_ * v.mean())), s_
    rb, sb = resid(b, c); rc, sc = resid(c, b)
    R['fit_tumor_on_rest'] = sb; R['fit_rest_on_tumor'] = sc
    for nm, v, key in [('tumor tiles, adjusted', rb, 'tumor_adjusted'), ('the rest, adjusted', rc, 'rest_adjusted')]:
        A = auc(v, y); lo, hi = boot_ci(lambda i: auc(v[i], y[i]), len(v), a.reps, a.seed)
        R[key] = [A, lo, hi]; say(f'5  AUC, {nm:<39}{A:.3f} [{lo:.2f}, {hi:.2f}]')
    def strat(target, by, k=3):
        q = np.quantile(by, np.linspace(0, 1, k + 1)); q[0] -= 1e-9
        g = np.digitize(by, q[1:-1]); num = den = 0.0
        for j in range(k):
            m = g == j
            if 0 < y[m].sum() < m.sum():
                wgt = y[m].sum() * (~y[m]).sum(); num += auc(target[m], y[m]) * wgt; den += wgt
        return num / den if den else float('nan')
    R['tumor_stratified'] = strat(b, c); R['rest_stratified'] = strat(c, b)
    say(f'5  same, without fitting anything (tertiles)  {R["tumor_stratified"]:.3f} and {R["rest_stratified"]:.3f}')

    # 6  logistic regression
    bz = (b - b.mean()) / b.std(ddof=1); cz = (c - c.mean()) / c.std(ddof=1); yf = y.astype(float)
    w, ll_full, se = logistic([bz, cz], yf)
    _, ll_nob, _ = logistic([cz], yf); _, ll_noc, _ = logistic([bz], yf); _, ll0, _ = logistic([], yf)
    R['loglik'] = dict(intercept_only=ll0, rest_only=ll_nob, tumor_only=ll_noc, both=ll_full)
    say(f'6  log-likelihood  none {ll0:.2f}  rest {ll_nob:.2f}  tumor {ll_noc:.2f}  both {ll_full:.2f}')
    for nm, coef, s_, red, key in [('tumor mean', w[1], se[1], ll_nob, 'logit_tumor'),
                                   ('rest mean',  w[2], se[2], ll_noc, 'logit_rest')]:
        stat = 2 * (ll_full - red); p = float(chi2.sf(stat, 1))
        R[key] = dict(coef=float(coef), se=float(s_), odds_ratio=float(np.exp(coef)), lr=float(stat), p=p)
        say(f'6  {nm:<12} coef {coef:+.3f}  se {s_:.3f}  OR {np.exp(coef):.2f}  LR {stat:5.2f}  p {p:.4f}')
    if max(abs(w[1:])) > 10:
        say('6  warning: the two groups are separable here, so the coefficients, their standard '
            'errors and the odds ratios run away. The likelihood-ratio tests above are still '
            'readable; the coefficients are not.')

    json.dump(R, open(os.path.join(L['out'], 'report.json'), 'w'), indent=1)
    open(os.path.join(L['out'], 'report.txt'), 'w').write('\n'.join(lines) + '\n')
    print(f'   written to {L["out"]}')


if __name__ == '__main__':
    main()
