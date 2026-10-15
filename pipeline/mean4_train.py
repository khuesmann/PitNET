"""Step m4  labelled slides -> cross-validated AUC and a saved model.

Each slide becomes one 1536-D vector: the mean of its 0.50 um/px UNI2 embeddings (step m2) over
the tiles that at least two of the three labellers call tumor (step m3), or over all its tiles
when fewer than 64 are. The classifier is a standardisation followed by a logistic regression
with an L2 penalty. Its strength is chosen by a five-fold cross-validation on the training
patients alone, scored by AUC.

How good it is, is measured first and on held-out patients only: the five-fold split is repeated
15 times with different random assignments of patients to folds, and every patient is scored by a
model that did not see them. Then one final model is fitted on all patients and saved for step m5.

Writes work/<experiment>/mean_model/model.pkl and results/<experiment>/
    mean_training_report.txt   the numbers, in words
    mean_cohort.csv            per patient: label, tiles, tumor tiles, fallback, held-out probability

    python mean4_train.py --root PROJECT [-e EXPERIMENT] [--repeats 15] [--jobs 4]
"""
import os, sys, csv, json, time, pickle, argparse, platform
import numpy as np
sys.path.insert(0, os.path.dirname(__file__))
from common import layout, add_project_args, experiments, read_labels, stratified_folds, auc
from mean_common import mean_layout, read_prompts, prompts_path, slide_feature, \
    LABELLERS, MIN_VOTES, MIN_TUMOR_TILES, CS, SEEDS


def classifier():
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler
    from sklearn.linear_model import LogisticRegression
    return make_pipeline(StandardScaler(), LogisticRegression(penalty='l2', max_iter=5000))


def fit(X, y, seed, jobs):
    """Penalty strength by an inner stratified five-fold CV on (X, y) alone, then refit on all of it."""
    from sklearn.model_selection import GridSearchCV, StratifiedKFold
    return GridSearchCV(classifier(), {'logisticregression__C': CS}, scoring='roc_auc', n_jobs=jobs,
                        cv=StratifiedKFold(5, shuffle=True, random_state=seed)).fit(X, y)


def boot_ci(p, y, reps=2000, seed=0):
    rng = np.random.default_rng(seed); v = []
    for _ in range(reps):
        i = rng.integers(0, len(y), len(y))
        if 0 < y[i].sum() < len(i): v.append(auc(p[i], y[i]))
    return np.percentile(v, [2.5, 97.5])


def operating_point(p, y, t):
    c = p >= t
    return dict(threshold=float(t), sensitivity=float(c[y == 1].mean()), specificity=float((~c[y == 0]).mean()),
                accuracy=float((c == (y == 1)).mean()))


def main():
    ap = argparse.ArgumentParser()
    add_project_args(ap)
    ap.add_argument('--labellers', default=','.join(LABELLERS))
    ap.add_argument('--min-votes', type=int, default=MIN_VOTES)
    ap.add_argument('--min-tumor-tiles', type=int, default=MIN_TUMOR_TILES)
    ap.add_argument('--repeats', type=int, default=len(SEEDS), help='repetitions of the five-fold split, at most 15')
    ap.add_argument('--jobs', type=int, default=1, help='parallel fits inside the penalty search')
    a = ap.parse_args()
    names = [n.strip() for n in a.labellers.split(',') if n.strip()]
    if a.min_votes > len(names): raise SystemExit('--min-votes is larger than the number of labellers')
    classes, desc, tumor, sha = read_prompts(a.root)
    meta = dict(labellers=names, min_votes=a.min_votes, min_tumor_tiles=a.min_tumor_tiles,
                tumor_classes=sorted(tumor), classes=classes, descriptions=desc, prompts_sha=sha)
    if names != list(LABELLERS) or a.min_votes != MIN_VOTES:
        print(f'note: tumor = at least {a.min_votes} of {names}, which is not the published rule (2 of 3)')
    for exp in experiments(a.root, a.experiment):
        run(exp, a, meta)
    print('STEP M4 DONE')


def run(exp, a, meta):
    L = layout(a.root, exp); M = mean_layout(L)
    os.makedirs(M['model'], exist_ok=True); os.makedirs(L['out'], exist_ok=True)
    labels = read_labels(L)
    keys, X, info = [], [], {}
    for key in sorted(labels):
        need = [os.path.join(M['emb'], key + '.npz')] + [os.path.join(M['zs'], m, key + '.npz') for m in meta['labellers']]
        miss = [os.path.relpath(f, L['work']) for f in need if not os.path.exists(f)]
        if miss: print(f'  skip {key}: missing {", ".join(miss)}'); continue
        for m in meta['labellers']:
            if str(np.load(need[1 + meta['labellers'].index(m)], allow_pickle=True)['prompts_sha']) != meta['prompts_sha']:
                raise SystemExit(f'{key}: {m} labels were made with other prompts than {prompts_path(a.root)}; rerun step m3')
        v, info[key] = slide_feature(L, M, key, meta)
        keys.append(key); X.append(v)
    if len(keys) < 20: raise SystemExit(f'{exp}: only {len(keys)} usable patients, too few to train and test')
    X = np.array(X, np.float32).astype(np.float64)      # stored as float32, as the published run
    y = np.array([labels[k] for k in keys])
    if min(y.sum(), len(y) - y.sum()) < 5: raise SystemExit(f'{exp}: fewer than 5 patients in one class')
    lab = dict(zip(keys, y.tolist()))
    print(f'experiment {exp}: {len(keys)} patients, {int(y.sum())} positive, '
          f'{sum(i["fallback"] for i in info.values())} averaged over all tiles (fewer than {meta["min_tumor_tiles"]} tumor)')

    # ---- held-out evaluation: 15 x five-fold, every patient scored by a model that never saw them
    t0 = time.time(); seeds = SEEDS[:max(1, min(a.repeats, len(SEEDS)))]
    P = np.zeros((len(seeds), len(keys))); per_rep, perfold = [], []
    for r, seed in enumerate(seeds):
        fo = stratified_folds(keys, lab, 5, seed); fold = np.array([fo[k] for k in keys])
        for k in range(5):
            tr, te = fold != k, fold == k
            P[r, te] = fit(X[tr], y[tr], seed * 100 + k, a.jobs).predict_proba(X[te])[:, 1]
            perfold.append(auc(P[r, te], y[te]))
        per_rep.append(auc(P[r], y))
        print(f'  repetition {r + 1}/{len(seeds)}: AUC {per_rep[-1]:.3f}', flush=True)
    per_rep = np.array(per_rep); ci = boot_ci(P[0], y)
    base = float(y.mean()); pooled_p, pooled_y = P.ravel(), np.tile(y, len(seeds))
    ops = [operating_point(pooled_p, pooled_y, t) for t in (0.5, base)]

    # ---- the final model, on every patient
    final = fit(X, y, 0, a.jobs)
    C = float(final.best_params_['logisticregression__C'])
    cv = dict(repeats=len(seeds), seeds=seeds, auc_mean=float(per_rep.mean()), auc_sd=float(per_rep.std(ddof=1)) if len(seeds) > 1 else 0.0,
              auc_min=float(per_rep.min()), auc_max=float(per_rep.max()), auc_first=float(per_rep[0]),
              auc_first_ci=[float(ci[0]), float(ci[1])], auc_within_fold=float(np.mean(perfold)), operating_points=ops)
    oof = P.mean(0)
    model = dict(pipeline=final.best_estimator_, C=C, meta=meta, experiment=exp, n=len(keys), n_pos=int(y.sum()),
                 base_rate=base, cv=cv, oof_sorted=np.sort(oof).tolist(), created=time.strftime('%Y-%m-%d %H:%M'),
                 versions=dict(python=platform.python_version(), sklearn=__import__('sklearn').__version__,
                               numpy=np.__version__))
    pickle.dump(model, open(os.path.join(M['model'], 'model.pkl'), 'wb'))

    with open(os.path.join(L['out'], 'mean_cohort.csv'), 'w', newline='') as h:
        w = csv.writer(h); w.writerow(['slide', 'label', 'tiles', 'tumor_tiles', 'fallback', 'heldout_probability'])
        for i, k in enumerate(keys):
            w.writerow([k, int(y[i]), info[k]['tiles'], info[k]['tumor_tiles'], int(info[k]['fallback']), f'{oof[i]:.4f}'])
    write_report(os.path.join(L['out'], 'mean_training_report.txt'), model, info, time.time() - t0)
    print(f'  AUC {cv["auc_mean"]:.3f} (sd {cv["auc_sd"]:.3f}) over {len(seeds)} repetitions, final C {C:g}')
    print(f'  model saved to {os.path.join(M["model"], "model.pkl")}')


def write_report(f, m, info, secs):
    cv, meta = m['cv'], m['meta']; ops = cv['operating_points']
    n_t = np.array([i['tumor_tiles'] for i in info.values()]); n_a = np.array([i['tiles'] for i in info.values()])
    L = [f'Mean-embedding model, experiment {m["experiment"]}, trained {m["created"]}', '',
         f'patients                               {m["n"]}, of them positive {m["n_pos"]} ({100 * m["base_rate"]:.0f} %)',
         f'tissue tiles per slide, median         {int(np.median(n_a))} (range {n_a.min()}-{n_a.max()})',
         f'tumor tiles per slide, median          {int(np.median(n_t))} (range {n_t.min()}-{n_t.max()})',
         f'slides averaged over all tiles         {sum(i["fallback"] for i in info.values())} (fewer than {meta["min_tumor_tiles"]} tumor tiles)',
         f'tumor rule                             at least {meta["min_votes"]} of {", ".join(meta["labellers"])} call the tile {"/".join(meta["tumor_classes"])}',
         '',
         'Held-out performance (every patient scored by a model that did not see them)',
         f'AUC, mean over {cv["repeats"]} repetitions of the five-fold split   {cv["auc_mean"]:.3f} (sd {cv["auc_sd"]:.3f}, range {cv["auc_min"]:.3f}-{cv["auc_max"]:.3f})',
         f'AUC, first repetition with 95 % bootstrap interval     {cv["auc_first"]:.3f} [{cv["auc_first_ci"][0]:.2f}, {cv["auc_first_ci"][1]:.2f}]',
         f'AUC within folds, mean                                 {cv["auc_within_fold"]:.3f}',
         '']
    for o, name in zip(ops, ('0.5', 'the base rate')):
        L.append(f'at a threshold of {name} ({o["threshold"]:.2f}): sensitivity {o["sensitivity"]:.2f}, '
                 f'specificity {o["specificity"]:.2f}, accuracy {o["accuracy"]:.2f}')
    L += ['', f'Final model: fitted on all {m["n"]} patients, L2 strength C = {m["C"]:g} chosen by five-fold CV',
          f'prompts {meta["prompts_sha"]}, {len(meta["classes"])} classes: {", ".join(meta["classes"])}',
          f'run time {secs / 60:.1f} min', '',
          'If settings (prompts, tumor rule, tiles) were changed after looking at this AUC, it is',
          'optimistic. Slides from another centre, scored with step m5, are the test that settles it.']
    open(f, 'w').write('\n'.join(L) + '\n')


if __name__ == '__main__':
    main()
