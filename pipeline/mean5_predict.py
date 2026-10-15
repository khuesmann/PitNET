"""Step m5  new slides + a model from step m4 -> one report per slide.

Scores every slide of an experiment with a model trained on another experiment. The new slides
need steps 1 (with --all-slides, as they have no labels), m2 and m3, run exactly as for the
training slides. The tumor rule, the labellers and the prompts are taken from the saved model,
not from the command line, so a slide is always summarised the way the model was trained.

Writes results/<experiment>/<slide file name>.txt per slide, and mean_predictions.csv with one row
per slide. If the experiment has a label sheet, the AUC on these slides is written to
mean_external_auc.txt, which is the number that tells whether the model carries over.

    python mean5_predict.py --root PROJECT -e NEW_SLIDES --trained-on TRAINING_EXPERIMENT
    python mean5_predict.py --root PROJECT -e NEW_SLIDES --model path/to/model.pkl
"""
import os, sys, csv, json, glob, time, pickle, argparse
import numpy as np
sys.path.insert(0, os.path.dirname(__file__))
from common import layout, add_project_args, experiments, read_labels, auc, SLIDE_EXT
from mean_common import mean_layout, slide_feature, nominal, TILE_MPP, TEMPLATES


def slide_file(L, key):
    for f in glob.glob(os.path.join(L['wsi'], key + '.*')):
        if f.lower().endswith(SLIDE_EXT): return os.path.basename(f)
    return key


def report(m, key, fname, v, info, tiling, p, z):
    meta, cv = m['meta'], m['cv']
    oof = np.array(m['oof_sorted']); pct = 100 * np.searchsorted(oof, p, side='right') / len(oof)
    calls = {o['threshold']: ('positive' if p >= o['threshold'] else 'negative') for o in cv['operating_points']}
    warn = []
    if info['fallback']:
        warn.append(f'only {info["tumor_tiles"]} tumor tiles, below {meta["min_tumor_tiles"]}: averaged over all '
                    f'{info["tiles"]} tiles, as the model does for such slides')
    elif info['tumor_tiles'] < 2 * meta['min_tumor_tiles']:
        warn.append(f'few tumor tiles ({info["tumor_tiles"]}); the average rests on little tissue')
    if info['tiles'] < 200: warn.append(f'few tissue tiles ({info["tiles"]})')
    mpp = tiling.get('mpp')
    if mpp is not None and nominal(mpp) != TILE_MPP:
        warn.append(f'scanned at {mpp:.3f} um/px, the tiles were rescaled to {TILE_MPP} um/px')
    if not tiling: warn.append('no done.json from step 1: tiles were supplied by hand')
    W = 24
    L = [f'slide                     {fname}',
         f'patient key               {key}',
         f'scored                    {time.strftime("%Y-%m-%d %H:%M")}', '',
         '-- slide']
    if tiling:
        L += [f'{"size (level 0)":{W}}  {tiling.get("width")} x {tiling.get("height")} px',
              f'{"resolution":{W}}  {mpp} um/px' if mpp is not None else f'{"resolution":{W}}  not recorded',
              f'{"tiles examined":{W}}  {tiling.get("tiles_examined")}']
    L += [f'{"tissue tiles":{W}}  {info["tiles"]}', '', '-- tissue labels (most likely class per tile)']
    for lab, counts in info['label_counts'].items():
        L.append(f'{lab:{W}}  ' + ', '.join(f'{c} {n}' for c, n in counts.items()))
    L += [f'{"tumor tiles by the vote":{W}}  {info["tumor_tiles"]} ({100 * info["tumor_tiles"] / max(info["tiles"], 1):.0f} %), '
          f'at least {meta["min_votes"]} of {len(meta["labellers"])} call the tile {"/".join(meta["tumor_classes"])}',
          f'{"averaged over":{W}}  ' + (f'all {info["tiles"]} tiles (fallback)' if info['fallback']
                                       else f'the {info["tumor_tiles"]} tumor tiles'),
          '', '-- prediction',
          f'{"score (log-odds)":{W}}  {z:+.3f}',
          f'{"probability":{W}}  {p:.3f}']
    for o in cv['operating_points']:
        L.append(f'{"call at " + format(o["threshold"], ".2f"):{W}}  {calls[o["threshold"]]}   '
                 f'(held-out sensitivity {o["sensitivity"]:.2f}, specificity {o["specificity"]:.2f} at this threshold)')
    L += [f'{"percentile in training":{W}}  {pct:.0f}  (share of the {m["n"]} training patients whose held-out '
          f'probability is at or below this one)',
          '', '-- model',
          f'{"trained on":{W}}  experiment {m["experiment"]}, {m["n"]} patients, {m["n_pos"]} positive, {m["created"]}',
          f'{"held-out AUC":{W}}  {cv["auc_mean"]:.3f} (sd {cv["auc_sd"]:.3f}) over {cv["repeats"]} repetitions of the '
          f'five-fold split, first repetition {cv["auc_first"]:.3f} [{cv["auc_first_ci"][0]:.2f}, {cv["auc_first_ci"][1]:.2f}]',
          f'{"classifier":{W}}  standardisation + logistic regression, L2, C = {m["C"]:g}',
          f'{"input":{W}}  mean UNI2-h embedding at 0.50 um/px, 1536-D',
          '', '-- warnings'] + ([f'  {w}' for w in warn] or ['  none'])
    L += ['', f'-- prompts ({meta["prompts_sha"]}), each description in the templates ' +
          ' | '.join(t.replace('CLASSNAME', '<description>') for t in TEMPLATES)]
    for c in meta['classes']:
        L.append(f'{c + (" (tumor)" if c in meta["tumor_classes"] else ""):{W}}  ' + '; '.join(meta['descriptions'][c]))
    L += ['', 'The probability is a statement about this slide relative to the training cohort. It is not a',
          'diagnosis, and its calibration holds only for slides prepared and scanned like the training slides.']
    return '\n'.join(L) + '\n'


def main():
    ap = argparse.ArgumentParser()
    add_project_args(ap)
    ap.add_argument('--trained-on', default=None, help='the experiment whose step m4 model to use')
    ap.add_argument('--model', default=None, help='path to a model.pkl, instead of --trained-on')
    a = ap.parse_args()
    if bool(a.trained_on) == bool(a.model): raise SystemExit('give exactly one of --trained-on and --model')
    path = a.model or os.path.join(mean_layout(layout(a.root, a.trained_on))['model'], 'model.pkl')
    if not os.path.exists(path):
        raise SystemExit(f'no model at {path}. Train one first: mean4_train.py on a labelled experiment.')
    m = pickle.load(open(path, 'rb')); meta = m['meta']
    print(f'model from experiment {m["experiment"]}, {m["n"]} patients, held-out AUC {m["cv"]["auc_mean"]:.3f}')
    for exp in experiments(a.root, a.experiment):
        if exp == m['experiment']:
            print(f'skip {exp}: the model was trained on it, its held-out numbers are in mean_cohort.csv'); continue
        L = layout(a.root, exp); M = mean_layout(L); os.makedirs(L['out'], exist_ok=True)
        print(f'experiment {exp}')
        rows = []
        for d in sorted(glob.glob(os.path.join(L['tiles'], '*'))):
            key = os.path.basename(d)
            need = [os.path.join(M['emb'], key + '.npz')] + [os.path.join(M['zs'], n, key + '.npz') for n in meta['labellers']]
            miss = [os.path.relpath(f, L['work']) for f in need if not os.path.exists(f)]
            if miss: print(f'  skip {key}: missing {", ".join(miss)}'); continue
            for n, f in zip(meta['labellers'], need[1:]):
                if str(np.load(f, allow_pickle=True)['prompts_sha']) != meta['prompts_sha']:
                    raise SystemExit(f'{key}: {n} labels were made with other prompts than the model was trained '
                                     f'with ({meta["prompts_sha"]}). Restore that prompts.csv and rerun step m3.')
            v, info = slide_feature(L, M, key, meta)
            x = np.asarray(v, np.float32).astype(np.float64)[None]
            z = float(m['pipeline'].decision_function(x)[0]); p = float(m['pipeline'].predict_proba(x)[0, 1])
            done = os.path.join(d, 'done.json'); tiling = json.load(open(done)) if os.path.exists(done) else {}
            fname = slide_file(L, key)
            open(os.path.join(L['out'], os.path.splitext(fname)[0] + '.txt'), 'w').write(
                report(m, key, fname, v, info, tiling, p, z))
            rows.append(dict(slide=key, file=fname, tiles=info['tiles'], tumor_tiles=info['tumor_tiles'],
                             fallback=int(info['fallback']), score=round(z, 4), probability=round(p, 4)))
            print(f'  {key}: p = {p:.3f}, {info["tumor_tiles"]} tumor tiles of {info["tiles"]}', flush=True)
        if not rows: continue
        with open(os.path.join(L['out'], 'mean_predictions.csv'), 'w', newline='') as h:
            w = csv.DictWriter(h, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
        external(L, rows, m)
    print('STEP M5 DONE')


def external(L, rows, m):
    """The AUC on the new slides, when they come with labels."""
    try:
        lab = read_labels(L)
    except SystemExit:
        return
    r = [x for x in rows if x['slide'] in lab]
    y = np.array([lab[x['slide']] for x in r]); p = np.array([x['probability'] for x in r])
    if len(r) < 10 or y.min() == y.max(): return
    rng = np.random.default_rng(0); b = []
    for _ in range(2000):
        i = rng.integers(0, len(y), len(y))
        if 0 < y[i].sum() < len(i): b.append(auc(p[i], y[i]))
    lo, hi = np.percentile(b, [2.5, 97.5])
    txt = (f'AUC on {len(r)} labelled slides of experiment {L["experiment"]} ({int(y.sum())} positive), scored by the '
           f'model trained on {m["experiment"]}: {auc(p, y):.3f} [{lo:.2f}, {hi:.2f}]\n'
           f'held-out AUC on the training cohort, for comparison: {m["cv"]["auc_mean"]:.3f}\n')
    open(os.path.join(L['out'], 'mean_external_auc.txt'), 'w').write(txt); print('  ' + txt.splitlines()[0])


if __name__ == '__main__':
    main()
