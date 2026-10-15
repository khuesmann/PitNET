"""Shared pieces: folder layout, label sheet, tissue rule, the attention head."""
import os, json, glob, re
import numpy as np

TILE_PX      = 256      # tile size in level-0 pixels
ENCODER_PX   = 224      # centre crop fed to the encoder
TISSUE_FRAC  = 0.60     # at least this share of a tile's pixels must look like tissue
SAT_MIN      = 0.13     # HSV saturation floor for a tissue pixel
VAL_MAX      = 235      # a tissue pixel must be darker than this (0..255)
STD_MIN      = 6.0      # gray-level standard deviation floor for the whole tile
CLASSES      = ['adenoma', 'normal', 'blood', 'stroma', 'necrosis', 'artefact']
SLIDE_EXT    = ('.svs', '.ndpi', '.tif', '.tiff', '.mrxs', '.scn', '.bif')


def layout(root, exp):
    """Every path the pipeline uses, for one experiment inside one project root.

        wsi/<exp>/<patient>.svs        the slides, one file per patient (optional)
        tiles/<exp>/<patient>/*.png    the tiles, either cut by step 1 or brought by the user
        labels/<exp>.csv               the spreadsheet for this experiment
        work/<exp>/...                 everything the pipeline derives
        results/<exp>/...              the report and the maps
    """
    j = lambda *p: os.path.join(root, *p)
    return dict(root=root, experiment=exp, labels=j('labels'),
                wsi=j('wsi', exp), tiles=j('tiles', exp), work=j('work', exp),
                emb=j('work', exp, 'embeddings'), conch=j('work', exp, 'conch'),
                folds=j('work', exp, 'folds'), scores=j('work', exp, 'scores'),
                out=j('results', exp), maps=j('results', exp, 'maps'))


def add_project_args(ap):
    """The two arguments every step takes."""
    ap.add_argument('--root', required=True, help='the project folder holding wsi/, tiles/ and labels/')
    ap.add_argument('--experiment', '-e', default=None,
                    help="which experiment to run; 'all' for every one. Omit when there is only one.")


def experiments(root, wanted=None):
    """The experiment names to work on: the subfolders of wsi/, tiles/ and work/."""
    found = set()
    for d in ('wsi', 'tiles', 'work'):
        p = os.path.join(root, d)
        if os.path.isdir(p):
            found |= {n for n in os.listdir(p) if os.path.isdir(os.path.join(p, n)) and not n.startswith('.')}
    found = sorted(found)
    if wanted and wanted != 'all':
        if wanted not in found:
            raise SystemExit(f'no experiment {wanted!r} in {root}; found {found or "none"}')
        return [wanted]
    if not found:
        raise SystemExit(f'{root} holds no experiment: expected wsi/<experiment>/ or tiles/<experiment>/')
    if wanted == 'all' or len(found) == 1:
        return found
    raise SystemExit(f'{root} holds several experiments {found}; pick one with --experiment or pass --experiment all')


def read_labels(L):
    """The spreadsheet of one experiment. Needs a slide column and a proliferative column.

    slide          name of the patient, matching the slide file or the tile folder
    proliferative  1 if the Ki-67 finding is at or above the threshold, else 0

    Looked for as labels/<experiment>.{xlsx,xls,csv,tsv}, or, if the project has only one
    spreadsheet in labels/, that one.
    """
    import pandas as pd
    exts = ('.xlsx', '.xls', '.csv', '.tsv')
    named = [f for f in glob.glob(os.path.join(L['labels'], L['experiment'] + '.*')) if f.lower().endswith(exts)]
    if named:
        f = named[0]
    else:
        files = [f for f in glob.glob(os.path.join(L['labels'], '*')) if f.lower().endswith(exts)]
        if len(files) != 1:
            raise SystemExit(f'expected {L["labels"]}/{L["experiment"]}.csv (or .xlsx), '
                             f'or a single spreadsheet in {L["labels"]}/; found {len(files)} files there')
        f = files[0]
    df = pd.read_csv(f, sep=None, engine='python') if f.lower().endswith(('.csv', '.tsv')) \
         else pd.read_excel(f)
    cols = {c.strip().lower(): c for c in df.columns}
    def pick(*names):
        for n in names:
            if n in cols: return cols[n]
        raise SystemExit(f'{os.path.basename(f)} needs a column named one of {names}, has {list(df.columns)}')
    cs, cy = pick('slide', 'filename', 'file', 'case'), pick('proliferative', 'label', 'target', 'y')
    out = {}
    for _, r in df.iterrows():
        key = os.path.splitext(str(r[cs]).strip())[0]
        v = str(r[cy]).strip().lower()
        if v in ('1', 'yes', 'true', 'high', 'proliferative', 'b'): out[key] = 1
        elif v in ('0', 'no', 'false', 'low', 'non-proliferative', 'a'): out[key] = 0
        else: raise SystemExit(f'slide {key}: cannot read "{r[cy]}" as 0 or 1')
    if not out: raise SystemExit('the spreadsheet produced no usable rows')
    return out


def is_tissue(rgb):
    """The fixed rule that decides whether a tile is kept. Nothing here is learned."""
    a = np.asarray(rgb, dtype=np.float32)
    mx, mn = a.max(2), a.min(2)
    sat = np.where(mx > 0, (mx - mn) / np.maximum(mx, 1e-6), 0.0)
    keep = (sat > SAT_MIN) & (mx < VAL_MAX)
    gray = a.mean(2)
    return keep.mean() >= TISSUE_FRAC and gray.std() >= STD_MIN


class GatedAttentionMIL:
    """CLAM-style single-branch gated attention pooling (Ilse et al. 2018).

    h = W x ; e = w^T (tanh(V h) * sigm(U h)) ; a = softmax(e) ; z = sum_i a_i h_i ; logits = C z
    """
    def __init__(self, d=1536, n_out=2, hidden=256, attn=128, dropout=0.3):
        import torch.nn as nn
        self.net = nn.ModuleDict({
            'proj': nn.Sequential(nn.LayerNorm(d), nn.Linear(d, hidden), nn.ELU(), nn.Dropout(dropout)),
            'V': nn.Sequential(nn.Linear(hidden, attn), nn.Tanh()),
            'U': nn.Sequential(nn.Linear(hidden, attn), nn.Sigmoid()),
            'w': nn.Linear(attn, 1),
            'cls': nn.Sequential(nn.Dropout(dropout), nn.Linear(hidden, n_out))})

    def __call__(self, x):
        import torch
        h = self.net['proj'](x)
        e = self.net['w'](self.net['V'](h) * self.net['U'](h)).squeeze(-1)
        a = torch.softmax(e, 0)
        z = (a.unsqueeze(-1) * h).sum(0)
        return self.net['cls'](z), a

    def per_tile(self, x):
        """The second pass used for the maps: one tile at a time, bypassing the pooling."""
        import torch
        with torch.no_grad():
            h = self.net['proj'](x)
            o = self.net['cls'](h)
        return (o[:, 1] - o[:, 0]).numpy()


def stratified_folds(keys, labels, n_folds, seed=1337):
    import random
    rng = random.Random(seed); fold = {}
    for lab in sorted(set(labels.values())):
        k = sorted([x for x in keys if labels[x] == lab]); rng.shuffle(k)
        for i, x in enumerate(k): fold[x] = i % n_folds
    return fold


def auc(v, y):
    """Area under the ROC curve, by the rank (Mann-Whitney U) identity.

    Equal to the share of positive/negative pairs the values order correctly,
    counting a pair with two equal values as half. That half is why the ranks
    have to be midranks: plain argsort ranks would break a tie arbitrarily and
    score it as a whole win or a whole loss. Our own scores are continuous and
    carry no ties, so this changes none of the reported numbers, but coarse or
    rounded inputs from elsewhere would be scored wrongly without it.
    """
    from scipy.stats import rankdata
    v = np.asarray(v, float); y = np.asarray(y, bool)
    n1 = y.sum(); n0 = len(y) - n1
    if n1 == 0 or n0 == 0: return float('nan')
    r = rankdata(v)                      # midranks: tied values share their average rank
    return float((r[y].sum() - n1 * (n1 + 1) / 2) / (n1 * n0))


def boot_ci(fn, n, reps=2000, seed=0):
    rng = np.random.default_rng(seed); vals = []
    for _ in range(reps):
        idx = rng.integers(0, n, n)
        v = fn(idx)
        if v == v: vals.append(v)
    return float(np.percentile(vals, 2.5)), float(np.percentile(vals, 97.5))
