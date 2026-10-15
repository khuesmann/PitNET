"""Shared pieces of the mean-embedding model (steps m2 to m5).

The model in one paragraph: every tissue tile of a slide is labelled zero-shot by three
vision-language models (CONCH v1, KEEP, MUSK). A tile counts as tumor when at least two of the
three call it so. The slide becomes one vector, the mean UNI2 embedding of its tumor tiles taken
at 0.50 um per pixel, or of all its tiles when fewer than MIN_TUMOR_TILES are tumor. A logistic
regression with an L2 penalty on that vector gives the probability. Nothing else is trained.
"""
import os, csv, json, hashlib, glob, urllib.request
import numpy as np

EMB_MPP          = 0.50    # the embedding sees 224 px at this resolution, 112 um of tissue
EMB_PX           = 224
TILE_MPP         = 0.25    # the resolution the tiles and the labellers work at, 256 px = 64 um
MPP_TOLERANCE    = 0.05    # scanners report 0.2505 for a nominal 0.25; within 5 % counts as nominal
MIN_TUMOR_TILES  = 64      # fewer tumor tiles than this and the slide is averaged over all its tiles
LABELLERS        = ('conch', 'keep', 'musk')
MIN_VOTES        = 2       # of the three labellers
CS               = np.logspace(-5, 1, 13)            # inverse L2 strengths searched by inner CV
SEEDS            = [1337] + list(range(1, 15))       # 15 repetitions of the five-fold split
TEMPLATES        = ['CLASSNAME.', 'an image of CLASSNAME.', 'a photomicrograph of CLASSNAME.',
                    'an H&E image of CLASSNAME.', 'histopathology image of CLASSNAME.']
HF_REPOS         = dict(uni2='MahmoodLab/UNI2-h', conch='MahmoodLab/conch',
                        keep='Astaxanthin/KEEP', musk='xiangjx/musk')

# The prompts our own labels were made with. Written to <project>/prompts.csv on first use, where
# they can be edited. tumor = yes marks the class(es) that count as tumor in the vote.
DEFAULT_PROMPTS = [
    ('adenoma', 'pituitary adenoma', 'yes'),
    ('adenoma', 'pituitary neuroendocrine tumor', 'yes'),
    ('adenoma', 'adenoma tumor tissue', 'yes'),
    ('adenoma', 'sheets of monomorphic neuroendocrine tumor cells', 'yes'),
    ('adenoma', 'uniform round tumor cells with stippled salt-and-pepper chromatin', 'yes'),
    ('adenoma', 'densely packed monotonous tumor cells', 'yes'),
    ('normal', 'normal anterior pituitary gland', 'no'),
    ('normal', 'normal adenohypophysis', 'no'),
    ('normal', 'normal pituitary tissue with acinar pattern and reticulin network', 'no'),
    ('blood', 'blood', 'no'),
    ('blood', 'hemorrhage', 'no'),
    ('blood', 'red blood cells', 'no'),
    ('stroma', 'fibrous connective tissue', 'no'),
    ('stroma', 'dura mater', 'no'),
    ('stroma', 'fibrous capsule', 'no'),
    ('stroma', 'collagenous stroma', 'no'),
    ('necrosis', 'necrosis', 'no'),
    ('necrosis', 'necrotic tissue', 'no'),
    ('necrosis', 'coagulative necrosis', 'no'),
    ('artefact', 'tissue folding artifact', 'no'),
    ('artefact', 'crushed tissue artifact', 'no'),
    ('artefact', 'smeared crush artifact', 'no'),
]


def mean_layout(L):
    """The folders the mean model adds to an experiment's layout (common.layout)."""
    w = L['work']
    return dict(emb=os.path.join(w, 'emb050'), zs=os.path.join(w, 'zeroshot'),
                model=os.path.join(w, 'mean_model'), check=os.path.join(L['out'], 'label_check'))


# ------------------------------------------------------------------ prompts
def prompts_path(root):
    return os.path.join(root, 'prompts.csv')


def read_prompts(root):
    """-> (classes in file order, {class: [descriptions]}, set of tumor classes, sha1 of the table).

    <project>/prompts.csv with the columns class, description, tumor. Written with our pituitary
    prompts when it does not exist yet, so a new project always starts from a working table."""
    f = prompts_path(root)
    if not os.path.exists(f):
        with open(f, 'w', newline='') as h:
            w = csv.writer(h); w.writerow(['class', 'description', 'tumor']); w.writerows(DEFAULT_PROMPTS)
        print(f'wrote the default prompts to {f}; edit it to describe your own tissue')
    classes, desc, tumor = [], {}, set()
    with open(f, newline='') as h:
        rows = list(csv.DictReader(h))
    if not rows or not {'class', 'description', 'tumor'} <= {k.strip().lower() for k in rows[0]}:
        raise SystemExit(f'{f} needs the columns class, description, tumor')
    for r in rows:
        r = {k.strip().lower(): (v or '').strip() for k, v in r.items()}
        c, d, t = r['class'], r['description'], r['tumor'].lower()
        if not c or not d: continue
        if c not in desc: classes.append(c); desc[c] = []
        desc[c].append(d)
        if t in ('yes', 'y', '1', 'true'): tumor.add(c)
        elif t not in ('no', 'n', '0', 'false', ''):
            raise SystemExit(f'{f}: cannot read tumor = "{r["tumor"]}" for class {c}; write yes or no')
    if len(classes) < 2: raise SystemExit(f'{f} needs at least two classes')
    if not tumor: raise SystemExit(f'{f} marks no class with tumor = yes; the vote needs one')
    sha = hashlib.sha1(json.dumps([classes, desc, sorted(tumor), TEMPLATES]).encode()).hexdigest()[:12]
    return classes, desc, tumor, sha


# ------------------------------------------------------------------ Hugging Face
def hf_setup(token=None):
    """Use --hf-token or HF_TOKEN. The token stays in this process, it is never written anywhere."""
    if token: os.environ['HF_TOKEN'] = token


def check_access(names):
    """Fail early, before hours of tiling, when a gated model is out of reach."""
    if os.environ.get('HF_HUB_OFFLINE') == '1':
        return
    from huggingface_hub import auth_check        # needs huggingface_hub >= 0.24
    missing = []
    for n in names:
        repo = HF_REPOS[n]
        try:
            auth_check(repo)
        except Exception as e:
            missing.append(f'  {n}: {repo} ({type(e).__name__})')
    if missing:
        raise SystemExit('no access to\n' + '\n'.join(missing) +
                         '\nAccept the terms on each model page with your Hugging Face account and pass '
                         'that account\'s token with --hf-token or HF_TOKEN.')


# ------------------------------------------------------------------ resolution
def slide_mpp(slide, override=None):
    """Micrometres per level-0 pixel, from the slide's metadata unless overridden."""
    if override: return float(override)
    p = slide.properties
    for k in ('openslide.mpp-x', 'aperio.MPP'):
        if k in p:
            try: return float(p[k])
            except ValueError: pass
    raise SystemExit('the slide carries no resolution in its metadata; pass --mpp')


def nominal(mpp):
    """A resolution within MPP_TOLERANCE of TILE_MPP is treated as exactly TILE_MPP, so that a
    scanner reporting 0.2506 cuts the same 256 px tiles as one reporting 0.25."""
    return TILE_MPP if abs(mpp - TILE_MPP) / TILE_MPP < MPP_TOLERANCE else mpp


# ------------------------------------------------------------------ per-slide features
def tile_names(d):
    return sorted(f for f in os.listdir(d) if f.endswith('.png'))


def tumor_mask(zs_dir, key, labellers, tumor_classes, min_votes):
    """-> (tile names, boolean tumor mask, {labeller: per-class tile counts}).

    A tile is tumor for a labeller when its most likely class is a tumor class, and tumor for the
    slide when at least min_votes labellers say so."""
    votes, tiles, counts = 0, None, {}
    for m in labellers:
        z = np.load(os.path.join(zs_dir, m, key + '.npz'), allow_pickle=True)
        if tiles is None: tiles = z['tiles']
        elif not np.array_equal(tiles, z['tiles']):
            raise SystemExit(f'{key}: {m} labelled a different tile list than {labellers[0]}; rerun step m3')
        cls = [str(c) for c in z['classes']]; top = z['probs'].argmax(1)
        votes = votes + np.isin(top, [cls.index(c) for c in tumor_classes])
        counts[m] = {c: int((top == i).sum()) for i, c in enumerate(cls)}
    return tiles, votes >= min_votes, counts


def slide_feature(L, M, key, meta):
    """The vector the classifier sees for one slide, plus everything the report says about it."""
    e = np.load(os.path.join(M['emb'], key + '.npz'), allow_pickle=True)
    tiles, tum, counts = tumor_mask(M['zs'], key, meta['labellers'], meta['tumor_classes'], meta['min_votes'])
    if not np.array_equal(tiles, e['tiles']):
        raise SystemExit(f'{key}: embeddings and labels cover different tiles; rerun steps m2 and m3')
    x = e['emb'].astype(np.float64)
    n_t = int(tum.sum()); fallback = n_t < meta['min_tumor_tiles']
    v = x.mean(0) if fallback else x[tum].mean(0)
    return v, dict(tiles=len(tiles), tumor_tiles=n_t, fallback=bool(fallback), label_counts=counts)


def conch_texts(tokenizer, texts):
    """Prompts as CONCH was trained to read them.

    CONCH's tokenizer marks a word that follows a space with a prefix, and during training the first
    word of a caption carried that prefix too. transformers 4.36 reproduces this, newer
    versions (tested: 4.57) do not, so "pituitary adenoma." starts with another token, every class
    vector moves, and about one tile in ten changes its label without any error. A leading space
    restores the trained tokens under both behaviours; it is added only where the tokenizer leaves
    the first word unmarked, so the ids are the same whichever version is installed."""
    marked = tokenizer.convert_ids_to_tokens(tokenizer('a')['input_ids'])[1].startswith('\u0120')
    return list(texts) if marked else [' ' + t for t in texts]


MUSK_SPM = ('https://raw.githubusercontent.com/lilab-stanford/MUSK/714b666969c1911e5efe70d991140a21030f4ef3/'
            'musk/models/tokenizer.spm',
            '6f5e2fefcf793761a76a6bfb8ad35489f9c203b25557673284b6d032f41043f4')


def musk_tokenizer_file():
    """MUSK's sentencepiece file. A pip install from git leaves it out of the package (only an
    editable install has it), so it is fetched once from the pinned commit and checked by hash."""
    from musk import utils
    f = os.path.join(os.path.dirname(utils.__file__), 'models', 'tokenizer.spm')
    if os.path.exists(f): return f
    f = os.path.join(os.environ.get('HF_HOME', os.path.expanduser('~/.cache/huggingface')), 'musk', 'tokenizer.spm')
    if not os.path.exists(f):
        os.makedirs(os.path.dirname(f), exist_ok=True)
        urllib.request.urlretrieve(MUSK_SPM[0], f + '.tmp'); os.replace(f + '.tmp', f)
    if hashlib.sha256(open(f, 'rb').read()).hexdigest() != MUSK_SPM[1]:
        raise SystemExit(f'{f} is not the MUSK tokenizer of the pinned commit; delete it and rerun')
    return f
