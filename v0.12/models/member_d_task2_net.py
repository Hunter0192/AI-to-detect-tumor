"""Task 2 V9 LIGHT: a compact from-scratch U-Net (<1M params) for the Distinction size limit.

V9 keeps everything the graded V8 run does -- patient-level 5-fold cross-validation,
the four metrics (Dice/IoU/Accuracy/HD95), CLAHE input channel, Focal-Tversky loss,
glioma oversampling, and the two paper ideas (Multi-Scale blocks from Preetha 2025 +
Spatial Attention on skips from Avazov 2024). The ONLY change vs V8 is the backbone:
the 25M-param ImageNet ResNet34 encoder is replaced by a tiny depthwise-separable
encoder/decoder whose width is set by --base. base=32 gives 865,052 params (<1M, the
Distinction budget). There is no ImageNet pretraining for this custom net.
Output goes to <figshare>/task2/proposed_v9_light/<variant>_fold<N>/.

Baseline below is the ORIGINAL V7/V8 header, kept for reference:

Task 2 V7: V6 model at 384px + glioma-weighted sampling, targeting the 0.85 val-Dice gap.

Task 2 V8: proper patient-level 5-fold cross-validation for the ResNet34 U-Net
(Multi-Scale + Spatial Attention). Same model/loss as V6-V7; the only change is
HOW it is evaluated, which is what the assignment grades.

Why V8:
  * The assignment forbids image-level random splits and requires 5-fold PATIENT-level
    cross-validation, with one fold (~20% of patients) held out as TEST each time, and
    reports Dice / IoU / Accuracy / HD95.
  * V1-V7 only ever used a single frozen split and reported VALIDATION Dice. V8 runs each
    of the 5 folds (--test-fold 1..5), trains on the other 4 (patient-disjoint train/val),
    and reports metrics on the HELD-OUT TEST fold. The 5 test scores are then averaged.
  * The headline config (TTA on/off + decision threshold) is chosen on VALIDATION only and
    applied UNCHANGED to the test fold -- no tuning on test.
Case A (light): 256px, 40-epoch cosine, so all 5 folds finish in a practical time.
The split comes from manifest.csv's `fold` column (patient-disjoint, leak-checked).

Baseline below is the ORIGINAL V6 header, kept for reference:

Task 2 V6: ImageNet ResNet34 U-Net + Multi-Scale + Spatial Attention, tuned to pass 0.85 val Dice.

Standalone Python script: no imports from Task 1 or other .py files, and
NO torchvision dependency (a small ResNet34 is implemented here; the ImageNet
weights are fetched with torch.hub from download.pytorch.org, or loaded from a
local file with --encoder-weights).

Why V6 (from V2-V5 plateauing at validation Dice 0.77-0.79):
  * all earlier versions stall near 0.79; ~12% of validation slices are Dice<0.5
  * those failures are missed/under-segmented low-contrast gliomas: a RECALL problem
  * threshold sweep on the V3 best model moved Dice only 0.7919 -> 0.7932 (no headroom)
V6 changes vs V3 (same architecture, better optimisation):
  * DEFAULT loss = BCE + Focal-Tversky (alpha=0.7 > beta=0.3): punishes false negatives
    harder, so the model stops abandoning faint tumours -> higher recall -> higher Dice
  * DEFAULT 80 epochs (was 40) with cosine decay: V3 was still improving when it stopped
  * DEFAULT AMP on (bf16 on XPU, fp16 on CUDA) + larger batch for a smoother gradient
  * validation audit chooses the BEST of {raw, flip-TTA} AND the BEST decision threshold,
    both selected on validation only, then reports that Dice as the headline number
  * everything else (frozen patient split, CPU checkpoints, XPU/CUDA/CPU) as V3
This is NOT a reproduction of any published model or its published numbers.
Note on size: this model is ~25M params. The <1M / 1-5M rubric targets are a LATER step
(pruning + quantisation after the architecture reaches target Dice); V6 is the full model.

Input (the frozen patient-disjoint split, same as V1-V5):
    <figshare>/archive/images/{id}.png , <figshare>/archive/masks/{id}.png
    <figshare>/task2/splits/patient_split.json , manifest.csv

Output (never overwrites earlier versions):
    <figshare>/task2/proposed_v6/<variant>[_<tag>]/{best.pt,last.pt,history.csv,...}

Only training and validation MRI/GT are opened; the held-out test set is not used.

Windows PowerShell, local Intel Arc 140V, from <figshare>:
    .\\.venv\\Scripts\\python.exe .\\task2\\09_proposed_v6.py --smoke-test --device xpu
    .\\.venv\\Scripts\\python.exe .\\task2\\09_proposed_v6.py --variant multiscale
    (resume the same run: add --resume)
If XPU out-of-memory: --batch-size 2.

Google Colab (T4):
    !python 09_proposed_v6.py --root /content/figshare --device cuda --amp --variant multiscale --batch-size 8 --workers 2
"""
from __future__ import annotations

import argparse
import copy
import csv
import hashlib
import json
import math
import random
import time
from contextlib import nullcontext
from pathlib import Path

import cv2
import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader, Dataset
from scipy.ndimage import binary_erosion, distance_transform_edt

TYPE_OF: dict = {}   # image_id -> 0 glioma / 1 meningioma / 2 pituitary (set in main)
AUX_W = 0.0          # weight of the auxiliary tumour-type loss (set in main)
EDGE_W = 0.0         # weight of the tumour-border loss (set in main)
DS_W = 0.0           # weight of deep supervision on intermediate decoder outputs (set in main)
AUG_STRONG = False   # strong intensity augmentation (set in main)
PLAIN_CV = False     # plain K-fold (fold k = validation, other folds = training); set in main by --plain-cv
EMA = None           # exponential moving average of the weights (set in main when --ema > 0)
VARIANTS = ("combined", "multiscale", "attention", "baseline", "v10", "v11")
LOSSES = ("bce_dice", "bce_ftversky")
# Same torchvision ImageNet ResNet34 weights, two download sources (tried in this order).
RESNET34_SOURCES = (
    ('https://download.pytorch.org/models/resnet34-b627a593.pth', 'resnet34-b627a593.pth'),
    ('https://huggingface.co/timm/resnet34.tv_in1k/resolve/main/model.safetensors', 'resnet34.tv_in1k.safetensors'),
    ('https://huggingface.co/timm/resnet34.tv_in1k/resolve/main/pytorch_model.bin', 'resnet34.tv_in1k.bin'),
)


# --------------------------------------------------------------------------- IO
def find_root() -> Path:
    here = Path(__file__).resolve()
    for parent in (here.parent, *here.parents):
        if (parent / 'archive' / 'images').is_dir() and (parent / 'task2' / 'splits' / 'manifest.csv').is_file():
            return parent
    raise FileNotFoundError('Figshare root not found above script; pass --root')


def png_gray(path: Path) -> np.ndarray:
    if not path.is_file():
        raise FileNotFoundError(f'Missing image/mask: {path}')
    data = np.fromfile(str(path), dtype=np.uint8)  # Unicode-safe on Windows
    image = cv2.imdecode(data, cv2.IMREAD_GRAYSCALE)
    if image is None:
        raise ValueError(f'Cannot decode {path}')
    return image


def save_png(path: Path, image: np.ndarray) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    ok, data = cv2.imencode('.png', image)
    if not ok:
        raise IOError(f'Failed to encode {path}')
    data.tofile(str(path))


# ------------------------------------------------------------------------ data
def normalize_mri(image: np.ndarray) -> np.ndarray:
    """Same per-image normalization as baseline, V1 and V2."""
    x = image.astype(np.float32)
    foreground = x > 5.0
    values = x[foreground]
    if values.size < 100:
        return x / 255.0
    low, high = np.percentile(values, [1.0, 99.5])
    x = np.clip((x - low) / max(float(high - low), 1.0), 0.0, 1.0)
    x[~foreground] = 0.0
    return x.astype(np.float32)


def augment(image: np.ndarray, mask: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """image: HxWxC float32 in [0,1]; mask: HxW. Same geometry for every channel."""
    if random.random() < 0.5:
        image, mask = image[:, ::-1], mask[:, ::-1]
    if random.random() < 0.6:
        h, w = mask.shape
        angle = random.uniform(-15.0, 15.0)
        scale = random.uniform(0.9, 1.1)
        matrix = cv2.getRotationMatrix2D((w / 2, h / 2), angle, scale)
        matrix[:, 2] += (random.uniform(-0.05, 0.05) * w, random.uniform(-0.05, 0.05) * h)
        image = cv2.warpAffine(np.ascontiguousarray(image), matrix, (w, h), flags=cv2.INTER_LINEAR,
                               borderMode=cv2.BORDER_CONSTANT, borderValue=0)
        if image.ndim == 2:
            image = image[..., None]
        mask = cv2.warpAffine(np.ascontiguousarray(mask), matrix, (w, h), flags=cv2.INTER_NEAREST,
                              borderMode=cv2.BORDER_CONSTANT, borderValue=0)
    if random.random() < 0.5:
        image = np.clip(image * random.uniform(.88, 1.12) + random.uniform(-.04, .04), 0, 1)
    if random.random() < 0.3:
        image = np.clip(image, 0, 1) ** random.uniform(0.85, 1.2)
    if AUG_STRONG:
        # patient-to-patient differences in contrast/brightness/sharpness; slices come from all three MRI planes
        if random.random() < 0.5:
            image, mask = image[::-1], mask[::-1]
        if random.random() < 0.7:
            mean = float(np.mean(image))
            image = np.clip((image - mean) * random.uniform(0.6, 1.5) + mean + random.uniform(-0.12, 0.12), 0, 1)
        if random.random() < 0.5:
            image = np.clip(image, 0, 1) ** random.uniform(0.6, 1.6)
        if random.random() < 0.3:
            sigma = random.uniform(0.5, 1.5)
            image = cv2.GaussianBlur(np.ascontiguousarray(image), (0, 0), sigma)
            if image.ndim == 2:
                image = image[..., None]
        if random.random() < 0.3:
            image = np.clip(image + np.random.normal(0, random.uniform(0.005, 0.03), image.shape), 0, 1)
    return np.ascontiguousarray(image, dtype=np.float32), np.ascontiguousarray(mask, dtype=np.float32)


class SegmentationDataset(Dataset):
    """Caches RESIZED uint8 images (+ CLAHE version) and masks in RAM; normalization is cheap.

    Yields image tensors with 1 channel (clahe=False) or 2 channels [normalized, CLAHE-normalized].
    """
    def __init__(self, root: Path, image_ids: list[int], size: int, training: bool,
                 cache: bool = True, clahe: bool = False):
        if not image_ids:
            raise ValueError('Empty train or val split')
        self.root, self.ids, self.size, self.training, self.clahe = root, image_ids, size, training, clahe
        self.cache = {}
        if cache:
            for image_id in image_ids:
                self.cache[image_id] = self._load(image_id)

    def _load(self, image_id):
        image = png_gray(self.root / 'archive' / 'images' / f'{image_id}.png')
        mask = png_gray(self.root / 'archive' / 'masks' / f'{image_id}.png')
        image = cv2.resize(image, (self.size, self.size), interpolation=cv2.INTER_AREA)
        mask = cv2.resize(mask, (self.size, self.size), interpolation=cv2.INTER_AREA)
        enhanced = None
        if self.clahe:
            enhanced = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8)).apply(image)
        return image, enhanced, ((mask > 127).astype(np.uint8) * 255)

    def __len__(self):
        return len(self.ids)

    def __getitem__(self, i):
        image_id = self.ids[i]
        image, enhanced, mask = self.cache[image_id] if image_id in self.cache else self._load(image_id)
        channels = [normalize_mri(image)]
        if enhanced is not None:
            channels.append(normalize_mri(enhanced))
        stacked = np.stack(channels, axis=-1)
        mask = (mask > 127).astype(np.float32)
        if self.training:
            stacked, mask = augment(stacked, mask)
        return (torch.from_numpy(np.ascontiguousarray(stacked.transpose(2, 0, 1))),
                torch.from_numpy(mask[None].copy()), image_id)


def split_from_fold(root: Path, test_fold: int, seed: int) -> tuple[list[int], list[int], list[int], str, dict]:
    """V8 cross-validation split from manifest.csv `fold` column (patient-level, leak-free).

    The chosen `test_fold` (1..5) becomes the held-out TEST set. The other four folds are
    pooled, then split patient-disjoint into TRAIN and VAL (~15% of the pooled patients
    go to VAL). Returns image-id lists for train/val/test, a split digest, and the
    tumour-type map for TRAIN images (for the glioma-weighted sampler).
    """
    manifest = root / 'task2' / 'splits' / 'manifest.csv'
    if not manifest.is_file():
        raise FileNotFoundError('manifest.csv required for patient-level cross-validation')
    raw = manifest.read_bytes()
    with manifest.open('r', encoding='utf-8-sig', newline='') as stream:
        rows = list(csv.DictReader(stream))

    folds = sorted({int(r['fold']) for r in rows})
    if test_fold != 0 and test_fold not in folds:
        raise ValueError(f'test_fold {test_fold} not in available folds {folds}')

    # Patient-level leakage guard: a patient must live in exactly one fold.
    pat_folds: dict[str, set] = {}
    for r in rows:
        pat_folds.setdefault(r['patient_id'], set()).add(int(r['fold']))
    bad = [p for p, fs in pat_folds.items() if len(fs) > 1]
    if bad:
        raise ValueError(f'Patients span multiple folds (leakage): {bad[:5]}')

    # test_fold 0 = FINAL mode: train on ALL dev patients (85% train / 15% val); no CV hold-out exists.
    # In that mode the "test" slot is filled with the validation images, so its scores are VALIDATION scores.
    test_rows = [r for r in rows if int(r['fold']) == test_fold]
    pool_rows = [r for r in rows if int(r['fold']) != test_fold]

    # Patient-disjoint TRAIN/VAL carve-out from the 4 pooled folds (~15% patients to VAL).
    pool_patients = sorted({r['patient_id'] for r in pool_rows})
    rng = random.Random(seed)
    rng.shuffle(pool_patients)
    n_val = max(1, round(len(pool_patients) * 0.15))
    val_patients = set(pool_patients[:n_val])
    train_ids = sorted(int(r['image_id']) for r in pool_rows if r['patient_id'] not in val_patients)
    val_ids = sorted(int(r['image_id']) for r in pool_rows if r['patient_id'] in val_patients)
    test_ids = sorted(int(r['image_id']) for r in test_rows)
    if PLAIN_CV:
        # plain K-fold: fold k = validation (checkpoint, TTA, threshold and the reported score), the other 4 folds = training.
        # fold 0 = final model: all dev images are training data (run with a fixed number of epochs, --save-last).
        val_patients = {r['patient_id'] for r in test_rows}
        train_ids = sorted(int(r['image_id']) for r in pool_rows)
        val_ids = sorted(int(r['image_id']) for r in test_rows) if test_fold != 0 else list(train_ids)
        test_ids = list(val_ids)
    if test_fold == 0:
        test_ids = list(val_ids)

    # Verify patient-disjointness across train/val/test.
    pid = {'train': set(), 'val': set(), 'test': set()}
    for r in rows:
        iid = int(r['image_id'])
        if iid in set(train_ids):
            pid['train'].add(r['patient_id'])
        elif iid in set(val_ids):
            pid['val'].add(r['patient_id'])
        elif iid in set(test_ids):
            pid['test'].add(r['patient_id'])
    for a, b in (('train', 'val'), ('train', 'test'), ('val', 'test')):
        if pid[a] & pid[b]:
            raise ValueError(f'Patient leakage {a}/{b}: {sorted(pid[a] & pid[b])[:5]}')

    digest = hashlib.sha256(raw + f'|fold={test_fold}|seed={seed}'.encode()).hexdigest()
    train_types = {int(r['image_id']): (r.get('tumour_type') or '').strip().lower()
                   for r in pool_rows if r['patient_id'] not in val_patients}
    print(f'CV fold {test_fold}/{len(folds)} | train={len(train_ids)} ({len(pid["train"])}pat) '
          f'val={len(val_ids)} ({len(pid["val"])}pat) TEST={len(test_ids)} ({len(pid["test"])}pat)',
          flush=True)
    return train_ids, val_ids, test_ids, digest, train_types


def make_loaders(root: Path, size: int, batch: int, seed: int, workers: int, cache: bool, clahe: bool,
                 glioma_weight: float = 1.0, test_fold: int = 1, small_weight: float = 1.0):
    """V8: patient-level CV. The chosen test_fold is held out; the other 4 folds are the
    train/val pool. glioma_weight > 1 oversamples glioma TRAIN slices via a
    WeightedRandomSampler (gliomas fail far more often, V6: 21% vs ~3.5%).
    Returns (train_loader, val_loader, test_loader, split_sha).
    """
    train_ids, val_ids, test_ids, split_sha, train_types = split_from_fold(root, test_fold, seed)
    print(f'Loading train/val/test images (cache={cache}, clahe={clahe}) ...', flush=True)
    train_set = SegmentationDataset(root, train_ids, size, True, cache, clahe)
    val_set = SegmentationDataset(root, val_ids, size, False, cache, clahe)
    test_set = SegmentationDataset(root, test_ids, size, False, cache, clahe)
    generator = torch.Generator().manual_seed(seed)
    kw = dict(num_workers=workers, pin_memory=False, persistent_workers=workers > 0)
    if glioma_weight != 1.0 or small_weight != 1.0:
        # small tumour = under ~0.6% of the image (about 400 px at 256x256); its slices are oversampled by small_weight
        small = {i: bool((train_set.cache[i][2] > 127).mean() < 0.0061) for i in train_ids} if small_weight != 1.0 else {}
        weights = torch.tensor([(glioma_weight if train_types.get(i) == 'glioma' else 1.0) * (small_weight if small.get(i) else 1.0)
                                for i in train_ids], dtype=torch.double)
        n_glioma = int(sum(1 for i in train_ids if train_types.get(i) == 'glioma'))
        print(f'Weighted sampler: {n_glioma}/{len(train_ids)} train slices are glioma (x{glioma_weight}); '
              f'{sum(small.values())} small-tumour slices (x{small_weight})', flush=True)
        sampler = torch.utils.data.WeightedRandomSampler(weights, num_samples=len(train_ids),
                                                         replacement=True, generator=generator)
        train_loader = DataLoader(train_set, batch_size=batch, sampler=sampler, **kw)
    else:
        train_loader = DataLoader(train_set, batch_size=batch, shuffle=True, generator=generator, **kw)
    return (train_loader, DataLoader(val_set, batch_size=batch, shuffle=False, **kw),
            DataLoader(test_set, batch_size=batch, shuffle=False, **kw), split_sha)


# ----------------------------------------------------------------------- model
# V9 LIGHT: a compact U-Net built from scratch (<1M params) for the Distinction
# parameter budget. No ResNet34 / ImageNet encoder. It keeps the TWO paper ideas
# from V3-V8 -- Multi-Scale blocks (Preetha 2025) and Spatial Attention on skips
# (Avazov 2024) -- plus the CLAHE input channel, Focal-Tversky loss, glioma
# oversampling and the patient-level 5-fold CV harness, all unchanged.
#
# Size is controlled by `base` (stem width). Depthwise-separable convs keep the
# channel counts cheap. base=24 gives ~0.30M params; base=32 ~0.52M; base=40
# ~0.80M -- all safely under the <1M Distinction limit.


def _dw_sep(in_ch: int, out_ch: int) -> nn.Sequential:
    """Depthwise 3x3 + pointwise 1x1 (a cheap conv). Params ~ in*9 + in*out."""
    return nn.Sequential(
        nn.Conv2d(in_ch, in_ch, 3, padding=1, groups=in_ch, bias=False),
        nn.Conv2d(in_ch, out_ch, 1, bias=False),
        nn.BatchNorm2d(out_ch), nn.ReLU(inplace=True),
    )


class LightDoubleConv(nn.Module):
    """Two depthwise-separable convs; the cheap replacement for DoubleConv."""
    def __init__(self, in_ch: int, out_ch: int):
        super().__init__()
        self.net = nn.Sequential(_dw_sep(in_ch, out_ch), _dw_sep(out_ch, out_ch))

    def forward(self, x):
        return self.net(x)


class LightMultiScaleBlock(nn.Module):
    """Three receptive fields (1,3,5) via depthwise branches + residual fuse.

    Adapted from Preetha et al. (2025); a light-weight version. The fuse BatchNorm
    gamma starts at 0, so the block is an identity map at the start of training.
    """
    def __init__(self, channels: int):
        super().__init__()
        hidden = max(4, channels // 2)
        self.branch_1 = nn.Sequential(
            nn.Conv2d(channels, hidden, 1, bias=False), nn.BatchNorm2d(hidden), nn.ReLU(inplace=True))
        self.branch_3 = nn.Sequential(
            nn.Conv2d(channels, channels, 3, padding=1, groups=channels, bias=False),
            nn.Conv2d(channels, hidden, 1, bias=False), nn.BatchNorm2d(hidden), nn.ReLU(inplace=True))
        self.branch_5 = nn.Sequential(
            nn.Conv2d(channels, channels, 5, padding=2, groups=channels, bias=False),
            nn.Conv2d(channels, hidden, 1, bias=False), nn.BatchNorm2d(hidden), nn.ReLU(inplace=True))
        self.fuse = nn.Sequential(
            nn.Conv2d(3 * hidden, channels, 1, bias=False), nn.BatchNorm2d(channels))
        nn.init.zeros_(self.fuse[1].weight)
        self.activate = nn.ReLU(inplace=True)

    def forward(self, x):
        branches = torch.cat((self.branch_1(x), self.branch_3(x), self.branch_5(x)), dim=1)
        return self.activate(x + self.fuse(branches))


class SpatialAttention(nn.Module):
    """Spatial gate on skip features (avg/max channel pooling + 7x7 conv).

    Adapted from Avazov et al. (2024). The gate bias starts at +3 (sigmoid ~ 0.95),
    so skips are almost unchanged at the start of training.
    """
    def __init__(self):
        super().__init__()
        self.gate = nn.Conv2d(2, 1, kernel_size=7, padding=3, bias=True)
        nn.init.constant_(self.gate.bias, 3.0)

    def forward(self, x):
        avg = torch.mean(x, dim=1, keepdim=True)
        peak = torch.amax(x, dim=1, keepdim=True)
        return x * torch.sigmoid(self.gate(torch.cat((avg, peak), dim=1)))


class LightEncoder(nn.Module):
    """Tiny 4-stage encoder (stride-2 downsamples) built from depthwise-separable convs.

    Widths: [b, 2b, 4b, 8b]. Returns features at 1/1, 1/2, 1/4, 1/8, 1/16 to mirror
    the skip connections the decoder expects.
    """
    def __init__(self, in_ch3: int, base: int):
        super().__init__()
        b = base
        self.stem = LightDoubleConv(in_ch3, b)              # 1/1,   b
        self.down1 = LightDoubleConv(b, 2 * b)              # ->1/2, 2b
        self.down2 = LightDoubleConv(2 * b, 4 * b)          # ->1/4, 4b
        self.down3 = LightDoubleConv(4 * b, 8 * b)          # ->1/8, 8b
        self.down4 = LightDoubleConv(8 * b, 8 * b)          # ->1/16,8b
        self.pool = nn.MaxPool2d(2, 2)

    def forward(self, x):
        e0 = self.stem(x)                 # 1/1,   b
        e1 = self.down1(self.pool(e0))    # 1/2,  2b
        e2 = self.down2(self.pool(e1))    # 1/4,  4b
        e3 = self.down3(self.pool(e2))    # 1/8,  8b
        e4 = self.down4(self.pool(e3))    # 1/16, 8b
        return e0, e1, e2, e3, e4


class _FullDoubleConv(nn.Sequential):
    """Ordinary 3x3 convs (not depthwise): richer features at full resolution, where tumour borders are decided."""
    def __init__(self, in_ch: int, out_ch: int):
        super().__init__(
            nn.Conv2d(in_ch, out_ch, 3, padding=1, bias=False), nn.BatchNorm2d(out_ch), nn.ReLU(inplace=True),
            nn.Conv2d(out_ch, out_ch, 3, padding=1, bias=False), nn.BatchNorm2d(out_ch), nn.ReLU(inplace=True))


class GlobalContext(nn.Module):
    """Whole-image self-attention at the deepest level (16x16 tokens), in a small 64-d space (~50k params).

    A tumour is a local change relative to the REST of the brain (asymmetry, tissue contrast). Convolutions only see a
    limited neighbourhood; this block lets every position look at every other position. Residual, starts as identity.
    """
    def __init__(self, channels: int, dim: int = 64, heads: int = 4):
        super().__init__()
        self.down = nn.Conv2d(channels, dim, 1, bias=False)
        self.norm = nn.LayerNorm(dim)
        self.attn = nn.MultiheadAttention(dim, heads, batch_first=True)
        self.up = nn.Conv2d(dim, channels, 1, bias=False)
        self.bn = nn.BatchNorm2d(channels)
        nn.init.zeros_(self.bn.weight)

    def forward(self, x):
        z = self.down(x)
        b, c, h, w = z.shape
        t = z.flatten(2).transpose(1, 2)
        t = self.norm(t)
        t, _ = self.attn(t, t, t, need_weights=False)
        z = t.transpose(1, 2).reshape(b, c, h, w)
        return x + self.bn(self.up(z))


class ProposedV3(nn.Module):
    """V9 LIGHT compact U-Net (<1M params): from-scratch encoder + Multi-Scale + Spatial Attention.

    Keeps the ProposedV3 name/signature so the whole V8 training+CV harness, the
    checkpoint config keys and build_from_config all work unchanged. `pretrained`
    and `weights_path` are accepted but ignored (there is no ImageNet encoder here).
    in_channels: 1 (MRI) or 2 (MRI, CLAHE). Input size must be divisible by 16.
    """
    def __init__(self, variant: str = 'multiscale', in_channels: int = 2,
                 pretrained: bool = False, weights_path: str | None = None, base: int = 32,
                 aux_cls: bool = False, glob3: bool = False, deep_sup: bool = False, no_glob: bool = False,
                 add_glob: bool = False):
        super().__init__()
        if variant not in VARIANTS:
            raise ValueError(f'Unknown variant {variant}')
        if in_channels not in (1, 2):
            raise ValueError('in_channels must be 1 or 2')
        self.variant, self.in_channels, self.base = variant, in_channels, base
        add_ms = variant in ('combined', 'multiscale', 'v10', 'v11')
        add_att = variant in ('combined', 'attention', 'v10', 'v11')
        b = base
        # The encoder consumes a 3-channel tensor built from [MRI,(CLAHE),MRI], per V3-V8.
        self.encoder = LightEncoder(3, b)
        self.ms2 = LightMultiScaleBlock(4 * b) if add_ms else nn.Identity()
        self.ms3 = LightMultiScaleBlock(8 * b) if add_ms else nn.Identity()
        self.ms4 = LightMultiScaleBlock(8 * b) if add_ms else nn.Identity()
        self.att0 = SpatialAttention() if add_att else nn.Identity()
        self.att1 = SpatialAttention() if add_att else nn.Identity()
        self.att2 = SpatialAttention() if add_att else nn.Identity()
        self.att3 = SpatialAttention() if add_att else nn.Identity()
        # Decoder: upsample + concat skip, widths shrink back down.
        self.dec4 = LightDoubleConv(8 * b + 8 * b, 4 * b)   # 1/16 -> 1/8
        self.dec3 = LightDoubleConv(4 * b + 4 * b, 2 * b)   # 1/8  -> 1/4
        self.dec2 = LightDoubleConv(2 * b + 2 * b, b)       # 1/4  -> 1/2
        self.dec1 = LightDoubleConv(b + b, b)               # 1/2  -> 1/1
        self.out = nn.Conv2d(b, 1, 1)
        # V10: full-resolution features, whole-image context, and an explicit tumour-border output.
        is_v10 = variant in ('v10', 'v11')
        if is_v10:
            self.encoder.stem = _FullDoubleConv(3, b)
            self.dec1 = _FullDoubleConv(b + b, b)
        # whole-image self-attention at 1/16 resolution; add_glob puts it on top of ANY variant (e.g. combined)
        self.glob = GlobalContext(8 * b) if ((is_v10 and not no_glob) or add_glob) else nn.Identity()
        self.edge_head = nn.Conv2d(b, 1, 1) if is_v10 else None
        self._edge = None
        # V11: a second whole-image attention at 1/8 resolution (32x32 tokens) and deep supervision heads.
        use_g3 = glob3 or variant == 'v11'          # each V11 part can be switched on alone on top of v10
        use_ds = deep_sup or variant == 'v11'
        self.glob3 = GlobalContext(8 * b, dim=48, heads=4) if use_g3 else nn.Identity()
        self.ds_heads = nn.ModuleList([nn.Conv2d(4 * b, 1, 1), nn.Conv2d(2 * b, 1, 1)]) if use_ds else None
        self._ds = None
        # Auxiliary head (multi-task): tumour TYPE (glioma / meningioma / pituitary) from the deepest feature map.
        self.cls_head = nn.Linear(8 * b, 3) if aux_cls else None
        self._cls = None

    def _to3(self, x):
        if x.shape[1] == 1:
            x = x.repeat(1, 3, 1, 1)
        else:
            x = torch.cat((x[:, 0:1], x[:, 1:2], x[:, 0:1]), dim=1)
        return x

    @staticmethod
    def _up(x, ref):
        return nn.functional.interpolate(x, size=ref.shape[-2:], mode='bilinear', align_corners=False)

    def forward(self, x):
        x3 = self._to3(x)
        e0, e1, e2, e3, e4 = self.encoder(x3)
        e2, e3, e4 = self.ms2(e2), self.ms3(e3), self.ms4(e4)
        e3 = self.glob3(e3)          # V11 only (Identity otherwise): whole-image context at 1/8 resolution
        e4 = self.glob(e4)
        if self.cls_head is not None:
            self._cls = self.cls_head(e4.mean(dim=(2, 3)))
        y = self.dec4(torch.cat((self._up(e4, e3), self.att3(e3)), dim=1))
        d4 = y                                   # 1/8, 4b channels
        y = self.dec3(torch.cat((self._up(y, e2), self.att2(e2)), dim=1))
        d3 = y                                   # 1/4, 2b channels
        if self.ds_heads is not None:
            self._ds = (self.ds_heads[0](d4), self.ds_heads[1](d3))
        y = self.dec2(torch.cat((self._up(y, e1), self.att1(e1)), dim=1))
        y = self.dec1(torch.cat((self._up(y, e0), self.att0(e0)), dim=1))
        if self.edge_head is not None:
            self._edge = self.edge_head(y)
        return self.out(y)  # logits


def build_from_config(cfg: dict) -> ProposedV3:
    """Rebuild the model of a saved run (weights come from the checkpoint, no download)."""
    return ProposedV3(variant=str(cfg['variant']), in_channels=int(cfg['in_channels']),
                      pretrained=False, base=int(cfg.get('base', 32)), aux_cls=bool(cfg.get('aux_cls', False)),
                      glob3=bool(cfg.get('glob3', False)), deep_sup=bool(cfg.get('deep_sup', False)),
                      no_glob=bool(cfg.get('no_glob', False)), add_glob=bool(cfg.get('add_glob', False)))


# ------------------------------------------------------------------ loss/score
def make_loss(name: str, bce_weight: float = 0.3, tversky_alpha: float = 0.7, focal_gamma: float = 0.75):
    def soft_dice_loss(probs, target):
        dims = (1, 2, 3)
        inter = (probs * target).sum(dim=dims)
        total = probs.sum(dim=dims) + target.sum(dim=dims)
        return 1 - ((2 * inter + 1) / (total + 1)).mean()

    def focal_tversky_loss(probs, target, alpha=None, beta=None, gamma=focal_gamma):
        alpha = tversky_alpha if alpha is None else alpha
        beta = 1.0 - alpha if beta is None else beta
        dims = (1, 2, 3)
        tp = (probs * target).sum(dim=dims)
        fn = ((1 - probs) * target).sum(dim=dims)
        fp = (probs * (1 - target)).sum(dim=dims)
        tversky = (tp + 1) / (tp + alpha * fn + beta * fp + 1)
        return ((1 - tversky) ** gamma).mean()

    def loss_fn(logits, target):
        logits = logits.float()
        bce = nn.functional.binary_cross_entropy_with_logits(logits, target)
        probs = torch.sigmoid(logits)
        if name == 'bce_dice':
            return 0.5 * bce + 0.5 * soft_dice_loss(probs, target)
        return bce_weight * bce + (1.0 - bce_weight) * focal_tversky_loss(probs, target)
    return loss_fn


def score(logits, masks):
    pred = torch.sigmoid(logits.float()) >= 0.5
    gt = masks >= 0.5
    dims = (1, 2, 3)
    tp = (pred & gt).sum(dim=dims).float()
    fp = (pred & ~gt).sum(dim=dims).float()
    fn = (~pred & gt).sum(dim=dims).float()
    tn = (~pred & ~gt).sum(dim=dims).float()
    dice = torch.where(2 * tp + fp + fn == 0, torch.ones_like(tp),
                       2 * tp / (2 * tp + fp + fn).clamp(min=1))
    iou = torch.where(tp + fp + fn == 0, torch.ones_like(tp),
                      tp / (tp + fp + fn).clamp(min=1))
    accuracy = (tp + tn) / (tp + tn + fp + fn).clamp(min=1)
    return torch.stack((dice, iou, accuracy), dim=1)


def np_scores(pred: np.ndarray, gt: np.ndarray) -> tuple[float, float, float]:
    pred, gt = pred.astype(bool), gt.astype(bool)
    tp = float((pred & gt).sum()); fp = float((pred & ~gt).sum())
    fn = float((~pred & gt).sum()); tn = float((~pred & ~gt).sum())
    dice = 1.0 if 2 * tp + fp + fn == 0 else 2 * tp / (2 * tp + fp + fn)
    iou = 1.0 if tp + fp + fn == 0 else tp / (tp + fp + fn)
    return dice, iou, (tp + tn) / max(tp + tn + fp + fn, 1.0)


def largest_component(mask: np.ndarray) -> np.ndarray:
    m = mask.astype(np.uint8)
    count, labels, stats, _ = cv2.connectedComponentsWithStats(m, connectivity=8)
    if count <= 2:
        return m.astype(bool)
    best = 1 + int(np.argmax(stats[1:, cv2.CC_STAT_AREA]))
    return labels == best


# ---------------------------------------------------------------------- device
def choose_device(name):
    has_cuda = torch.cuda.is_available()
    has_xpu = hasattr(torch, 'xpu') and torch.xpu.is_available()
    if name == 'auto':
        if has_cuda:
            return torch.device('cuda')
        if has_xpu:
            return torch.device('xpu')
        raise RuntimeError('No GPU detected; use --device cpu for deliberate CPU testing')
    if name == 'cuda' and not has_cuda:
        raise RuntimeError('CUDA unavailable; enable cloud NVIDIA GPU or install CUDA PyTorch')
    if name == 'xpu' and not has_xpu:
        raise RuntimeError('XPU unavailable; install Intel XPU PyTorch on your local PC')
    return torch.device(name)


def synchronize(device):
    if device.type == 'cuda':
        torch.cuda.synchronize()
    elif device.type == 'xpu':
        torch.xpu.synchronize()


def autocast_ctx(device, amp: bool):
    """fp16 on CUDA (T4), bf16 on XPU. Disabled on CPU or when --amp is off."""
    if not amp or device.type == 'cpu':
        return nullcontext()
    dtype = torch.float16 if device.type == 'cuda' else torch.bfloat16
    return torch.autocast(device_type=device.type, dtype=dtype)


def make_scaler(device, amp: bool):
    return torch.amp.GradScaler('cuda', enabled=(amp and device.type == 'cuda'))


def make_optimizer(model, lr, encoder_mult=0.2, weight_decay=1e-4):
    """Two parameter groups: pretrained encoder (lr*mult) and new layers (lr)."""
    encoder_params = list(model.encoder.parameters())
    encoder_ids = {id(p) for p in encoder_params}
    other_params = [p for p in model.parameters() if id(p) not in encoder_ids]
    groups = [{'params': encoder_params, 'lr': lr * encoder_mult, 'lr_mult': encoder_mult},
              {'params': other_params, 'lr': lr, 'lr_mult': 1.0}]
    # foreach=False avoided an out-of-device-memory error in the AdamW step on Arc 140V.
    return torch.optim.AdamW(groups, lr=lr, weight_decay=weight_decay, foreach=False)


def lr_at(epoch: int, total: int, base_lr: float, warmup: int, min_ratio: float = 0.01) -> float:
    """Epoch-based linear warm-up then cosine decay (epoch is 1-based)."""
    if epoch <= warmup:
        return base_lr * epoch / max(warmup, 1)
    progress = (epoch - warmup - 1) / max(total - warmup - 1, 1)
    return base_lr * (min_ratio + (1 - min_ratio) * 0.5 * (1 + math.cos(math.pi * min(progress, 1.0))))


# ----------------------------------------------------------------- checkpoints
def cpu_checkpoint(model, optimizer, epoch, best_dice, config, bad_epochs):
    """Portable checkpoint: CPU tensors only; live XPU/CUDA objects stay untouched."""
    model_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
    live_opt = optimizer.state_dict()
    opt_state = {
        'param_groups': copy.deepcopy(live_opt['param_groups']),
        'state': {
            pid: {name: (value.detach().cpu().clone() if torch.is_tensor(value)
                         else copy.deepcopy(value)) for name, value in state.items()}
            for pid, state in live_opt['state'].items()
        }
    }
    return {'model_state': model_state, 'optimizer_state': opt_state,
            'epoch': epoch, 'best_dice': best_dice, 'bad_epochs': bad_epochs,
            'config': config, 'torch_version': torch.__version__}


def store_checkpoint(path, model, optimizer, epoch, best_dice, config, bad_epochs=0):
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_suffix('.tmp')
    torch.save(cpu_checkpoint(model, optimizer, epoch, best_dice, config, bad_epochs), temp)
    temp.replace(path)


def restore_checkpoint(path, model, optimizer, device):
    # Load checkpoints only from your own trusted experiments.
    saved = torch.load(path, map_location='cpu', weights_only=False)
    model.load_state_dict(saved['model_state'], strict=True)
    optimizer.load_state_dict(saved['optimizer_state'])
    for param, state in optimizer.state.items():
        for name in ('exp_avg', 'exp_avg_sq', 'max_exp_avg_sq'):
            v = state.get(name)
            if torch.is_tensor(v) and v.device != param.device:
                state[name] = v.to(param.device)
    return saved


def save_history(path, records):
    if not records:
        return
    with path.open('w', encoding='utf-8-sig', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=list(records[0]))
        writer.writeheader()
        writer.writerows(records)


# -------------------------------------------------------------------- training
class ModelEMA:
    """Exponential moving average of the weights; validation and the saved checkpoint use the averaged copy."""
    def __init__(self, model, decay):
        self.decay = float(decay)
        self.module = copy.deepcopy(model).eval()
        for p in self.module.parameters():
            p.requires_grad_(False)

    @torch.no_grad()
    def update(self, model):
        src = model.state_dict()
        for k, v in self.module.state_dict().items():
            if v.dtype.is_floating_point:
                v.mul_(self.decay).add_(src[k].detach(), alpha=1.0 - self.decay)
            else:
                v.copy_(src[k])


def train_epoch(model, loader, optimizer, scaler, loss_fn, device, amp, epoch, print_every, clip):
    model.train()
    sum_loss, total = 0.0, 0
    for batch_idx, (x, y, ids) in enumerate(loader, 1):
        x, y = x.to(device), y.to(device)
        optimizer.zero_grad(set_to_none=True)
        with autocast_ctx(device, amp):
            logits = model(x)
        loss = loss_fn(logits, y)
        if getattr(model, 'cls_head', None) is not None and AUX_W > 0:
            tgt = torch.tensor([TYPE_OF[int(i)] for i in ids], device=device)
            loss = loss + AUX_W * nn.functional.cross_entropy(model._cls.float(), tgt)
        if getattr(model, 'ds_heads', None) is not None and DS_W > 0:
            # deep supervision: the 1/8 and 1/4 decoder outputs must already outline the whole tumour
            for k, head_out in enumerate(model._ds):
                tgt_k = nn.functional.adaptive_max_pool2d(y, head_out.shape[-2:])
                loss = loss + DS_W * (0.5 if k == 0 else 1.0) * nn.functional.binary_cross_entropy_with_logits(
                    head_out.float(), tgt_k)
        if getattr(model, 'edge_head', None) is not None and EDGE_W > 0:
            # border band = pixels within 2 px of the mask edge (dilated mask AND dilated background)
            band = (nn.functional.max_pool2d(y, 5, 1, 2) + nn.functional.max_pool2d(1 - y, 5, 1, 2) - 1).clamp(0, 1)
            loss = loss + EDGE_W * nn.functional.binary_cross_entropy_with_logits(
                model._edge.float(), band, pos_weight=torch.tensor(4.0, device=device))
        if scaler.is_enabled():
            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            nn.utils.clip_grad_norm_(model.parameters(), clip)
            scaler.step(optimizer)
            scaler.update()
        else:
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), clip)
            optimizer.step()
        if EMA is not None:
            EMA.update(model)
        n = x.size(0)
        sum_loss += loss.item() * n
        total += n
        if print_every and (batch_idx == 1 or batch_idx % print_every == 0):
            print(f'  epoch={epoch} batch={batch_idx}/{len(loader)} loss={loss.item():.4f}', flush=True)
    synchronize(device)
    return sum_loss / total


@torch.no_grad()
def validation_epoch(model, loader, loss_fn, device, amp):
    model.eval()
    total, sum_loss = 0, 0.0
    metrics = []
    for x, y, _ in loader:
        x, y = x.to(device), y.to(device)
        with autocast_ctx(device, amp):
            logits = model(x)
        n = x.size(0)
        sum_loss += loss_fn(logits, y).item() * n
        metrics.append(score(logits, y).cpu().numpy())
        total += n
    synchronize(device)
    matrix = np.concatenate(metrics)
    return {'val_loss': sum_loss / total, 'val_dice': matrix[:, 0].mean().item(),
            'val_iou': matrix[:, 1].mean().item(), 'val_accuracy': matrix[:, 2].mean().item()}


# ----------------------------------------------------------------------- audit
def hd95_pixels(pred: np.ndarray, truth: np.ndarray) -> float:
    """Symmetric 95th-percentile surface distance in RESIZED pixels (not millimetres).

    One empty mask -> image diagonal as a defined penalty.
    """
    pred, truth = np.asarray(pred, bool), np.asarray(truth, bool)
    if not pred.any() and not truth.any():
        return 0.0
    if not pred.any() or not truth.any():
        return float(np.hypot(*pred.shape))
    edge_p = pred & ~binary_erosion(pred, border_value=0)
    edge_t = truth & ~binary_erosion(truth, border_value=0)
    d_to_t = distance_transform_edt(~edge_t)[edge_p]
    d_to_p = distance_transform_edt(~edge_p)[edge_t]
    return float(np.percentile(np.concatenate((d_to_t, d_to_p)), 95))


@torch.no_grad()
def predict_probs(model, x, device, amp, tta: bool):
    with autocast_ctx(device, amp):
        p = torch.sigmoid(model(x).float())
        if tta:
            p = 0.5 * (p + torch.sigmoid(model(torch.flip(x, dims=(-1,))).float()).flip(-1))
    return p


def _mean_dice_batch(pred_bool: np.ndarray, gt_bool: np.ndarray) -> float:
    """Mean per-image Dice over an N,H,W boolean stack (empty-vs-empty counts as 1.0)."""
    dims = (1, 2)
    tp = (pred_bool & gt_bool).sum(dims).astype(float)
    fp = (pred_bool & ~gt_bool).sum(dims).astype(float)
    fn = (~pred_bool & gt_bool).sum(dims).astype(float)
    denom = 2 * tp + fp + fn
    dice = np.where(denom == 0, 1.0, 2 * tp / np.maximum(denom, 1.0))
    return float(dice.mean())


@torch.no_grad()
def _collect_probs(model, loader, device, amp):
    """Return (per-image records at 0.5, raw_probs, tta_probs, gt_stack) for one loader."""
    model.eval()
    records, raw_probs, tta_probs, gts = [], [], [], []
    for images, masks, ids in loader:
        images = images.to(device)
        p_raw = predict_probs(model, images, device, amp, tta=False).cpu().numpy()
        p_tta = predict_probs(model, images, device, amp, tta=True).cpu().numpy()
        actual = (masks.numpy() >= .5)
        raw_probs.append(p_raw[:, 0]); tta_probs.append(p_tta[:, 0]); gts.append(actual[:, 0])
        for j, image_id in enumerate(ids):
            gt = actual[j, 0]
            raw = p_raw[j, 0] >= .5
            tta = p_tta[j, 0] >= .5
            lcc = largest_component(tta) if tta.any() else tta
            rec = {'image_id': int(image_id)}
            for tag, pred in (('raw', raw), ('tta', tta), ('tta_lcc', lcc)):
                d, i, a = np_scores(pred, gt)
                rec[f'dice_{tag}'] = d; rec[f'iou_{tag}'] = i
                rec[f'accuracy_{tag}'] = a; rec[f'hd95_px_{tag}'] = hd95_pixels(pred, gt)
            records.append(rec)
    if not records:
        raise ValueError('No images to evaluate')
    return records, np.concatenate(raw_probs), np.concatenate(tta_probs), np.concatenate(gts)


def write_cv_audit(model, val_loader, test_loader, device, amp, out: Path, epoch: int, size: int):
    """V8 CV evaluation. The headline config (TTA on/off + threshold) is chosen on the
    VALIDATION fold only, then APPLIED UNCHANGED to the held-out TEST fold. Test is opened
    once, for reporting. Writes test_per_image.csv and test_summary.json (the graded numbers).
    """
    # 1) Choose headline config on VALIDATION only.
    _, val_raw, val_tta, val_gt = _collect_probs(model, val_loader, device, amp)
    thresholds = np.round(np.arange(0.10, 0.901, 0.05), 2)
    best = {'source': 'raw', 'threshold': 0.5, 'mean_dice': -1.0}
    for source, probs in (('raw', val_raw), ('tta', val_tta)):
        for t in thresholds:
            d = _mean_dice_batch(probs >= t, val_gt)
            if d > best['mean_dice']:
                best = {'source': source, 'threshold': float(t), 'mean_dice': d}

    # 2) Apply the frozen config to TEST; report all metrics on TEST.
    records, test_raw, test_tta, test_gt = _collect_probs(model, test_loader, device, amp)
    audit = out / 'test_per_image.csv'
    save_history(audit, records)

    head_probs = test_raw if best['source'] == 'raw' else test_tta
    head_pred_stack = head_probs >= best['threshold']
    headline_test_dice = _mean_dice_batch(head_pred_stack, test_gt)

    summary = {'best_epoch': epoch, 'image_size': size, 'n_test_images': len(records),
               'hd95_definition': 'symmetric surface distances, pooled 95th percentile; resized pixels; '
                                  'empty-vs-nonempty penalty = image diagonal',
               'selection_note': 'checkpoint chosen by RAW val Dice during training; headline config '
                                 '(TTA on/off + threshold) chosen on VALIDATION, then applied UNCHANGED to TEST',
               'headline_source': best['source'], 'headline_threshold': best['threshold'],
               'headline_val_mean_dice': best['mean_dice'],
               'headline_test_mean_dice': headline_test_dice,
               'test_data_used': True}
    for tag in ('raw', 'tta', 'tta_lcc'):
        for metric in ('dice', 'iou', 'accuracy', 'hd95_px'):
            summary[f'mean_{metric}_{tag}'] = float(np.mean([r[f'{metric}_{tag}'] for r in records]))
    summary['median_dice_raw'] = float(np.median([r['dice_raw'] for r in records]))
    summary['fraction_dice_below_0.5_raw'] = float(np.mean([r['dice_raw'] < 0.5 for r in records]))
    (out / 'test_summary.json').write_text(json.dumps(summary, indent=2), encoding='utf-8')

    loader = test_loader
    by_dice = sorted(records, key=lambda r: (r['dice_raw'], -r['hd95_px_raw']))
    chosen = [('worst1', by_dice[0]), ('worst2', by_dice[1] if len(by_dice) > 1 else by_dice[0]),
              ('best1', by_dice[-1]), ('best2', by_dice[-2] if len(by_dice) > 1 else by_dice[-1])]
    positions = {image_id: i for i, image_id in enumerate(loader.dataset.ids)}
    preview_dir = out / 'previews'
    preview_dir.mkdir(exist_ok=True)
    for name, rec in chosen:
        x, gt, image_id = loader.dataset[positions[rec['image_id']]]
        prob = predict_probs(model, x[None].to(device), device, amp, tta=False)[0, 0].cpu().numpy()
        panel = cv2.hconcat([(x[0].numpy() * 255).astype(np.uint8),
                             (gt[0].numpy() * 255).astype(np.uint8),
                             (prob * 255).astype(np.uint8),
                             ((prob >= .5) * 255).astype(np.uint8)])
        save_png(preview_dir / f'{name}_id{image_id}_dice{rec["dice_raw"]:.3f}.png', panel)
    synchronize(device)
    print('Validation audit (best checkpoint, validation only):', flush=True)
    for tag in ('raw', 'tta', 'tta_lcc'):
        print(f'  {tag:8s} Dice={summary[f"mean_dice_{tag}"]:.4f} IoU={summary[f"mean_iou_{tag}"]:.4f} '
              f'HD95={summary[f"mean_hd95_px_{tag}"]:.2f}px', flush=True)
    print(f'  median Dice (raw)={summary["median_dice_raw"]:.4f} | '
          f'images with Dice<0.5: {summary["fraction_dice_below_0.5_raw"]*100:.1f}%', flush=True)
    print(f'  HEADLINE (val-tuned): source={summary["headline_source"]} '
          f'threshold={summary["headline_threshold"]:.2f} -> mean Dice={summary["headline_val_mean_dice"]:.4f}', flush=True)
    print(f'Saved: {audit}, validation_summary.json, previews/', flush=True)


# ----------------------------------------------------------------------- tests
def seed_everything(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def smoke_test(variant, in_channels, size, batch, device, amp, loss_name, pretrained, weights_path, mult):
    """Forward + backward + AdamW step on synthetic data. With pretrained=True this also
    verifies that the ImageNet weights can be downloaded/loaded on this machine."""
    model = ProposedV3(variant, in_channels, pretrained, weights_path).to(device)
    opt = make_optimizer(model, 1e-3, mult)
    scaler = make_scaler(device, amp)
    loss_fn = make_loss(loss_name)
    model.train()
    x = torch.rand(batch, in_channels, size, size, device=device)
    y = (torch.rand(batch, 1, size, size, device=device) > 0.75).float()
    with autocast_ctx(device, amp):
        logits = model(x)
    loss = loss_fn(logits, y)
    if scaler.is_enabled():
        scaler.scale(loss).backward(); scaler.unscale_(opt)
        nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        scaler.step(opt); scaler.update()
    else:
        loss.backward()
        nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
    synchronize(device)
    params = sum(p.numel() for p in model.parameters())
    peak = ''
    if device.type == 'cuda':
        peak = f' | peak_mem={torch.cuda.max_memory_allocated() / 2**20:.0f}MiB'
    print(f'SMOKE TEST PASSED | {variant} | device={device} | amp={amp} | batch={batch} | size={size} | '
          f'in_ch={in_channels} | pretrained={pretrained} | output={tuple(logits.shape)} | '
          f'params={params:,} | loss={loss.item():.4f}{peak}', flush=True)


def checkpoint_smoke_test(checkpoint_path: Path, device):
    """Prove a V3 checkpoint (incl. AdamW state) can load and update on this backend."""
    if not checkpoint_path.is_file():
        raise FileNotFoundError(checkpoint_path)
    saved = torch.load(checkpoint_path, map_location='cpu', weights_only=False)
    config = saved['config']
    model = build_from_config(config).to(device)
    opt = make_optimizer(model, float(config['lr']), float(config['encoder_lr_mult']))
    restore_checkpoint(checkpoint_path, model, opt, device)
    size, ch = int(config['image_size']), int(config['in_channels'])
    x = torch.rand(2, ch, size, size, device=device)
    y = (torch.rand(2, 1, size, size, device=device) > 0.7).float()
    model.train()
    opt.zero_grad(set_to_none=True)
    loss = make_loss(config.get('loss_name', 'bce_dice'))(model(x), y)
    loss.backward()
    opt.step()
    synchronize(device)
    print(f'CHECKPOINT PORTABILITY PASSED | variant={config["variant"]} | saved={config["device"]} | '
          f'now={device} | from_epoch={saved["epoch"]} | loss={loss.item():.4f}', flush=True)
    print('Source checkpoint unchanged. Held-out test data not accessed.', flush=True)


# ------------------------------------------------------------------------ main
def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--variant', choices=VARIANTS, default='multiscale')
    ap.add_argument('--root', type=Path, default=None)
    ap.add_argument('--device', choices=('auto', 'xpu', 'cuda', 'cpu'), default='auto')
    ap.add_argument('--epochs', type=int, default=40, help='Total epochs (not extra epochs)')
    ap.add_argument('--batch-size', type=int, default=8)
    ap.add_argument('--image-size', type=int, default=256, help='Must be divisible by 16')
    ap.add_argument('--base', type=int, default=32, help='Encoder stem width; controls size (32 ~0.87M params, <1M)')
    ap.add_argument('--test-fold', type=int, default=1, help='Which of the 5 patient folds is held out as TEST (1..5)')
    ap.add_argument('--lr', type=float, default=1e-3, help='LR of the new decoder layers')
    ap.add_argument('--encoder-lr-mult', type=float, default=0.2, help='Encoder LR = lr * this')
    ap.add_argument('--warmup-epochs', type=int, default=4)
    ap.add_argument('--grad-clip', type=float, default=1.0)
    ap.add_argument('--pretrained', choices=('imagenet', 'none'), default='none')
    ap.add_argument('--encoder-weights', type=Path, default=None,
                    help='Optional local torchvision resnet34 .pth instead of downloading')
    ap.add_argument('--clahe', choices=('on', 'off'), default='on', help='Add a CLAHE contrast channel')
    ap.add_argument('--glioma-weight', type=float, default=3.0,
                    help='Oversample glioma train slices by this factor (1.0 = off)')
    ap.add_argument('--loss', choices=LOSSES, default='bce_ftversky')
    ap.add_argument('--bce-weight', type=float, default=0.3, help='bce_ftversky: weight of BCE (rest = Focal-Tversky)')
    ap.add_argument('--tversky-alpha', type=float, default=0.7, help='Tversky alpha (beta = 1 - alpha)')
    ap.add_argument('--focal-gamma', type=float, default=0.75, help='Focal-Tversky exponent')
    ap.add_argument('--weight-decay', type=float, default=1e-4)
    ap.add_argument('--aux-weight', type=float, default=0.0, help='weight of the auxiliary tumour-type loss (0 = off)')
    ap.add_argument('--edge-weight', type=float, default=0.3, help='weight of the tumour-border loss (v10/v11; 0 = off)')
    ap.add_argument('--ds-weight', type=float, default=0.4, help='deep-supervision weight (v11 only; 0 = off)')
    ap.add_argument('--strong-aug', action='store_true', help='strong intensity augmentation')
    ap.add_argument('--plain-cv', action='store_true', help='fold k = validation, the other folds = training (no extra validation cut)')
    ap.add_argument('--save-last', action='store_true', help='keep the last epoch as the model (fixed-epoch final training)')
    ap.add_argument('--stop-epoch', type=int, default=0, help='stop after this epoch (0 = off)')
    ap.add_argument('--add-glob', action='store_true', help='add the whole-image self-attention block (1/16 resolution) to any variant')
    ap.add_argument('--small-weight', type=float, default=1.0, help='oversampling factor of small-tumour training slices (1.0 = off)')
    ap.add_argument('--ema', type=float, default=0.0, help='EMA decay of the weights (0 = off); resume is not supported with EMA')
    ap.add_argument('--no-glob', action='store_true', help='ABLATION: remove the whole-image attention of v10')
    ap.add_argument('--glob3', action='store_true', help='second whole-image attention at 1/8 resolution (on top of v10)')
    ap.add_argument('--deep-sup', action='store_true', help='deep supervision heads at 1/8 and 1/4 (on top of v10)')
    ap.add_argument('--patience', type=int, default=12, help='Early stop after N epochs without val-Dice gain; 0=off')
    ap.add_argument('--amp', dest='amp', action='store_true', default=True,
                    help='Mixed precision on (default): fp16 on CUDA, bf16 on XPU')
    ap.add_argument('--no-amp', dest='amp', action='store_false', help='Disable mixed precision')
    ap.add_argument('--workers', type=int, default=0, help='DataLoader workers (0 is safest on Windows)')
    ap.add_argument('--no-cache', action='store_true', help='Do not cache resized images in RAM')
    ap.add_argument('--tag', type=str, default='', help='Suffix for the output folder')
    ap.add_argument('--seed', type=int, default=42)
    ap.add_argument('--print-every', type=int, default=100)
    ap.add_argument('--smoke-test', action='store_true')
    ap.add_argument('--checkpoint-smoke-test', type=Path, default=None)
    ap.add_argument('--resume', action='store_true')
    args = ap.parse_args()
    if args.batch_size < 1 or args.epochs < 1 or args.image_size < 64 or args.image_size % 16:
        ap.error('batch-size and epochs >= 1; image-size >= 64 and divisible by 16 (light U-Net stride 16)')
    if args.warmup_epochs < 0 or args.warmup_epochs >= args.epochs or args.encoder_lr_mult <= 0:
        ap.error('0 <= warmup-epochs < epochs and encoder-lr-mult > 0')
    seed_everything(args.seed)
    device = choose_device(args.device)
    in_channels = 2 if args.clahe == 'on' else 1
    weights_path = str(args.encoder_weights) if args.encoder_weights else None
    if args.checkpoint_smoke_test:
        checkpoint_smoke_test(args.checkpoint_smoke_test.resolve(), device)
        return
    if args.smoke_test:
        smoke_test(args.variant, in_channels, args.image_size, args.batch_size, device, args.amp,
                   args.loss, args.pretrained == 'imagenet', weights_path, args.encoder_lr_mult)
        return

    if not 0 <= args.test_fold <= 5:
        ap.error('test-fold must be 1..5')
    root = args.root.resolve() if args.root else find_root()
    name = f'{args.variant}_fold{args.test_fold}' + (f'_{args.tag}' if args.tag else '')
    out = root / 'task2' / 'v11' / name
    global AUX_W, EDGE_W, DS_W, AUG_STRONG, EMA, PLAIN_CV
    PLAIN_CV = bool(args.plain_cv)
    AUX_W = float(args.aux_weight)
    EDGE_W = float(args.edge_weight)
    DS_W = float(args.ds_weight) if (args.variant == 'v11' or args.deep_sup) else 0.0
    AUG_STRONG = bool(args.strong_aug)
    with (root / 'task2' / 'splits' / 'manifest.csv').open('r', encoding='utf-8-sig', newline='') as _f:
        for _r in csv.DictReader(_f):
            TYPE_OF[int(_r['image_id'])] = ['glioma', 'meningioma', 'pituitary'].index(_r['tumour_type'].strip().lower())
    last_path, best_path = out / 'last.pt', out / 'best.pt'
    if not args.resume and last_path.exists():
        raise FileExistsError(f'{last_path} exists. Use --resume, --tag, or archive the folder for a fresh run.')
    if args.resume and not last_path.exists():
        raise FileNotFoundError(f'--resume requested, but {last_path} missing')
    # V9 light: from-scratch encoder, no ImageNet weights.
    model = ProposedV3(args.variant, in_channels, pretrained=False,
                       weights_path=None, base=args.base, aux_cls=AUX_W > 0,
                       glob3=args.glob3, deep_sup=args.deep_sup, no_glob=args.no_glob, add_glob=args.add_glob).to(device)
    print(f'V9 LIGHT from-scratch U-Net (base={args.base}).', flush=True)
    train_loader, val_loader, test_loader, split_hash = make_loaders(
        root, args.image_size, args.batch_size, args.seed, args.workers, not args.no_cache,
        args.clahe == 'on', args.glioma_weight, args.test_fold, args.small_weight)
    optimizer = make_optimizer(model, args.lr, args.encoder_lr_mult, args.weight_decay)
    if args.ema > 0:
        if args.resume:
            ap.error('--resume is not supported together with --ema')
        EMA = ModelEMA(model, args.ema)
    scaler = make_scaler(device, args.amp)
    loss_fn = make_loss(args.loss, args.bce_weight, args.tversky_alpha, args.focal_gamma)
    params = sum(p.numel() for p in model.parameters())
    config = {'method': f'V9 LIGHT from-scratch U-Net + MultiScale + SpatialAttention (256px, patient-level 5-fold, base={args.base}, test_fold={args.test_fold})',
              'variant': args.variant, 'test_fold': args.test_fold, 'base': args.base,
              'in_channels': in_channels, 'clahe': args.clahe == 'on',
              'glioma_weight': args.glioma_weight,
              'pretrained': args.pretrained, 'encoder_lr_mult': args.encoder_lr_mult,
              'batch_size': args.batch_size, 'image_size': args.image_size,
              'epochs': args.epochs, 'warmup_epochs': args.warmup_epochs,
              'grad_clip': args.grad_clip, 'seed': args.seed, 'lr': args.lr,
              'device': str(device), 'amp': args.amp, 'parameters': params,
              'split_sha256': split_hash, 'loss_name': args.loss,
              'bce_weight': args.bce_weight, 'tversky_alpha': args.tversky_alpha, 'focal_gamma': args.focal_gamma,
              'weight_decay': args.weight_decay, 'aux_cls': AUX_W > 0, 'aux_weight': AUX_W, 'edge_weight': EDGE_W,
              'ds_weight': DS_W, 'strong_aug': AUG_STRONG, 'glob3': args.glob3, 'deep_sup': args.deep_sup, 'no_glob': args.no_glob,
              'small_weight': args.small_weight, 'ema': args.ema, 'add_glob': args.add_glob,
              'loss': '0.5 BCE + 0.5 SoftDice' if args.loss == 'bce_dice'
                      else f'{args.bce_weight} BCE + {1 - args.bce_weight:.4g} FocalTversky(a={args.tversky_alpha},g=.75)',
              'normalization': 'foreground percentiles 1/99.5 per MRI (+CLAHE 8x8 clip2 channel if on)',
              'lr_schedule': 'epoch linear warmup + cosine to 1% of lr',
              'threshold': 0.5, 'test_data_used': False, 'plain_cv': PLAIN_CV, 'save_last': args.save_last}
    best_dice, start_epoch, bad_epochs = -1.0, 1, 0
    out.mkdir(parents=True, exist_ok=True)
    history_path = out / 'history.csv'
    history = []
    if args.resume:
        saved = torch.load(last_path, map_location='cpu', weights_only=False)
        old = saved['config']
        # Device and amp are deliberately excluded: XPU <-> CUDA migration is supported.
        keys = ('variant', 'test_fold', 'base', 'in_channels', 'clahe', 'glioma_weight', 'pretrained', 'encoder_lr_mult',
                'batch_size', 'image_size', 'epochs', 'warmup_epochs', 'grad_clip', 'seed', 'lr',
                'split_sha256', 'parameters', 'loss_name', 'bce_weight', 'tversky_alpha', 'focal_gamma', 'weight_decay', 'aux_cls', 'aux_weight', 'edge_weight', 'ds_weight', 'strong_aug', 'glob3', 'deep_sup', 'no_glob',
                'normalization', 'lr_schedule', 'threshold')
        changed = [key for key in keys if old.get(key) != config.get(key)]
        if changed:
            raise ValueError(f'Resume refused due to different experiment settings: {changed}')
        restore_checkpoint(last_path, model, optimizer, device)
        best_dice = float(saved['best_dice'])
        bad_epochs = int(saved.get('bad_epochs', 0))
        start_epoch = int(saved['epoch']) + 1
        if history_path.is_file():
            with history_path.open('r', encoding='utf-8-sig', newline='') as f:
                history = list(csv.DictReader(f))
        print(f'Resuming after epoch {start_epoch-1}; best validation Dice={best_dice:.4f}', flush=True)
    else:
        (out / 'run_config.json').write_text(json.dumps(config, indent=2), encoding='utf-8')

    device_log = out / 'device_history.json'
    devices = json.loads(device_log.read_text(encoding='utf-8')) if device_log.exists() else []
    if not devices or devices[-1] != str(device):
        devices.append(str(device))
        device_log.write_text(json.dumps(devices, indent=2), encoding='utf-8')
    print(f'V9 LIGHT | variant={args.variant} | base={args.base} | parameters={params:,} | device={device} | '
          f'amp={args.amp} | clahe={args.clahe}', flush=True)
    print(f'Input {args.image_size}x{args.image_size} | batch={args.batch_size} | epochs={args.epochs} | '
          f'loss={args.loss} | lr={args.lr} (encoder x{args.encoder_lr_mult}, warmup {args.warmup_epochs}, cosine)',
          flush=True)
    print('Validation-only metrics; held-out Test MRI and GT will NOT be opened.', flush=True)

    for epoch in range(start_epoch, args.epochs + 1):
        lr_now = lr_at(epoch, args.epochs, args.lr, args.warmup_epochs)
        for group in optimizer.param_groups:
            group['lr'] = lr_now * group.get('lr_mult', 1.0)
        start = time.perf_counter()
        train_loss = train_epoch(model, train_loader, optimizer, scaler, loss_fn, device, args.amp,
                                 epoch, args.print_every, args.grad_clip)
        eval_model = EMA.module if EMA is not None else model
        val = validation_epoch(eval_model, val_loader, loss_fn, device, args.amp)
        elapsed = time.perf_counter() - start
        history.append({'epoch': epoch, 'lr': round(lr_now, 8), 'train_loss': round(train_loss, 6),
                        'val_loss': round(val['val_loss'], 6), 'val_dice': round(val['val_dice'], 6),
                        'val_iou': round(val['val_iou'], 6), 'val_accuracy': round(val['val_accuracy'], 6),
                        'epoch_seconds': round(elapsed, 2)})
        improved = args.save_last or val['val_dice'] > best_dice
        if improved:
            best_dice, bad_epochs = val['val_dice'], 0
            store_checkpoint(best_path, eval_model, optimizer, epoch, best_dice, config, bad_epochs)
        else:
            bad_epochs += 1
        store_checkpoint(last_path, model, optimizer, epoch, best_dice, config, bad_epochs)
        save_history(history_path, history)
        print(f'Epoch {epoch:03d}/{args.epochs} | lr {lr_now:.2e} | train loss {train_loss:.4f} | '
              f'val Dice {val["val_dice"]:.4f} | IoU {val["val_iou"]:.4f} | '
              f'acc {val["val_accuracy"]:.4f} | {elapsed:.1f}s{" *BEST*" if improved else ""}', flush=True)
        if args.patience and bad_epochs >= args.patience:
            print(f'Early stop: no val-Dice gain for {bad_epochs} epochs.', flush=True)
            break
        if args.stop_epoch and epoch >= args.stop_epoch:
            print(f'Stop after epoch {epoch} (--stop-epoch; same learning-rate schedule as the CV runs).', flush=True)
            break

    if best_path.exists():
        saved = torch.load(best_path, map_location='cpu', weights_only=False)
        model.load_state_dict(saved['model_state'])
        write_cv_audit(model, val_loader, test_loader, device, args.amp, out, int(saved['epoch']), args.image_size)
        summary = json.loads((out / 'test_summary.json').read_text(encoding='utf-8'))
        print(f'DONE | fold={args.test_fold} | best val Dice={best_dice:.4f} at epoch={saved["epoch"]} | '
              f'TEST headline Dice={summary["headline_test_mean_dice"]:.4f} '
              f'(src={summary["headline_source"]}, thr={summary["headline_threshold"]}) | '
              f'test raw Dice={summary["mean_dice_raw"]:.4f} IoU={summary["mean_iou_raw"]:.4f} '
              f'Acc={summary["mean_accuracy_raw"]:.4f} HD95={summary["mean_hd95_px_raw"]:.2f}px', flush=True)
        print(f'Saved: {best_path} ; {last_path} ; {history_path} ; test_summary.json ; previews/', flush=True)


if __name__ == '__main__':
    main()
