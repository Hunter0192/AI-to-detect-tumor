"""
BRISC 2025 - Task 1: semi-automatic tumour segmentation (classical image processing, no ML)
Core method: GrowCut (cellular automaton) + glioma rim rule

Pipeline:
  1. resize (pad to square -> 512x512)
  2. rescale brightness (1st-99th percentile of head)
  3. smooth noise, keep edges (anisotropic diffusion)
  4. skull stripping: layer 1 (peel skull) + layer 2 (cut eyes/face/neck) + layer 3 (protect clicks, fixed 30%)
  5. size estimate per click (ray casting)
  6. GrowCut with click / background markers, then rim rule (bright rim around darker core)
  7. back to original image size

Usage:
  mouse clicks : python task1_pipeline_growcut.py --pick                 (choose image in a file dialog)
                 python task1_pipeline_growcut.py --pick --image img.jpg
                 left click = add click, right click = undo, R = reset, Enter/Space = run, Esc = cancel
  typed clicks : python task1_pipeline_growcut.py --image img.jpg --clicks "250,180;300,210" [--mask gt.png]
  auto clicks  : python task1_pipeline_growcut.py --image img.jpg --mask gt.png
  evaluate     : python task1_pipeline_growcut.py --folder .../segmentation_task/test [--n 100]
                 (clicks are simulated from the ground-truth masks)
  results are saved to OUT_DIR (change with --outdir)

Requires: numpy, opencv-python, scipy
"""
import argparse, os, time
import numpy as np, cv2
from scipy import ndimage as ndi

SIZE = 512
OUT_DIR = r'D:\MVI Project\task1\Diagnosis+Test Images'   # default save location

# ---------------- 1. resize ----------------
def to_square(img, interp=None):
    # pad to square (centred), then resize to SIZE x SIZE
    h, w = img.shape
    s = max(h, w)
    pad = np.zeros((s, s), img.dtype)
    y0, x0 = (s - h) // 2, (s - w) // 2
    pad[y0:y0 + h, x0:x0 + w] = img
    if interp is None:
        interp = cv2.INTER_AREA if s > SIZE else cv2.INTER_CUBIC
    info = dict(h=h, w=w, s=s, y0=y0, x0=x0)
    return cv2.resize(pad, (SIZE, SIZE), interpolation=interp), info

def from_square(mask512, info):
    # undo resize + padding (mask back to original size)
    m = cv2.resize(mask512.astype(np.uint8), (info['s'], info['s']), interpolation=cv2.INTER_NEAREST)
    return m[info['y0']:info['y0'] + info['h'], info['x0']:info['x0'] + info['w']] > 0

def click_to_square(x, y, info):
    # original (x, y) -> (row, col) in 512 image
    k = SIZE / info['s']
    return int(round((y + info['y0']) * k)), int(round((x + info['x0']) * k))

# ---------------- 2. rescale ----------------
def head_mask(g):
    # everything that is not background air
    t, _ = cv2.threshold(g, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    m = (g > 0.35 * t).astype(np.uint8)
    m = cv2.morphologyEx(m, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (15, 15)))
    n, lab, st, _ = cv2.connectedComponentsWithStats(m, 8)
    if n > 1:
        m = lab == (1 + st[1:, 4].argmax())
    return ndi.binary_fill_holes(m)

def rescale(g):
    # 1st..99th percentile of head pixels -> 0..255
    lo, hi = np.percentile(g[head_mask(g)], [1, 99])
    return np.clip((g.astype(np.float32) - lo) / max(hi - lo, 1) * 255, 0, 255).astype(np.uint8)

# ---------------- 3. smoothing ----------------
def anisotropic_diffusion(g, iters=10, K=10.0, lam=0.2):
    # Perona-Malik: smooth inside regions, stop at edges
    u = g.astype(np.float32).copy()
    c = lambda d: np.exp(-(d / K) ** 2)
    for _ in range(iters):
        p = np.pad(u, 1, mode='edge')
        dN, dS = p[:-2, 1:-1] - u, p[2:, 1:-1] - u
        dE, dW = p[1:-1, 2:] - u, p[1:-1, :-2] - u
        u += lam * (c(dN) * dN + c(dS) * dS + c(dE) * dE + c(dW) * dW)
    return np.clip(u, 0, 255).astype(np.uint8)

def preprocess(g):
    return anisotropic_diffusion(rescale(g))

# ---------------- 4a. layer 1: peel skull ----------------
def peel_skull(f, n_ang=720, max_depth_frac=0.32, dark_frac=0.3, brain_frac=0.65, bright_frac=1.25, run=3, smooth=21):
    # rays from head centre; walk inward from head edge:
    # first bright layer (scalp/skull) -> first very dark band (inner bone + CSF) -> cut where brain starts
    head = head_mask(f)
    h, w = f.shape
    dt = cv2.distanceTransform(head.astype(np.uint8), cv2.DIST_L2, 5)
    R = np.sqrt(head.sum() / np.pi)
    core = dt > 0.25 * R
    ref = np.median(f[core]) if core.any() else np.median(f[head])
    t_dark, t_brain = dark_frac * ref, brain_frac * ref
    maxd = int(max_depth_frac * R)
    cy, cx = ndi.center_of_mass(core if core.any() else head)

    ang = np.linspace(0, 2 * np.pi, n_ang, endpoint=False)
    rmax = int(np.hypot(h, w))
    rr = np.arange(rmax, dtype=np.float32)
    Y = cy + np.outer(np.sin(ang), rr)
    X = cx + np.outer(np.cos(ang), rr)
    inside = (Y >= 0) & (Y <= h - 1) & (X >= 0) & (X <= w - 1)
    Hs = (ndi.map_coordinates(head.astype(np.float32), [Y, X], order=0, cval=0) > 0.5) & inside
    Gs = ndi.map_coordinates(f.astype(np.float32), [Y, X], order=1, cval=0)
    edge = np.where((~Hs).any(1), (~Hs).argmax(1), rmax)

    depth = np.full(n_ang, np.nan)
    for a in range(n_ang):
        e = edge[a]
        if e < 5:
            continue
        ei = min(e, rmax - 1)
        ye, xe = Y[a, ei], X[a, ei]
        if not inside[a, ei] or ye < 2 or xe < 2 or ye > h - 3 or xe > w - 3:
            depth[a] = 0                      # head touches image border: peel nothing
            continue
        prof = Gs[a, max(0, e - 1 - maxd):e][::-1]   # inward profile
        if len(prof) < 10:
            continue
        bright = np.where(prof > max(bright_frac * ref, 0.6 * prof.max()))[0]
        if len(bright) == 0:
            continue
        start = bright[0] + 1
        dark = np.where(prof[start:] < t_dark)[0]
        if len(dark) == 0:
            continue
        ok = prof > t_brain
        for j in range(start + dark[0] + 1, len(prof) - run + 1):
            if ok[j:j + run].all():
                depth[a] = j
                break

    valid = ~np.isnan(depth)
    if valid.sum() < 0.2 * n_ang:             # no skull ring found
        return head
    idx = np.arange(n_ang)
    d = np.interp(idx, idx[valid], depth[valid], period=n_ang)   # fill missing rays
    d = np.clip(ndi.median_filter(d, size=smooth, mode='wrap'), 0, maxd)
    rin = edge - d
    yy, xx = np.mgrid[:h, :w]
    pa = np.round(np.arctan2(yy - cy, xx - cx) % (2 * np.pi) / (2 * np.pi) * n_ang).astype(int) % n_ang
    out = head & (np.hypot(yy - cy, xx - cx) < rin[pa])
    out = cv2.morphologyEx(out.astype(np.uint8), cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5)))
    return ndi.binary_fill_holes(out > 0)

# ---------------- 4b. layer 2: cut eyes / face / neck ----------------
def disk_se(r):
    return cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * r + 1, 2 * r + 1))

def cut_face(f, peel, clicks, thr_frac=0.5, open_frac=0.13, keep_frac=0.1, near_frac=1.0):
    # drop dark pixels, big opening to split off eyes/face/neck,
    # keep piece nearest the click (+ big nearby pieces), grow back through tissue
    dt = cv2.distanceTransform(peel.astype(np.uint8), cv2.DIST_L2, 5)
    R = np.sqrt(peel.sum() / np.pi)
    ref = np.median(f[dt > 0.3 * dt.max()])
    tissue = (peel & (f > thr_frac * ref)).astype(np.uint8)
    r = max(4, int(open_frac * R))
    op = cv2.morphologyEx(tissue, cv2.MORPH_OPEN, disk_se(r))
    n, lab, st, cen = cv2.connectedComponentsWithStats(op, 8)
    if n <= 1:
        return peel
    if len(clicks):
        y0, x0 = clicks[0]
        dist = [ndi.distance_transform_edt(lab != k)[y0, x0] for k in range(1, n)]
        score = [st[k, 4] / (1 + dist[k - 1] / (0.25 * R)) for k in range(1, n)]
    else:
        cy, cx = np.unravel_index(dt.argmax(), dt.shape)
        score = [st[k, 4] / (1 + np.hypot(cen[k][0] - cx, cen[k][1] - cy) / (0.5 * R)) for k in range(1, n)]
    main = 1 + int(np.argmax(score))
    keep = [main]
    for k in range(1, n):
        if k != main and st[k, 4] >= keep_frac * st[main, 4] and \
           np.hypot(cen[k][0] - cen[main][0], cen[k][1] - cen[main][1]) <= near_frac * R:
            keep.append(k)                    # e.g. other hemisphere
    brain = np.isin(lab, keep).astype(np.uint8)
    for _ in range(r):                        # geodesic reconstruction
        brain = cv2.dilate(brain, disk_se(1)) & tissue
    brain = cv2.morphologyEx(brain, cv2.MORPH_CLOSE, disk_se(max(3, r // 2)))
    return ndi.binary_fill_holes(brain) & peel

# ---------------- 4c. layer 3: protect clicks ----------------
def protect(mask, clicks, head_r, frac=0.30):
    # always keep a fixed circle (30% of head radius) around each click
    yy, xx = np.mgrid[:mask.shape[0], :mask.shape[1]]
    out = mask.copy()
    for (y, x) in clicks:
        out |= (yy - y) ** 2 + (xx - x) ** 2 <= (frac * head_r) ** 2
    return out

def skull_strip(f, clicks):
    l1 = peel_skull(f)
    l2 = cut_face(f, l1, clicks)
    return protect(l2, clicks, np.sqrt(l1.sum() / np.pi))

# ---------------- 5. size estimate (ray casting) ----------------
RAY_ANG = np.linspace(0, 2 * np.pi, 32, endpoint=False)
RMIN, RMAX = 6, 150
RAY_DIST = np.arange(1, RMAX + 1, dtype=np.float32)

def ray_radius(f, y, x, tol=0.35, q=0.7, run=3):
    # 32 rays; each stops where brightness leaves seed mean +-35% for 3 px; take 70th percentile
    mu = f[max(0, y - 3):y + 4, max(0, x - 3):x + 4].astype(np.float32).mean()
    ys = y + np.outer(np.sin(RAY_ANG), RAY_DIST)
    xs = x + np.outer(np.cos(RAY_ANG), RAY_DIST)
    prof = ndi.map_coordinates(f.astype(np.float32), [ys.ravel(), xs.ravel()], order=1, cval=0).reshape(len(RAY_ANG), -1)
    out = (np.abs(prof - mu) > tol * max(mu, 10)).astype(float)
    sustained = np.apply_along_axis(lambda r: np.convolve(r, np.ones(run), 'valid') >= run, 1, out)
    d = np.where(sustained.any(1), sustained.argmax(1) + 1, RMAX)
    return float(np.clip(np.quantile(d, q), RMIN, RMAX))

# ---------------- 6. GrowCut + rim rule ----------------
def build_markers(shape, clicks, radii, brain, k=2.5, fg_a=0.35):
    # 1 = tumour disk at click, 2 = background (beyond k*radius, or outside brain mask)
    yy, xx = np.mgrid[:shape[0], :shape[1]]
    fg = np.zeros(shape, bool); near = np.zeros(shape, bool); safe = np.zeros(shape, bool)
    for (y, x), r in zip(clicks, radii):
        d2 = (yy - y) ** 2 + (xx - x) ** 2
        fg |= d2 <= max(2, fg_a * r) ** 2
        near |= d2 <= (k * r) ** 2
        safe |= d2 <= r ** 2
    bg = ~near | (~brain & ~safe)
    m = np.zeros(shape, np.int32)
    m[bg] = 2
    m[fg] = 1
    return m

def keep_clicked(seg, clicks):
    # keep regions containing a click, fill holes
    n, cc = cv2.connectedComponents(seg.astype(np.uint8), connectivity=8)
    ids = {cc[y, x] for y, x in clicks} - {0}
    return ndi.binary_fill_holes(np.isin(cc, list(ids))) if ids else np.zeros_like(seg, bool)

SHIFTS = [(-1, 0), (1, 0), (0, -1), (0, 1), (-1, -1), (-1, 1), (1, -1), (1, 1)]

def growcut(c, markers, max_iter=400):
    # cellular automaton: each pixel is conquered by a neighbour whose
    # strength x similarity is higher than its own strength
    lab = markers.copy()
    th = (markers > 0).astype(np.float32)          # seeds start with strength 1
    cmax = max(float(c.max() - c.min()), 1.0)
    h, w = c.shape
    for _ in range(max_iter):
        lp, tp, cp = np.pad(lab, 1), np.pad(th, 1), np.pad(c, 1)
        new_lab, new_th = lab.copy(), th.copy()
        changed = False
        for dy, dx in SHIFTS:
            ln = lp[1 + dy:1 + dy + h, 1 + dx:1 + dx + w]
            tn = tp[1 + dy:1 + dy + h, 1 + dx:1 + dx + w]
            cn = cp[1 + dy:1 + dy + h, 1 + dx:1 + dx + w]
            attack = (1 - np.abs(c - cn) / cmax) * tn
            win = (attack > new_th) & (ln > 0)
            if win.any():
                new_lab[win] = ln[win]
                new_th[win] = attack[win]
                changed = True
        lab, th = new_lab, new_th
        if not changed:
            break
    return lab

def growcut_segment(f, markers, clicks, margin=10):
    # run on crop around unlabelled area (speed)
    ys, xs = np.where(markers != 2)
    y0, y1 = max(0, ys.min() - margin), min(f.shape[0], ys.max() + margin + 1)
    x0, x1 = max(0, xs.min() - margin), min(f.shape[1], xs.max() + margin + 1)
    lab = growcut(f[y0:y1, x0:x1].astype(np.float32), markers[y0:y1, x0:x1])
    seg = np.zeros(f.shape, bool)
    seg[y0:y1, x0:x1] = lab == 1
    return keep_clicked(seg, clicks)

def rim_rule(seg, f, brain, clicks, radii, band=0.25, contrast=1.1):
    # if a brighter band surrounds the region (enhancing rim around darker core),
    # add the bright band pixels and fill holes
    if not seg.any():
        return seg
    r = max(3, int(band * np.mean(radii)))
    se = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * r + 1, 2 * r + 1))
    ring = (cv2.dilate(seg.astype(np.uint8), se) > 0) & ~seg & brain
    if not ring.any():
        return seg
    t = contrast * np.median(f[seg].astype(float))
    if np.median(f[ring].astype(float)) < t:       # no brighter rim
        return seg
    out = ndi.binary_fill_holes(seg | (ring & (f >= t)))
    return keep_clicked(out, clicks)

# ---------------- full pipeline ----------------
def segment(gray, clicks_xy):
    """gray: original grayscale image; clicks_xy: [(x, y), ...] in original coordinates.
    Returns tumour mask (original size) and 512-space intermediates."""
    g, info = to_square(gray)
    clicks = [click_to_square(x, y, info) for x, y in clicks_xy]
    f = preprocess(g)
    brain = skull_strip(f, clicks)
    radii = [ray_radius(f, y, x) for y, x in clicks]
    markers = build_markers(f.shape, clicks, radii, brain)
    seg512 = growcut_segment(f, markers, clicks)
    seg512 = rim_rule(seg512, f, brain, clicks, radii)
    return from_square(seg512, info), dict(f=f, brain=brain, radii=radii, markers=markers, seg512=seg512, clicks=clicks)

# ---------------- helpers for testing ----------------
def simulate_clicks(mask):
    # one click per tumour piece: deepest point inside it (skip tiny pieces)
    n, lab, st, _ = cv2.connectedComponentsWithStats(mask.astype(np.uint8), 8)
    if n <= 1:
        return []
    big = st[1:, 4].max()
    pts = []
    for k in range(1, n):
        if st[k, 4] < max(30, 0.05 * big):
            continue
        dt = cv2.distanceTransform((lab == k).astype(np.uint8), cv2.DIST_L2, 5)
        y, x = np.unravel_index(dt.argmax(), dt.shape)
        pts.append((int(x), int(y)))
    return pts

def dice(a, b):
    s = a.sum() + b.sum()
    return 1.0 if s == 0 else 2 * (a & b).sum() / s

def save_overlay(path, gray, seg, gt=None, clicks_xy=()):
    v = cv2.cvtColor(gray, cv2.COLOR_GRAY2BGR)
    for m, col in ([(gt, (0, 255, 0))] if gt is not None else []) + [(seg, (0, 0, 255))]:
        cs, _ = cv2.findContours(m.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
        cv2.drawContours(v, cs, -1, col, 2)
    for x, y in clicks_xy:
        cv2.drawMarker(v, (int(x), int(y)), (255, 0, 255), cv2.MARKER_CROSS, 14, 2)
    cv2.imwrite(path, v)

def pick_clicks(gray, win='Click tumour(s): L=add  R=undo  r=reset  Enter=run  Esc=cancel'):
    # show image, collect mouse clicks (original-pixel coordinates)
    h, w = gray.shape
    s = min(900.0 / max(h, w), 3.0)                 # fit to screen, enlarge small images
    disp = cv2.resize(gray, (int(w * s), int(h * s)), interpolation=cv2.INTER_LINEAR if s > 1 else cv2.INTER_AREA)
    pts = []
    def redraw():
        v = cv2.cvtColor(disp, cv2.COLOR_GRAY2BGR)
        for x, y in pts:
            cv2.drawMarker(v, (int(x * s), int(y * s)), (255, 0, 255), cv2.MARKER_CROSS, 20, 2)
        cv2.putText(v, '%d click(s) - Enter to run' % len(pts), (10, 25), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 255), 2)
        cv2.imshow(win, v)
    def on_mouse(ev, x, y, flags, param):
        if ev == cv2.EVENT_LBUTTONDOWN:
            pts.append((min(w - 1, int(round(x / s))), min(h - 1, int(round(y / s))))); redraw()
        elif ev == cv2.EVENT_RBUTTONDOWN and pts:
            pts.pop(); redraw()
    cv2.namedWindow(win, cv2.WINDOW_AUTOSIZE)
    cv2.setMouseCallback(win, on_mouse)
    redraw()
    while True:
        k = cv2.waitKey(20) & 0xFF
        if k in (13, 10, 32):                       # Enter / Space
            break
        if k == 27:                                 # Esc
            pts = None; break
        if k in (ord('r'), ord('R')):
            pts.clear(); redraw()
        if cv2.getWindowProperty(win, cv2.WND_PROP_VISIBLE) < 1:   # window closed
            break
    cv2.destroyAllWindows()
    return pts

def show_result(path, title='Result (any key to close)'):
    v = cv2.imread(path)
    h, w = v.shape[:2]
    s = min(900.0 / max(h, w), 3.0)
    cv2.imshow(title, cv2.resize(v, (int(w * s), int(h * s))))
    cv2.waitKey(0)
    cv2.destroyAllWindows()

def choose_image():
    # file dialog (tkinter is part of standard Python on Windows)
    import tkinter as tk
    from tkinter import filedialog
    root = tk.Tk(); root.withdraw()
    p = filedialog.askopenfilename(title='Choose an MRI image', filetypes=[('Images', '*.jpg *.jpeg *.png *.bmp *.tif'), ('All', '*.*')])
    root.destroy()
    return p

def find_mask(image_path):
    # BRISC layout: .../images/<name>.jpg -> .../masks/<name>.png (used only for Dice + green outline)
    d, nm = os.path.split(image_path)
    p = os.path.join(os.path.dirname(d), 'masks', os.path.splitext(nm)[0] + '.png')
    return p if os.path.exists(p) else None

def out_paths(image_path, out, outdir):
    if out:
        base = os.path.splitext(out)[0]
    else:
        try:
            os.makedirs(outdir, exist_ok=True)
        except OSError:                             # e.g. no D: drive -> save next to the image
            print('cannot use', outdir, '- saving next to the image')
            outdir = os.path.dirname(os.path.abspath(image_path))
        base = os.path.join(outdir, os.path.splitext(os.path.basename(image_path))[0] + '_seg')
    return base + '.png', base + '_mask.png'

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--image'); ap.add_argument('--clicks', help='"x,y;x,y" in original pixels')
    ap.add_argument('--pick', action='store_true', help='click the tumour(s) with the mouse')
    ap.add_argument('--mask'); ap.add_argument('--out', help='output file (overrides --outdir)')
    ap.add_argument('--outdir', default=OUT_DIR, help='folder for results')
    ap.add_argument('--folder', help='segmentation_task/<split> folder with images/ and masks/')
    ap.add_argument('--n', type=int, default=0, help='limit number of images (0 = all)')
    a = ap.parse_args()

    if a.pick and not a.image:
        a.image = choose_image()
        if not a.image:
            raise SystemExit('no image chosen')

    if a.image:
        gray = cv2.imread(a.image, cv2.IMREAD_GRAYSCALE)
        if gray is None:
            raise SystemExit('cannot read image: ' + a.image)
        mask_path = a.mask or (find_mask(a.image) if a.pick else None)
        gt = cv2.imread(mask_path, cv2.IMREAD_GRAYSCALE) > 127 if mask_path else None
        if a.pick:
            clicks = pick_clicks(gray)
            if not clicks:
                raise SystemExit('cancelled / no clicks')
            print('clicks (x,y):', ';'.join('%d,%d' % p for p in clicks))
        elif a.clicks:
            clicks = [tuple(int(v) for v in p.split(',')) for p in a.clicks.split(';')]
        elif gt is not None:
            clicks = simulate_clicks(gt)
        else:
            raise SystemExit('give --pick, --clicks or --mask')
        t0 = time.time()
        seg, _ = segment(gray, clicks)
        print('segmented in %.1fs' % (time.time() - t0))
        if gt is not None:
            print('Dice %.3f' % dice(seg, gt))
        overlay, maskfile = out_paths(a.image, a.out, a.outdir)
        cv2.imwrite(maskfile, seg.astype(np.uint8) * 255)
        save_overlay(overlay, gray, seg, gt, clicks)
        print('saved', overlay)
        print('saved', maskfile)
        if a.pick:
            show_result(overlay)

    elif a.folder:
        names = sorted(os.listdir(os.path.join(a.folder, 'images')))
        if a.n:
            names = names[::max(1, len(names) // a.n)][:a.n]
        res = {}
        t0 = time.time()
        for i, nm in enumerate(names):
            gray = cv2.imread(os.path.join(a.folder, 'images', nm), cv2.IMREAD_GRAYSCALE)
            gt = cv2.imread(os.path.join(a.folder, 'masks', nm[:-4] + '.png'), cv2.IMREAD_GRAYSCALE) > 127
            clicks = simulate_clicks(gt)
            if not clicks:
                continue
            seg, _ = segment(gray, clicks)
            res.setdefault(nm.split('_')[3], []).append(dice(seg, gt))
            if (i + 1) % 20 == 0:
                print('%d/%d  %.1fs' % (i + 1, len(names), time.time() - t0))
        for c in sorted(res):
            print('%s  n=%d  mean Dice %.3f  median %.3f' % (c, len(res[c]), np.mean(res[c]), np.median(res[c])))
        print('average of tumour types: %.3f' % np.mean([np.mean(v) for v in res.values()]))
    else:
        ap.print_help()

if __name__ == '__main__':
    main()
