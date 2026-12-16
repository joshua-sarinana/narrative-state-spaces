"""Reproduce the two matched rows of Figure S5 from the numerical workflow."""
from __future__ import annotations

import csv
import hashlib
import json
import math
from pathlib import Path

import numpy as np
from PIL import Image
import matplotlib as mpl
mpl.use("Agg")
from matplotlib.figure import Figure
from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.text import Text


SPECS = [(10, "D4_K10_L9_U47", "ABC", "4-D ten-basin"),
         (6, "D4_K6_L8_U50", "DEF", "4-D six-basin")]
GAMMA, N = 0.90, 10_000
DIMS = ["Dim0", "Dim1", "Dim2", "Dim3"]
ALIGN = ["terrain_x", "terrain_y", "predictive_x", "predictive_y"]
PALETTE = ["#1f77b4", "#ff7f0e", "#2ca02c", "#d62728", "#9467bd",
           "#8c564b", "#e377c2", "#7f7f7f", "#bcbd22", "#17becf"]
AREA, FILLED_LW, OPEN_LW = 55, 0.65, 1.25
LINE_COLOR, LINE_LW = "#B1B6BC", 0.75
TOL = 2e-12


def require(ok, why):
    if not ok:
        raise RuntimeError(why)


def check(x, y, what, atol=TOL):
    a, b = np.asarray(x, dtype=float), np.asarray(y, dtype=float)
    require(a.shape == b.shape and np.isfinite(a).all() and np.isfinite(b).all(),
            f"{what} has wrong dimensions or a nonfinite entry")
    err = float(np.max(np.abs(a - b)))
    require(err <= atol, f"{what} failed, maximum absolute error {err:.17g}")
    return err


def digest(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()


def write_json(p, value):
    p.write_text(json.dumps(value, indent=2, ensure_ascii=False, allow_nan=False) + "\n",
                 encoding="utf-8")


def rows(p):
    with p.open(newline="", encoding="utf-8-sig") as f:
        return list(csv.DictReader(f))


def write_rows(path, fields, records):
    with path.open("w", encoding="utf-8", newline="") as f:
        w = csv.writer(f, lineterminator="\n")
        w.writerow(fields)
        for row in records:
            w.writerow([repr(float(x)) if isinstance(x, (float, np.floating)) else x
                        for x in row])


def values(records, fields):
    return np.array([[float(r[c]) for c in fields] for r in records], dtype=np.float64)


def matrix(path, labels, columns=None, index=""):
    records = rows(path)
    if columns is None:
        columns = labels
    require([r[index] for r in records] == labels and list(records[0]) == [index]+columns,
            f"Wrong row or column labels in {path.name}")
    return values(records, columns)



def distances(x):
    return np.sqrt(((x[:, None, :] - x[None, :, :])**2).sum(axis=2))


def center_scale(x):
    centered = x - x.mean(0, keepdims=True)
    n = np.sqrt(np.sum(centered * centered))
    require(n > 0, "Constant configuration")
    return centered / n


def disparity(x, y):
    # Basin-major reduction in double precision, matching the saved run.
    delta = np.ascontiguousarray(x - y, dtype=np.float64)
    return float(np.sum(delta * delta))


def orthogonal_fit(x, y):
    """REFIT analysis_methods.py. The singular values do not rescale either map."""
    x, y = center_scale(x), center_scale(y)
    u, _, vt = np.linalg.svd(y.T @ x)
    q = u @ vt
    return x, y @ q, q


def check_null(folder, x, y, diag, obs):
    """Replay, in order, the stored label permutations. Preserve repeated draws."""
    bank = np.load(folder/"common_label_permutations.npy", allow_pickle=False)
    k = len(x)
    require(bank.shape == (N, k) and bank.dtype.kind in "iu" and
            np.all(np.sort(bank, axis=1) == np.arange(k)), "Invalid permutation bank")
    with (folder/"permutation_nulls.csv").open(encoding="utf-8-sig", newline="") as f:
        reader = csv.reader(f)
        head = next(reader)
        ix, col = head.index("permutation"), head.index("procrustes_disparity")
        pairs = [(int(r[ix]), float(r[col])) for r in reader]
    require([p[0] for p in pairs] == list(range(1, N+1)), "Invalid null draw IDs")
    null = np.array([p[1] for p in pairs])
    observed = float(diag["procrustes_disparity"])
    check(obs, observed, "Observed disparity from the saved coordinates")
    # The archived scalar is the test cutoff. The 20 K6 identity draws equal
    # that scalar. Do not compare one platform's recomputed cutoff to another
    # platform's nulls, or round the cutoff before counting.
    hits = null <= observed
    ties = null == observed
    identity = (bank == np.arange(k)).all(axis=1)
    require(np.array_equal(ties, identity), "Unexpected tie structure")
    p = (1 + int(hits.sum())) / (1 + N)
    check(p, float(diag["lower_tail_permutation_p"]), "Inclusive lower-tail p", 0)
    # Re-evaluate each saved order with exactly the same orthogonal rule.
    replay = np.empty(N)
    for i, order in enumerate(bank):
        xx, yy, _ = orthogonal_fit(x, y[order])
        replay[i] = disparity(xx, yy)
    err = check(replay, null, "Replay of all saved null disparities")
    xx, yy, _ = orthogonal_fit(x, y[np.arange(k)])
    replay_obs = disparity(xx, yy)
    require(np.array_equal(replay <= replay_obs, hits), "Replayed tail differs")
    return dict(draws=N, unique_orders=int(len(np.unique(bank, axis=0))),
                strictly_lower=int((null < observed).sum()), exact_ties=int(ties.sum()),
                inclusive_hits=int(hits.sum()), lower_tail_p=p, numerator=1+int(hits.sum()),
                denominator=N+1, replay_max_abs_error=err, replay_identical_tail=True,
                source="permutation_nulls.csv, column procrustes_disparity",
                order_source="common_label_permutations.npy", archived_seed=42)



# These are text offsets in the original v4 design units (points). Coordinates
# of the data marks and of both ends of each residual always remain immutable.
NORTH, SOUTH, EAST, WEST = (0, 10.5), (0, -10.5), (12.5, 0), (-12.5, 0)
OFFSETS = {
    "A": [NORTH]*3 + [SOUTH] + [NORTH]*6,
    "B": [NORTH]*10,
    "C": [SOUTH, NORTH, SOUTH, SOUTH, EAST, NORTH, SOUTH, EAST, NORTH, NORTH,
          WEST, SOUTH, (12.5, -1.5), WEST, NORTH, SOUTH, EAST, NORTH, SOUTH, SOUTH],
    "D": [NORTH, NORTH, SOUTH, NORTH, NORTH, NORTH],
    "E": [NORTH]*6,
    "F": [NORTH, SOUTH, SOUTH, EAST, NORTH, NORTH,
          SOUTH, NORTH, WEST, NORTH, SOUTH, SOUTH],
}
VIEWS = [
    ("mca", "MCA_centroids", "MCA centroids", "Dim0", "Dim3"),
    ("pca", "Successor_PCA", "Successor PCA", "Successor PC1", "Successor PC2"),
    ("alignment", "Procrustes_alignment", "2D Procrustes alignment",
     "Normalized aligned coordinate 1", "Normalized aligned coordinate 2")
]


def series(d, kind):
    if kind == "alignment":
        return [("terrain", d["terrain"]), ("predictive", d["predictive"])]
    return [(kind, d[kind])]


def shared_bounds(data, kind):
    v = np.concatenate([a for d in data for _, a in series(d, kind)])
    low, high = v.min(0), v.max(0)
    span = np.maximum(high-low, 0.1)
    return np.column_stack((low-0.22*span, high+0.22*span))


def circle_gap(box, x, y, radius):
    dx = max(box.x0-x, 0.0, x-box.x1)
    dy = max(box.y0-y, 0.0, y-box.y1)
    return math.hypot(dx, dy) - radius


def art_checks(fig, ax, panel, title, labels, ann, xy, radii, lines):
    """Test the final Agg layout, including the full padded label patches."""
    renderer = fig.canvas.get_renderer()
    unit = fig.dpi/72.0
    extent = ax.get_window_extent(renderer)
    boxes = [t.get_bbox_patch().get_window_extent(renderer) for t in ann]
    centers = ax.transData.transform(xy)
    require([t.get_text() for t in ann] == labels and
            all(t.get_text() in labels for t in ax.texts), "Basin text")
    require(ax.get_title(loc="left") == title and not fig.texts and
            not ax.get_title() and not ax.get_title(loc="right"), "Unexpected heading")
    text = [t for t in fig.findobj(Text) if t.get_visible() and t.get_text().strip()]
    require(not any(t.get_text().strip() in tuple("ABCDEF") for t in text),
            "Embedded panel letter")
    require(all(t.get_text() in labels+[title, ax.get_xlabel(), ax.get_ylabel()] or
                t in ax.get_xticklabels()+ax.get_yticklabels() for t in text),
            "Unrecognized text element")
    require(ax.get_legend() is None and len(ax.patches) == 0, "Unexpected legend or patch")
    for t in text:
        b = t.get_window_extent(renderer)
        require(b.x0 >= 0 and b.y0 >= 0 and b.x1 <= fig.bbox.width and b.y1 <= fig.bbox.height,
                f"{panel} clipped text {t.get_text()}")
    for (x, y), r in zip(centers, radii):
        require(extent.contains(x-r, y-r) and extent.contains(x+r, y+r),
                f"{panel} clipped marker")
    label_marker, label_label, marker_marker = [], [], []
    for i, b in enumerate(boxes):
        require(extent.contains(b.x0, b.y0) and extent.contains(b.x1, b.y1),
                f"{panel} clipped label {labels[i]}")
        for j, ((x, y), r) in enumerate(zip(centers, radii)):
            gap = circle_gap(b, x, y, r)
            require(gap > 0.4*unit, f"{panel} label {i} too close to marker {j} ({gap} px)")
            label_marker.append(gap)
        for j, other in enumerate(boxes[:i]):
            dx = max(b.x0-other.x1, other.x0-b.x1, 0)
            dy = max(b.y0-other.y1, other.y0-b.y1, 0)
            gap = math.hypot(dx, dy)
            require(gap > unit, f"{panel} labels {i} and {j} too close")
            label_label.append(gap)
            gap = np.linalg.norm(centers[i]-centers[j]) - radii[i] - radii[j]
            require(gap > 0, f"{panel} overlapping markers {i} and {j}")
            marker_marker.append(gap)
        for j, line in enumerate(lines):
            path = line.get_transform().transform_path(line.get_path())
            require(not path.intersects_bbox(b.padded(unit*(0.45+LINE_LW/2)), filled=False),
                    f"{panel} label {i} blocks residual {j}")
    return dict(labels=len(boxes), markers=len(xy), residual_segments=len(lines),
                embedded_panel_letters=0, label_marker_overlaps=0, label_label_overlaps=0,
                marker_marker_overlaps=0, label_residual_intersections=0,
                min_label_marker_gap_px=float(min(label_marker)),
                min_label_label_gap_px=float(min(label_label)),
                min_marker_marker_gap_px=float(min(marker_marker)))


def png_checks(path, centers, colors, is_open, radii):
    # Check the encoded image as well as the in-memory artist properties.
    with Image.open(path) as im:
        require(im.format == "PNG", "Wrong file format")
        im.verify()
    with Image.open(path) as im:
        im.load()
        w, h = im.size
        dpi = im.info.get("dpi", (0, 0))
        require(max(w, h) == 2400 and max(abs(v-300) for v in dpi) <= 0.001, "PNG export")
        rgb = np.asarray(im.convert("RGB"))
        for (x, y), color, hollow, radius in zip(centers, colors, is_open, radii):
            cy, cx = int(h-y), int(x)
            c = np.rint(255*np.array(mpl.colors.to_rgb(color))).astype(np.uint8)
            require(np.all(rgb[cy-2:cy+3, cx-2:cx+3] == (255 if hollow else c)),
                    "Incorrect marker center in " + path.name)
            r = int(np.ceil(radius)) + 2
            patch = rgb[cy-r:cy+r+1, cx-r:cx+r+1]
            yy, xx = np.ogrid[-r:r+1, -r:r+1]
            ring = (xx*xx+yy*yy >= (radius*0.63)**2) & (xx*xx+yy*yy <= (radius+2)**2)
            expected = c if hollow else np.zeros(3, dtype=np.uint8)
            require(np.sum(np.all(patch[ring] == expected, axis=1)) > 10,
                    "Incorrect marker border in " + path.name)
        require(np.all(rgb[[0, -1], :, :] == 255) and np.all(rgb[:, [0, -1], :] == 255),
                "Nonwhite content at the edge of the PNG")
    return dict(size_px=[w, h], ppi_readback=list(dpi), centers_and_outlines_verified=len(centers))


def render(d, view, bounds, out):
    kind, filestem, title, xlabel, ylabel = VIEWS[view]
    k, panel = d["k"], d["letters"][view]
    alignment = kind == "alignment"
    basename = f"S5{panel}_D4_K{k}_{filestem}"
    # Preserve v4 standalone panel proportions and typography. Render from
    # the drawing primitives to 2400 pixels, then encode 300 ppi in pHYs.
    width, height = (6.0, 5.6) if alignment else (5.4, 5.1)
    fig = Figure(figsize=(width, height), dpi=2400/width, facecolor="white")
    canvas = FigureCanvasAgg(fig)
    ax = fig.subplots()
    fig.subplots_adjust(left=0.16 if alignment else 0.15, right=0.96, bottom=0.15,
                        top=0.88 if alignment else 0.87)
    paths = []
    if alignment:
        for src, tgt in zip(d["terrain"], d["predictive"]):
            ln, = ax.plot(*np.vstack((src, tgt)).T, color=LINE_COLOR, lw=LINE_LW,
                          linestyle="-", marker=None, zorder=1)
            paths.append(ln)
    pts, colors, is_open, labels, types, radii = [], [], [], [], [], []
    unit = fig.dpi/72
    for role, arr in series(d, kind):
        hollow = role in ("pca", "predictive")
        edge = OPEN_LW if hollow else FILLED_LW
        art = ax.scatter(*arr.T, s=AREA, marker="o", facecolors="white" if hollow else PALETTE[:k],
                         edgecolors=PALETTE[:k] if hollow else "black", linewidth=edge,
                         zorder=4 if hollow and alignment else 3)
        actual = np.asarray(art.get_offsets(), dtype=float).copy()
        check(actual, arr, "Data coordinates sent to scatter", 0)
        require(art.get_sizes().tolist() == [AREA], "Marker area")
        pts.extend(actual)
        colors.extend(PALETTE[:k])
        is_open.extend([hollow]*k)
        labels.extend(d["labels"])
        types.extend([role]*k)
        radii.extend([unit*(math.sqrt(AREA)+edge)/2]*k)
    xy = np.asarray(pts)
    ax.set_xlim(bounds[0])
    ax.set_ylim(bounds[1])
    ax.set_aspect("equal", adjustable="box")
    ax.set_xlabel(xlabel)
    ax.set_ylabel(ylabel)
    ax.spines[["top", "right"]].set_visible(False)
    ax.tick_params(length=3, width=0.6)
    heading = ax.set_title(title, loc="left", fontsize=11, weight="semibold", pad=12)
    # Same tick spacing as the original projected and normalized maps.
    step = 0.2 if alignment else 0.5
    for lim, setter in zip(bounds, [ax.set_xticks, ax.set_yticks]):
        ticks = np.arange(math.ceil(lim[0]/step), math.floor(lim[1]/step)+1)*step
        setter(ticks)
    ann = []
    require(len(labels) == len(OFFSETS[panel]), "Label offset count")
    for s, point, offset in zip(labels, xy, OFFSETS[panel]):
        ann.append(ax.annotate(s, point, xytext=offset, textcoords="offset points",
                               ha="center", va="center", fontsize=8, zorder=8, bbox={
                                   "facecolor": "white", "edgecolor": "none",
                                   "alpha": 0.86, "pad": 0.7}))
    # Resolve the exact regular and bold DejaVu faces from this Matplotlib
    # installation, even if the host also has a different DejaVu version.
    fonts = Path(mpl.get_data_path())/"fonts"/"ttf"
    for text_obj in fig.findobj(Text):
        prop = text_obj.get_fontproperties().copy()
        prop.set_file(str(fonts/("DejaVuSans-Bold.ttf" if text_obj is heading else "DejaVuSans.ttf")))
        text_obj.set_fontproperties(prop)
    canvas.draw()
    proof = art_checks(fig, ax, panel, title, labels, ann, xy, radii, paths)
    check([ax.get_xlim(), ax.get_ylim()], bounds, "Axis limits", 0)
    transform = ax.transData.get_affine().get_matrix()
    check(transform[0, 0], transform[1, 1], "Equal horizontal and vertical unit scale", 1e-9)
    centers = ax.transData.transform(xy)
    back = ax.transData.inverted().transform(centers)
    proof["inverse_transform_max_error"] = check(back, xy, "Rendered data transform")
    # The PNGs are freshly rasterized Agg graphics. No resizing or image fitting.
    png = out/"panels"/(basename+".png")
    Image.fromarray(np.asarray(canvas.buffer_rgba())).save(png, format="PNG", dpi=(300, 300))
    proof.update(png_checks(png, centers, colors, is_open, radii))
    if alignment:
        pairs = np.array([line.get_xydata() for line in paths])
        check(pairs[:, 0], xy[:k], "Segment starts", 0)
        check(pairs[:, 1], xy[k:], "Segment ends", 0)
        require(all(line.get_color() == LINE_COLOR and line.get_linewidth() == LINE_LW
                    and line.get_marker() in ("None", None) for line in paths), "Residual style")
        disp = disparity(xy[:k], xy[k:])
        check(disp, d["stats"]["stored_disparity"], "Final plotted disparity")
        check(disparity(pairs[:, 0], pairs[:, 1]), disp, "Disparity from residuals", 0)
        proof["plot_disparity"] = disp
        proof["pixel_transform_disparity"] = disparity(back[:k], back[k:])
        check(proof["pixel_transform_disparity"], disp, "Inverse screen transform disparity")
        d["stats"]["plotted_disparity"] = disp
        residual_file = out/"plot_data"/(basename+"_residuals.csv")
        residuals = []
        for s, (a, b) in zip(d["labels"], pairs):
            diff = b-a
            residuals.append([s, *a, *b, *diff, np.linalg.norm(diff), np.sum(diff**2)])
        write_rows(residual_file, ["basin"]+ALIGN+["predictive_minus_terrain_x",
                   "predictive_minus_terrain_y", "residual_length", "squared_residual"], residuals)
        rr = rows(residual_file)
        check(values(rr, ALIGN), np.column_stack([xy[:k], xy[k:]]), "Residual CSV", 0)
        check(math.fsum(float(r["squared_residual"]) for r in rr), disp, "Residual sum")
    plot_file = out/"plot_data"/(basename+".csv")
    plot_rows = []
    for j, (label, point) in enumerate(zip(labels, xy)):
        offset = OFFSETS[panel][j]
        center = centers[j]
        textxy = ax.transData.inverted().transform(center+unit*np.array(offset))
        plot_rows.append([d["aid"], label, types[j], colors[j], "open" if is_open[j] else "filled",
                          *point, *offset, *textxy, *center])
    write_rows(plot_file, ["assignment_id", "basin", "role", "color", "symbol", "x", "y",
                           "label_dx_pt", "label_dy_pt", "label_x", "label_y",
                           "center_x_px_from_left", "center_y_px_from_bottom"], plot_rows)
    saved = rows(plot_file)
    check(values(saved, ["x", "y"]), xy, "Plot CSV round trip", 0)
    require([r["basin"] for r in saved] == labels, "Coordinate CSV labels")
    axes = dict(xlabel=xlabel, ylabel=ylabel, xlim=list(map(float, ax.get_xlim())),
                ylim=list(map(float, ax.get_ylim())), xticks=ax.get_xticks().tolist(),
                yticks=ax.get_yticks().tolist(), interval=step, aspect=float(ax.get_aspect()),
                plot_rect_px=list(map(float, ax.bbox.bounds)), size_px=proof["size_px"])
    fig.clear()
    return dict(panel=panel, assignment=d["aid"], filename=png.name, kind=kind,
                sha256=digest(png), axes=axes, checks=proof)



def configure():
    mpl.rcdefaults()
    mpl.rcParams.update({"font.family": "DejaVu Sans", "font.size": 10, "axes.labelsize": 10,
                         "axes.linewidth": 0.65, "xtick.labelsize": 9, "ytick.labelsize": 9.5,
                         "text.usetex": False, "axes.grid": False, "axes.formatter.use_locale": False})





def load_solution(local, spec):
    k, aid, letters, row_name = spec
    g = local / aid / 'geometry_090'
    labels = [f'B{i+1}' for i in range(k)]
    mca = matrix(g/'centroids_D4.csv', labels, DIMS)[:, [0,3]]
    scores = matrix(g/'successor_pca_coordinates.csv', labels,
                    [f'SuccPC{i}' for i in range(1, k)])
    M = matrix(g/'successor_matrix.csv', labels)
    centered = M-M.mean(0)
    check(scores @ scores.T, centered @ centered.T, 'PCA distances')
    frac = values(rows(g/'successor_pca_variance.csv'), ['variance_ratio'])[:,0]
    check((scores**2).sum(0)/(centered**2).sum(), frac, 'PCA variance fractions')
    pc = scores[:,:2]
    aligned = matrix(g/'procrustes_aligned_coordinates.csv', labels, ALIGN, 'basin')
    terrain, predictive = aligned[:,:2], aligned[:,2:]
    x, y, _ = orthogonal_fit(mca,pc)
    check(x, terrain, 'Aligned MCA')
    check(y, predictive, 'Aligned PCA')
    diag, = rows(g/'geometry_diagnostics.csv')
    require(float(diag['gamma'])==GAMMA and int(diag['n_permutations'])==N, 'Diagnostics')
    perm = check_null(g, mca, pc, diag, disparity(terrain,predictive))
    stats = dict(stored_disparity=float(diag['procrustes_disparity']), permutation=perm,
                 pc1=float(frac[0]), pc2=float(frac[1]), cumulative=float(frac[:2].sum()))
    return dict(k=k, aid=aid, letters=letters, labels=labels, mca=mca, pca=pc,
                terrain=terrain, predictive=predictive, stats=stats)


def build(local, out):
    (out/'plot_data').mkdir(exist_ok=True,parents=True)
    data = [load_solution(local,spec) for spec in SPECS]
    panels = []
    with mpl.rc_context():
        configure()
        for view, spec in enumerate(VIEWS):
            bounds = shared_bounds(data, spec[0])
            top, bottom = [render(d, view, bounds, out) for d in data]
            require(top['axes']==bottom['axes'], 'Matched axes or dimensions differ')
            panels.extend([top, bottom])
    write_json(out/'S5_checks.json', panels)
    return panels, {d['aid']:d['stats'] for d in data}
