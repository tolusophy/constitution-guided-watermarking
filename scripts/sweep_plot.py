"""Figures for the hyperparameter sweeps on Qwen3-1.7B (sweep_1b.py plot). Reads <out>/results.json, writes <out>/figures/.

surfaces.{pdf,png}   detection, DIAA robustness, median perplexity and repetitive answers as 3D surfaces
                     over the algorithm's two main hyperparameters
tradeoff.{pdf,png}   every configuration as a point in detection x robustness x perplexity; rings mark
                     configurations whose answers are often repetition loops (perplexity understates those)
heatmaps.{pdf,png}   the same grid as labeled 2D heatmaps (exact values)
context.{pdf,png}    KGW only: context length h x scheme at delta=4, gamma=0.25
"""
import json
import math
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib.colors import LinearSegmentedColormap  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402

# One-hue sequential ramp (blue, light -> dark) and text tokens from the reference palette.
BLUE = ['#cde2fb', '#9ec5f4', '#6da7ec', '#3987e5', '#256abf', '#184f95', '#0d366b']
ORDINAL = ['#86b6ef', '#5598e7', '#2a78d6', '#1c5cab', '#0d366b']  # five steps of the x axis, darkest = largest
ORANGE = '#e8710a'
INK, INK2, GRID, SURFACE = '#0b0b0b', '#52514e', '#d9d8d4', '#fcfcfb'
SEQ = LinearSegmentedColormap.from_list('seq_blue', BLUE)
METRICS = [('detection@0.001', 'Detection at 0.1% FPR (%) ↑', 100),
           ('diaa@0.001', 'Detected after DIAA paraphrase (%) ↑', 100),
           ('median_ppl', 'Median perplexity ↓', 1),
           ('repetitive', 'Repetitive answers (%) ↓', 100)]
LOWER_IS_BETTER = {'median_ppl', 'repetitive'}
BASELINE = {'median_ppl': 'median_ppl_unwatermarked', 'repetitive': 'repetitive_unwatermarked'}
RING = 0.25  # tradeoff: ring configurations with at least this share of repetitive answers

DELTAS = (1, 2, 4, 8, 16)
GAMMAS = (0.2, 0.25, 0.5, 0.6, 0.75)
SYNTHID_Y = (('non-distortionary', 2), ('distortionary', 2), ('distortionary', 3), ('distortionary', 4))


def synthid_y(r):
    return SYNTHID_Y.index((r['watermark_mode'], r['num_leaves'] if r['watermark_mode'] == 'distortionary' else 2))


# Per algorithm: grid axes (x feeds the 3D surface on a log2 scale when log=True), which rows form the grid,
# and how off-grid rows are described in the trade-off legend.
SPECS = {
    'KGW': dict(x='delta', xs=DELTAS, xlabel='Bias δ', log=True, y=lambda r: GAMMAS.index(r['gamma']),
                ylabels=[f'{g:g}' for g in GAMMAS], ylabel='Green fraction γ',
                grid=lambda r: r['prefix_length'] == 1 and r['f_scheme'] == 'time',
                fixed='h = 1, time scheme', sweep='h 2-4 × scheme (δ 4, γ 0.25)', size='γ'),
    'Unigram': dict(x='delta', xs=DELTAS, xlabel='Bias δ', log=True, y=lambda r: GAMMAS.index(r['gamma']),
                    ylabels=[f'{g:g}' for g in GAMMAS], ylabel='Green fraction γ', grid=lambda r: True,
                    fixed='fixed green list', sweep=None, size='γ'),
    'SynthID': dict(x='ngram_len', xs=(2, 3, 5, 7, 10), xlabel='n-gram length', log=False, y=synthid_y,
                    ylabels=['non-dist.', 'dist. 2 leaves', 'dist. 3 leaves', 'dist. 4 leaves'], ylabel='',
                    grid=lambda r: r['depth'] == 30, fixed='depth 30, mean detector',
                    sweep='depth 5, 10, 20 (n 5, non-dist.)', size='mode'),
}

plt.rcParams.update({'font.size': 9, 'axes.titlesize': 10, 'axes.labelsize': 9, 'xtick.labelsize': 8,
                     'ytick.labelsize': 8, 'legend.fontsize': 8, 'text.color': INK, 'axes.labelcolor': INK2,
                     'xtick.color': INK2, 'ytick.color': INK2, 'axes.edgecolor': GRID, 'figure.facecolor': SURFACE,
                     'axes.facecolor': SURFACE, 'savefig.facecolor': SURFACE, 'font.family': 'DejaVu Sans'})


def grid_matrix(rows, spec, key, scale):
    g = {(r[spec['x']], spec['y'](r)): r for r in rows if spec['grid'](r)}
    return np.array([[g[(x, y)][key] * scale if (x, y) in g else np.nan for x in spec['xs']]
                     for y in range(len(spec['ylabels']))])


# One fixed range per metric for every figure of every algorithm, so equal colors and heights mean equal values
# across KGW, Unigram and SynthID. Perplexity below 3.5 only occurs with repetition loops (see the last panel).
RANGES = {'detection@0.001': (0, 100), 'diaa@0.001': (0, 50), 'median_ppl': (3.5, 12), 'repetitive': (0, 100)}


def ranges(rows):
    return RANGES


def cmap_for(key):
    return SEQ.reversed() if key in LOWER_IS_BETTER else SEQ


def baseline(rows, key):
    return float(np.median([r[BASELINE[key]] for r in rows])) * (100 if key == 'repetitive' else 1)


def save(fig, out, name):
    out.mkdir(parents=True, exist_ok=True)
    for ext in ('pdf', 'png'):
        fig.savefig(out / f'{name}.{ext}', dpi=220, bbox_inches='tight')
    plt.close(fig)


def style3d(ax):
    for axis in (ax.xaxis, ax.yaxis, ax.zaxis):
        axis.set_pane_color((0.99, 0.99, 0.985, 1.0))
        axis._axinfo['grid'].update(color=GRID, linewidth=0.5)
    ax.tick_params(pad=1)


def title(algo, spec, what):
    return f'{algo} {what} on Qwen3-1.7B ({spec["fixed"]}; 100 general prompts; darker = better)'


def surfaces(rows, algo, spec, out):
    rng = ranges(rows)
    xpos = [math.log2(x) if spec['log'] else x for x in spec['xs']]
    X, Y = np.meshgrid(xpos, range(len(spec['ylabels'])))
    fig = plt.figure(figsize=(11.5, 9.4))
    for i, (key, label, scale) in enumerate(METRICS):
        Z = grid_matrix(rows, spec, key, scale)
        ax = fig.add_subplot(2, 2, i + 1, projection='3d')
        style3d(ax)
        lo, hi = rng[key]
        colors = cmap_for(key)(plt.Normalize(lo, hi)(np.nan_to_num(Z, nan=lo)))  # darker = better on every panel
        ax.plot_surface(X, Y, Z, facecolors=colors, rstride=1, cstride=1, linewidth=0.6, edgecolor='white',
                        antialiased=True, shade=False, alpha=0.95)
        ax.scatter(X, Y, Z, s=14, color=INK, depthshade=False)
        if key in BASELINE:
            base = baseline(rows, key)
            ax.plot_surface(X, Y, np.full_like(X, base, dtype=float), color='#9a9993', alpha=0.18, shade=False)
            label = f'{label}\ngray plane: unwatermarked ({base:.2f})' if key == 'median_ppl' else \
                f'{label}\ngray plane: unwatermarked ({base:.0f}%)'
        ax.set_xticks(xpos, [str(x) for x in spec['xs']])
        ax.set_yticks(range(len(spec['ylabels'])), spec['ylabels'])
        ax.set_xlabel(spec['xlabel'] + (' (log scale)' if spec['log'] else ''), labelpad=2)
        ax.set_ylabel(spec['ylabel'], labelpad=2)
        ax.set_zlim(min(lo, np.nanmin(Z)), hi)
        ax.set_title(label, pad=0)
        ax.view_init(elev=24, azim=-128)
    fig.suptitle(title(algo, spec, f'{spec["xlabel"]} × {spec["ylabel"] or "mode"}'), fontsize=10, color=INK, y=0.995)
    fig.subplots_adjust(wspace=0.05, hspace=0.08, top=0.92)
    save(fig, out, 'surfaces')


def tradeoff(rows, algo, spec, out):
    fig = plt.figure(figsize=(7.6, 6.2))
    ax = fig.add_subplot(projection='3d')
    style3d(ax)
    zmin = min(min(r['median_ppl'] for r in rows), 2)
    sizes = np.linspace(22, 230, len(spec['ylabels']))
    for r in rows:
        x, y, z = 100 * r['detection@0.001'], 100 * r['diaa@0.001'], r['median_ppl']
        ax.plot([x, x], [y, y], [zmin, z], color=GRID, linewidth=0.6, zorder=1)
        size = sizes[spec['y'](r)]
        if spec['grid'](r):
            color = ORDINAL[spec['xs'].index(r[spec['x']])]
            ax.scatter(x, y, z, s=size, color=color, edgecolor=SURFACE, linewidth=1.0, depthshade=False)
        else:
            ax.scatter(x, y, z, s=70, marker='D', facecolor='none', edgecolor=ORANGE, linewidth=1.4, depthshade=False)
        if r['repetitive'] >= RING:
            ax.scatter(x, y, z, s=size + 140, facecolor='none', edgecolor=INK, linewidth=1.0, depthshade=False)
    ax.set_xlim(*RANGES['detection@0.001'])
    ax.set_ylim(*RANGES['diaa@0.001'])
    ax.set_zlim(min(2, zmin), RANGES['median_ppl'][1])
    ax.set_xlabel('Detection at 0.1% FPR (%) ↑')
    ax.set_ylabel('Detected after DIAA (%) ↑')
    ax.set_zlabel('Median perplexity ↓')
    ax.view_init(elev=20, azim=-60)
    short = spec['xlabel'].split()[-1]
    handles = [Line2D([], [], marker='o', linestyle='', markersize=7, color=ORDINAL[i], label=f'{short} = {x}')
               for i, x in enumerate(spec['xs'])]
    handles += [Line2D([], [], marker='o', linestyle='', markersize=math.sqrt(sizes[i]) * 0.75, color='#9a9993',
                       label=(f'{spec["size"]} = ' if spec['size'] != 'mode' else '') + spec['ylabels'][i])
                for i in (0, len(sizes) // 2, len(sizes) - 1)]
    if spec['sweep']:
        handles.append(Line2D([], [], marker='D', linestyle='', markersize=7, markerfacecolor='none',
                              markeredgecolor=ORANGE, label=spec['sweep']))
    if any(r['repetitive'] >= RING for r in rows):
        handles.append(Line2D([], [], marker='o', linestyle='', markersize=11, markerfacecolor='none', markeredgecolor=INK,
                              label=f'≥{100 * RING:.0f}% repetitive answers (values in heatmaps)'))
    ax.legend(handles=handles, loc='upper left', bbox_to_anchor=(0.0, 1.02), frameon=False, ncol=3, columnspacing=1.0)
    ax.set_title(f'{algo} configurations on Qwen3-1.7B: detection, robustness and perplexity ({len(rows)} configurations)',
                 pad=24)
    save(fig, out, 'tradeoff')


def heat(ax, Z, key, lo, hi, xlabels, ylabels, label):
    ax.imshow(Z, cmap=cmap_for(key), vmin=lo, vmax=hi, aspect='auto', origin='lower')
    mid = (lo + hi) / 2
    for i in range(Z.shape[0]):
        for j in range(Z.shape[1]):
            v = Z[i, j]
            if np.isfinite(v):
                dark = (v < mid) if key in LOWER_IS_BETTER else (v > mid)
                ax.text(j, i, f'{v:.2f}' if key == 'median_ppl' else f'{v:.0f}', ha='center', va='center',
                        fontsize=8, color='white' if dark else INK)
    ax.set_xticks(range(len(xlabels)), xlabels)
    ax.set_yticks(range(len(ylabels)), ylabels)
    ax.set_title(label)
    for s in ax.spines.values():
        s.set_visible(False)


def heatmaps(rows, algo, spec, out):
    rng = ranges(rows)
    fig, axes = plt.subplots(1, 4, figsize=(16.5, 3.6), constrained_layout=True)
    for ax, (key, label, scale) in zip(axes, METRICS):
        heat(ax, grid_matrix(rows, spec, key, scale), key, *rng[key], [str(x) for x in spec['xs']], spec['ylabels'], label)
        ax.set_xlabel(spec['xlabel'])
        ax.set_ylabel(spec['ylabel'])
    fig.suptitle(title(algo, spec, 'grid') + '; same scales for KGW, Unigram and SynthID', fontsize=10)
    save(fig, out, 'heatmaps')


def context(rows, out):
    hs, schemes = (1, 2, 3, 4), ('time', 'additive', 'min', 'skip')
    rng = ranges(rows)
    pick = {}
    for r in rows:
        if r['delta'] == 4 and r['gamma'] == 0.25:
            if r['prefix_length'] == 1:
                for s in schemes:  # one context token: every scheme is the same function
                    pick[(1, s)] = r
            else:
                pick[(r['prefix_length'], r['f_scheme'])] = r
    fig, axes = plt.subplots(1, 4, figsize=(16.5, 3.2), constrained_layout=True)
    for ax, (key, label, scale) in zip(axes, METRICS):
        Z = np.array([[pick[(h, s)][key] * scale if (h, s) in pick else np.nan for h in hs] for s in schemes])
        heat(ax, Z, key, *rng[key], [str(h) for h in hs], schemes, label)
        ax.set_xlabel('Context length h')
    fig.suptitle('KGW context length and scheme at δ = 4, γ = 0.25 (Qwen3-1.7B; darker = better; same color scale as '
                 'the δ × γ grid; ±9 points is noise at 100 prompts)', fontsize=10)
    save(fig, out, 'context')


def main(out_dir, algo='KGW'):
    out_dir = Path(out_dir)
    rows = json.loads((out_dir / 'results.json').read_text())['rows']
    spec = SPECS[algo]
    figs = out_dir / 'figures'
    surfaces(rows, algo, spec, figs)
    tradeoff(rows, algo, spec, figs)
    heatmaps(rows, algo, spec, figs)
    if algo == 'KGW':
        context(rows, figs)
    print('figures written to', figs)
