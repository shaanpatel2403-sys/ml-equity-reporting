"""Figures for the equity and fairness reporting analysis.

Reads equity_items.csv and equity_results.json (run equity_analysis.py first) and writes Figure1 to Figure3 as PNG and PDF.
Requires Matplotlib.
"""
import json, os
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib import font_manager
import equity_analysis as A

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = HERE + os.sep
DATA = A.load()
R = json.load(open(os.path.join(HERE, 'equity_results.json')))
for f in font_manager.findSystemFonts():
    if 'LiberationSans-' in f or os.path.basename(f).lower().startswith('arial'):
        font_manager.fontManager.addfont(f)
have = {f.name for f in font_manager.fontManager.ttflist}
FONT = next(n for n in ('Arial', 'Liberation Sans', 'DejaVu Sans') if n in have)
plt.rcParams.update({'font.family': FONT, 'font.size': 9, 'axes.linewidth': 0.6, 'pdf.fonttype': 42, 'svg.fonttype': 'none',
                     'mathtext.fontset': 'custom', 'mathtext.rm': FONT, 'mathtext.it': FONT + ':italic', 'mathtext.bf': FONT + ':bold',
                     'mathtext.sf': FONT, 'mathtext.tt': FONT, 'mathtext.cal': FONT})

INK, INK2, GRID = '#0b0b0b', '#52514e', '#e2e1dc'
BLUE_D, BLUE, BLUE_L, ORANGE, GREY = '#256abf', '#2a78d6', '#86b6ef', '#eb6834', '#e4e3de'
SURF = '#ffffff'

def clean(ax, grid='x'):
    for s in ('top', 'right'): ax.spines[s].set_visible(False)
    for s in ('left', 'bottom'): ax.spines[s].set_color('#9a9993')
    ax.tick_params(colors=INK2, length=3, width=0.6)
    ax.set_axisbelow(True)
    if grid: ax.grid(axis=grid, color=GRID, linewidth=0.6)

def save(fig, name):
    fig.savefig(OUT + name + '.png', dpi=300, facecolor=SURF, bbox_inches='tight', pad_inches=0.08)
    fig.savefig(OUT + name + '.pdf', facecolor=SURF, bbox_inches='tight', pad_inches=0.08)
    plt.close(fig)

# ------------------------------------------------------------------ Figure 2 (characteristic reporting and subgroup performance)
plt.rcParams['hatch.linewidth'] = 0.5
J = R['joint']
rows = [('Sex', 'sex'), ('Age', 'age'), ('Race or ethnicity', 'race'), ('Socioeconomic measure', 'ses')]
segs = [('both', 'Characteristic and subgroup performance reported', '#1f4e8c', '#13325a', ''),
        ('characteristic_only', 'Characteristic reported, no subgroup performance', '#7fb1e8', '#2f6db3', ''),
        ('performance_only', 'Subgroup performance reported, characteristic not reported', '#eb6834', '#a8441c', ''),
        ('neither', 'Neither reported', '#d9d8d3', '#6b6a66', '////')]
fig, ax = plt.subplots(figsize=(6.34, 4.6))
BH, GAP = 0.19, 0.05
centers = np.arange(len(rows))[::-1] * 1.12
for c, (lab, key) in zip(centers, rows):
    n = J[key]['n']
    for j, (sk, sl, col, edge, hatch) in enumerate(segs):
        y = c + (1.5 - j) * (BH + GAP)
        k = J[key][sk]; w = 100 * k / n
        ax.barh(y, w, height=BH, color=col, edgecolor=edge, linewidth=0.6, hatch=hatch, label=sl if c == centers[0] else None)
        ax.text(w + 1.0, y, '%d (%.1f%%)' % (k, w), ha='left', va='center', fontsize=8, color=INK)
ax.set_yticks(centers); ax.set_yticklabels(['%s\n(n = %d)' % (lab, J[key]['n']) for lab, key in rows], color=INK, fontsize=9)
ax.set_xlim(0, 113); ax.set_xticks(range(0, 101, 20)); ax.set_xlabel('Models, %', color=INK)
ax.set_ylim(centers[-1] - 0.62, centers[0] + 0.62)
clean(ax, 'x'); ax.spines['left'].set_visible(False); ax.spines['bottom'].set_bounds(0, 100); ax.tick_params(axis='y', length=0)
ax.legend(loc='lower left', bbox_to_anchor=(-0.27, 1.01), ncol=2, frameon=False, fontsize=8, handlelength=1.3, handleheight=1.0, columnspacing=1.4, labelcolor=INK)
save(fig, 'Figure2')

# ------------------------------------------------------------------ Figure 1 (percentage of female participants)
pf = np.array([d['pct_female'] for d in DATA if d['pct_female'] is not None], float)
P = R['pct_female']
fig, ax = plt.subplots(figsize=(6.0, 3.3))
bins = np.arange(0, 101, 5)
ax.hist(pf, bins=bins, color=BLUE, rwidth=0.94, linewidth=0)
YMAX = int(np.ceil(np.histogram(pf, bins=bins)[0].max() * 1.32 / 10.0) * 10)
ax.set_ylim(0, YMAX)
ax.axvline(50, color=INK2, linewidth=0.9, linestyle=(0, (4, 2)))
ax.text(48.8, YMAX * 0.972, 'Equal representation (50%)', ha='right', va='top', fontsize=8, color=INK2)
ax.set_xlim(0, 100); ax.set_xticks(range(0, 101, 10)); ax.set_yticks(range(0, YMAX - 9, 10))
ax.set_xlabel('Female participants, %', color=INK); ax.set_ylabel('Models, No.', color=INK)
clean(ax, 'y')
ax.text(99.5, YMAX * 0.972, 'Median, %.1f%% (IQR, %.1f%%-%.1f%%)\nFewer than 40%% female: %d models (%.1f%%)\nMore than 60%% female: %d models (%.1f%%)' % (
    P['median'], P['q1'], P['q3'], P['lt40']['k'], P['lt40']['pct'], P['gt60']['k'], P['gt60']['pct']), ha='right', va='top', fontsize=8, color=INK, linespacing=1.5, bbox=dict(facecolor=SURF, edgecolor='none', pad=1.5))
save(fig, 'Figure1')

# ------------------------------------------------------------------ Figure 3
panels = [('A', 'Race or ethnicity reported\n(all models)', R['by_year']['race_reported'], R['p_year_trend']['race_reported']),
          ('B', 'Race or ethnicity reported\n(models with US data)', R['race_us_by_year'], R['race_us_trend_p']),
          ('C', 'Performance in any demographic subgroup\n(all models)', R['by_year']['any_sub'], R['p_year_trend']['any_sub']),
          ('D', 'Equity or bias discussed\n(all models)', R['by_year']['equity'], R['p_year_trend']['equity'])]
def pfmt(p):
    P = r'$\it{P}$'
    if p < 0.001: return P + ' < .001'
    if p > 0.99: return P + ' > .99'
    if p < 0.01 or 0.045 <= p < 0.055: return P + ' = %s' % ('%.3f' % p).lstrip('0')
    return P + ' = %s' % ('%.2f' % p).lstrip('0')
fig, axes = plt.subplots(2, 2, figsize=(6.4, 5.6), sharey=True)
for ax, (tag, title, by, p) in zip(axes.ravel(), panels):
    ys = ['2024', '2025', '2026']
    v = [by[y]['pct'] for y in ys]; lo = [by[y]['pct'] - by[y]['lo'] for y in ys]; hi = [by[y]['hi'] - by[y]['pct'] for y in ys]
    x = np.arange(3)
    ax.plot(x, v, color=BLUE, linewidth=1.6, zorder=2)
    ax.errorbar(x, v, yerr=[lo, hi], fmt='none', ecolor=BLUE, elinewidth=1.0, capsize=2.5, capthick=1.0, zorder=2)
    ax.scatter(x, v, s=30, color=BLUE, edgecolor=SURF, linewidth=1.2, zorder=3)
    for xi, y in zip(x, ys):
        ax.text(xi, by[y]['hi'] + 2.5, '%.1f' % by[y]['pct'], ha='center', va='bottom', fontsize=8, color=INK)
    ax.set_xticks(x); ax.set_xticklabels(['%s\n(n = %d)' % (y, by[y]['n']) for y in ys], fontsize=8)
    ax.set_xlim(-0.5, 2.5); ax.set_ylim(0, 100); ax.set_yticks(range(0, 101, 20))
    clean(ax, 'y')
    ax.text(0.075, 1.035, title, transform=ax.transAxes, fontsize=8.5, color=INK, ha='left', va='bottom', linespacing=1.25)
    ax.text(0.0, 1.035 + 0.068, tag, transform=ax.transAxes, fontsize=10, fontweight='bold', color=INK, ha='left', va='bottom')
    ax.text(0.97, 0.93, pfmt(p) + ' for trend', transform=ax.transAxes, fontsize=8, color=INK2, ha='right', va='top')
for ax in axes[:, 0]: ax.set_ylabel('Models, %', color=INK)
fig.subplots_adjust(wspace=0.12, hspace=0.5)
save(fig, 'Figure3')
print('figures written')
