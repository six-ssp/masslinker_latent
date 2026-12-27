"""Replot public training histories from the aggregate CSV without torch or private data."""
import argparse
import csv
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
from matplotlib import pyplot as plt
from matplotlib.ticker import PercentFormatter
import numpy as np

NAVY, GREY, BLUE, TEAL, ORANGE, VIOLET = '#132C43', '#496579', '#3267AC', '#067B78', '#B04F22', '#755799'


def trace(root):
    with (root/'epochs.csv').open() as f:
        rows = list(csv.DictReader(f))
    if [int(r['epoch']) for r in rows] != list(range(31)):
        raise ValueError('expected all epochs')
    def col(k):
        return np.array([float(r[k] or 'nan') for r in rows])
    ep = col('epoch')
    chosen = 1+col('score')[1:].argmax()
    fig, axes = plt.subplots(2, 2, figsize=(15, 9), dpi=100)
    fig.subplots_adjust(left=.081, right=.962, top=.795, bottom=.12, hspace=.68, wspace=.225)
    fig.text(.06, .937, 'MASSLINKER   /   FM v2      +      PHYSICAL VALIDATION', color=TEAL,
             size=11, weight='bold')
    fig.text(.06, .882, 'Contrastive losses fall, but retrieval loses its early gains',
             color=NAVY, size=23, weight='bold')
    fig.text(.06, .844, f'No disease labels    /    6,509 training spectra    /    1,666 validation spectra    /    Frozen at epoch {chosen}',
             color=GREY, size=13)
    def style(ax, title):
        ax.set_title(title, size=14, color=NAVY, loc='left', weight='bold', pad=12)
        ax.set_xlim(-.3, 30.3)
        ax.set_xticks(range(0, 31, 5))
        ax.tick_params(colors=GREY, labelsize=10, length=0, pad=6)
        ax.spines[:].set_visible(False)
        ax.grid(axis='y', color='#DBE4EC', alpha=.95, zorder=-2)
        ax.axvline(chosen, lw=1.3, color=VIOLET, linestyle=':', zorder=1)
        ax.legend(ncol=3, loc='upper center', bbox_to_anchor=(.5, -.135), frameon=False,
                  fontsize=10, labelcolor=NAVY, handlelength=2, columnspacing=1.2)
    def line(ax, y, label, color):
        ax.plot(ep, y, marker='o', markersize=3.5, color=color, label=label, lw=2)
        ax.plot(chosen, y[chosen], 'o', ms=8, mec='white', color=color)
    a, b, c, d = axes.flatten()
    line(a, col('loss'), 'Total', NAVY)
    line(a, col('mim'), 'Reconstruction', ORANGE)
    a.set_yscale('log')
    a.set_yticks([.04, .08, .16, .32, .64], labels=['0.04', '0.08', '0.16', '0.32', '0.64'])
    a.minorticks_off()
    style(a, 'A    Training loss   /   log scale')
    line(b, col('inv'), 'Instrument perturbation', TEAL)
    line(b, col('pair'), 'Real pairs', BLUE)
    b.set_ylim(bottom=0)
    style(b, 'B    Unweighted contrastive objectives')
    line(c, col('mrr'), 'Retrieval head', BLUE)
    c.axhline(col('raw_mrr')[0], lw=1.8, ls='--', color=TEAL, label='Raw intensity')
    c.axhline(col('mrr')[0], lw=1.3, ls='-.', color=GREY, label='Epoch 0')
    style(c, 'C    Mean reciprocal rank   /   309 paired specimens')
    for k, label, ink in (('r2', 'True context', TEAL), ('shuffled', 'Mismatched context', ORANGE)):
        y = col(k)
        y[0] = np.nan
        line(d, y, label, ink)
    d.axhline(0, lw=1.4, ls='--', color=GREY, label='Mean')
    d.set_ylim(top=.025)
    d.yaxis.set_major_formatter(PercentFormatter(xmax=1., decimals=0))
    style(d, 'D    Deviation R²   /   trained epochs only')
    fig.text(.06, .028, 'Epoch on each x-axis. Dotted line = selected checkpoint. Retrieval uses two paired studies. Reconstruction uses all four.',
             size=11, color=GREY)
    fig.savefig(root/'training.png', dpi=240, facecolor='white')
    plt.close(fig)


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('folder', type=Path)
    trace(p.parse_args().folder)
