"""Draw post-decision diagnostics from aggregate receipts only."""
import matplotlib.pyplot as plt
import numpy as np

from .v2_audit import read
from .v2_figures import style, heading, save, INK, GRID, TEAL, BLUE, CLAY, VIOLET, MUTED
from .v2_pretrain import PRIVATE
from .v2_stage0 import check

ORDER = ['raw', 'full', 'pathways', 'bands', 'pca256', 'pca512', 'raw_full']
LABELS = ['原始强度', '完整表示', '仅通路', '仅物理带', 'PCA 256', 'PCA 512', '双轨等能']


def plot_scale(scale, diagnostic):
    style()
    fig, axes = plt.subplots(2, 2, figsize=(14.4, 10))
    fig.subplots_adjust(left=.11, right=.95, top=.78, bottom=.12, wspace=.32, hspace=.60)
    heading(fig, '03     FROZEN READOUTS', '研究数量与读出方式对无标签验证的影响',
            '每种规模独立训练，固定轮数。下排使用 16 研究重训的末轮冻结权重，评估 309 对跨极性样本。')
    rows = scale['rows']
    for ax, metric, title in zip(axes[0], ['mrr_full', 'r2_true'],
                                 ['完整表示的跨极性 MRR', '细格居中重建 R²']):
        ax.set_title(title, loc='left')
        ax.grid(axis='y')
        ticks = [f"{s['studies']} 项研究\n{s['injections']:,} 针" for s in rows]
        ax.set_xticks([0, 1, 2], ticks)
        ax.set_xlim(-.17, 2.17)
        for key, color, ls, marker, tag in [
            ('final', TEAL, '-', 'o', '末轮'), ('best', BLUE, '--', 's', '综合选轮')]:
            y = np.array([s[key][metric] for s in rows])
            ax.plot(range(3), y, color=color, label=tag, marker=marker, ls=ls,
                    ms=8 if key == 'final' else 5, lw=2)
            if key == 'final':
                for i, v in enumerate(y):
                    ax.annotate(f'{v:.4f}', (i, v), xytext=(0, -18 if i == 1 and metric == 'r2_true' else 11), ha='center',
                                textcoords='offset points', color=TEAL, fontsize=10.5, weight='bold')
        ax.axhline(.1163 if metric == 'mrr_full' else 0, color=MUTED, lw=1.1, ls=':',
                   label='原始强度' if metric == 'mrr_full' else '组均值')
        ax.margins(y=.35)
        ax.tick_params(length=0, pad=8)
        ax.legend(loc='lower center', bbox_to_anchor=(.5, -.38), ncol=3, frameon=False, fontsize=9.3)
    readout = diagnostic['rows']
    for j, ax in enumerate(axes[1]):
        y = np.arange(len(ORDER))
        ax.set_title(['直接余弦检索 MRR', '跨极性岭回归后的检索 MRR'][j], loc='left')
        ax.set_yticks(y, LABELS)
        ax.grid(axis='x')
        ax.tick_params(length=0, pad=7)
        ax.set_ylim(len(y)-.5, -.5)
        for i, mode in enumerate(ORDER):
            point = readout[mode]
            x = point['ridge']['mean']['mrr'] if j else point['mrr_full']
            color = MUTED if i == 0 else (BLUE if j else TEAL)
            if j:
                wrong = point['ridge']['mean']['mrr_wrong']
                ax.plot([x, wrong], [i, i], c='#c2cfdb', lw=2)
                ax.scatter(wrong, i, s=24, color=CLAY, marker='x', zorder=3)
            ax.scatter(x, i, s=65, c=color, zorder=3)
            ax.annotate(f'{x:.4f}', (x, i), xytext=(9, 0), textcoords='offset points',
                        va='center', color=INK, fontsize=10.2)
        xmax = max((r['ridge']['mean']['mrr'] if j else r['mrr_full']) for r in readout.values())
        ax.set_xlim(0, xmax*1.23)
    fig.text(.04, .04, 'Ridge 只从训练对拟合另一极性的实测强度，橙色叉号表示异人错配。研究集合、训练针数和更新步数同时变化。', color=MUTED)
    save(fig, 'diagnostics')


def plot_flow(flow):
    style()
    fig, axes = plt.subplots(2, 2, figsize=(13, 8.8))
    fig.subplots_adjust(left=.09, right=.96, top=.755, bottom=.135, wspace=.23, hspace=.48)
    heading(fig, '03     RECTIFIED FLOW', '跨极性传输是否更接近配对标本',
            'A10 冻结投影 · 309 对 · 按研究内配对数加权。左列比较检索排名，右列比较去除组间偏移后的重建保真度。')
    for i, (name, tag) in enumerate([('pos_to_neg', '正 → 负'), ('neg_to_pos', '负 → 正')]):
        values = flow['directions'][name]['trajectory']
        t = [p['t'] for p in values]
        for j, (key, title) in enumerate([('mrr', '检索 MRR'), ('centered_r2', '居中传输 R²')]):
            ax = axes[i, j]
            ax.set_title(tag + '   /   ' + title, loc='left')
            ax.grid(axis='y')
            for suffix, color, label, ls in [('', TEAL if not j else BLUE, '同标本', '-'),
                                             ('_wrong', CLAY, '异人错配', '--')]:
                ax.plot(t, [p[key+suffix] for p in values], label=label, c=color, ls=ls,
                        marker='o' if not suffix else 'x', lw=2, ms=5.5)
            ax.axhline(values[0][key], color=MUTED, ls=':', lw=1.2, label='未传输')
            ax.margins(y=.2)
            ax.set_xticks([0, .25, .5, .75, 1], ['0', '0.25', '0.50', '0.75', '1.00'])
            ax.tick_params(length=0, pad=7)
            if i == 0 and not j:
                ax.legend(loc='lower left', bbox_to_anchor=(0, 1.15), frameon=False, ncol=3)
    fig.text(.06, .047, '横轴为 8 步欧拉积分的进度。0 为原始投影，1 为传输终点。R² 为负表示误差高于用目标组均值预测。', color=MUTED)
    save(fig, 'flow')


def validate_b():
    """Verify all three independent repeats, the locked decision and diagnostic sources."""
    from .v2_branch_b import authenticate, checksums
    from .v2_pretrain import seal_check
    record = read(PRIVATE/'branch_b.json')
    top = authenticate(record['decision'])
    if top['entries'] or record['code'] != checksums():
        raise ValueError('unexpected scope or implementation drift')
    root = PRIVATE/'scale'
    check(root/'summary.json', record['scale'])
    scale = read(root/'summary.json')
    check(root/'protocol.json', scale['protocol'])
    protocol = read(root/'protocol.json')
    check(PRIVATE/'top.json', protocol['top'])
    sizes = [4, 8, 16]
    sites = [set(protocol['sites'][str(n)]) for n in sizes]
    if not (list(map(len, sites)) == sizes and sites[0] < sites[1] < sites[2]):
        raise ValueError('study nesting')
    if [v['studies'] for v in scale['rows']] != sizes:
        raise ValueError('scale sizes')
    for row in scale['rows']:
        folder = root/row['name']
        check(folder/'result.json', row['result_sha'])
        current = seal_check(folder)
        if (current['config'] != dict(top['scaling_design'], name=row['name'])
                or row['best'] != current['best'] or row['initial'] != current['initial']
                or row['final'] != read(folder/'epochs.json')[-1]):
            raise ValueError('replay drift')
        check(folder/'final.pt', row['final_sha'])
        for i, digest in enumerate(current['trace_sha'], 1):
            check(folder/f'steps_{i:02d}.json', digest)
    last = scale['rows'][-1]
    for name in ['best', 'final']:
        subset = record['unlabelled'][name]
        if (subset['sha256'] != last[name+'_sha'] or subset['epoch'] != last[name]['epoch'] or
                (subset['train_n'], subset['val_n'], subset['val_pairs']) != (6509, 1666, 309)):
            raise ValueError('readout binding')
        for line in subset['rows'].values():
            if (line['ridge']['alpha'] != 1 or line['ridge']['train_pairs'] != 2964
                    or line['ridge']['val_pairs'] != 309):
                raise ValueError('unpaired readout')
    flow = record['flow']
    if (flow['pair_count'] != 309 or flow['assay_count'] != 0 or
            flow['directions']['metab_to_lipid'] is not None):
        raise ValueError('transport coverage')
    if abs(sum(flow['directions'][k]['trajectory'][0]['mrr'] for k in ['pos_to_neg','neg_to_pos'])
           / 2 - flow['mrr_head']) > 1.e-6:
        raise ValueError('identity mismatch')
    return record, scale


if __name__ == '__main__':
    record, series = validate_b()
    plot_scale(series, record['unlabelled']['final'])
    plot_flow(record['flow'])
