"""Reproduce public group-level tables. No per-sample file is opened."""
from .decision import audit, gate, ROOT, SITES, METHODS

EXPORT = 'd4e24e854bb3060d81e99c36950b949676bb0cd79ae3484a2e5a291a898c43d6'
RECEIPTS = {'seven': 'c470a18a848a27033603d570a46f74ca670a35c42a78ba051f355eea179e995d',
            'breast': 'a8f91f653397d0d779c4852bdbd0cc039606d862e0035dfb9f74287530c83c64',
            'spain': '8aacc57df244729ef09297169b7a50499a49780e7856e2a3e30bffc70f080f1e'}

SEVEN = ('seven', 'macro', 'six', *SITES, 'hz')
BREAST = ('breast', 'breast_macro', 'breast_clean', 'MTBLS8920', 'ST003936', 'ST004098',
          'MSV000097229', 'breast_day', 'breast_other_day')
SECTIONS = [('main', '七研究和杭州', SEVEN), ('breast', '乳腺三训一测', BREAST),
            ('spain', '已拆封西班牙参照', ('polar', 'apolar'))]
TITLE = dict(zip(SEVEN+BREAST+('polar', 'apolar'), (
    '七研究加权 693', '七研究等权', '去捷克加权 438', '天津肺 151', '温州肺 63', '北京肺 40',
    '北京胰 17', '捷克胰 255', '肾血清 138', '肾血浆 29', '杭州 ST004767 101',
    '乳腺加权 348', '乳腺四项等权', '前三项等权', '乳腺 57', '乳腺 71', '乳腺 65',
    '乳腺 155', 'MSV000097229 同日配对', 'MSV000097229 异日配对', 'POLAR 80', 'APOLAR 81'
), strict=True))
LABELS = dict(zip(METHODS, ('原谱', '初始', '冻结', '冻结＋原谱', 'A0', '冻结＋gate',
                            '原谱头', '初始头', '冻结头', '训练换', '预测换', '头训换', '头测换',
                            '原谱头训换', '原谱头测换'), strict=True))
DELTA = ('fm-raw', 'fm-e0', 'fm_gate-a0', 'fm_raw-raw', 'fm_raw-fm', 'fm-train', 'fm-test',
         'hfm-raw', 'hfm-hraw', 'hfm-he0', 'hfm-fm', 'hfm-htrain', 'hfm-htest',
         'hraw-raw', 'hraw-hraw_train', 'hraw-hraw_test')


def metric(r, m):
    if m not in r:
        return '—'
    k, digits = (1, 4) if m == 'auc' else (100, 2)
    return ' '.join(f'{v*k:.{digits}f}' if i == 0 else f'[{v*k:.{digits}f},'
                    if i == 1 else f'{v*k:.{digits}f}]' for i, v in enumerate(r[m]))


def section(heading, keys, result):
    body = [f'# 冻结评测附表｜{heading}', '[返回阶段二报告](../fm2-triplet-stage2-20261228.md)',
            '每个数字后附 5,000 次配对重抽 95% 区间。ACC 用百分数表示，ACC 差用百分点表示。'
            '跨日和同日只定义配对 AUC。每个预算排除查询自身。表中差值均为前者减后者。',
            '原谱为无 RT 全谱强度两列。初始和冻结对应同一骨干的第 0 轮与封存轮。'
            '默认读出为 Ridge，带“头”的方法改用监督 Triplet。训练换和预测换均为 3 次同格换值的指标均值，'
            '对应方法按同样规则拟合。A0 为原谱与 gate 的标准化分数等权融合。']
    for key in keys:
        suffix = ' · '+key if key.startswith(('MTBLS','MSV','ST','Zenodo')) else ''
        body.append('## '+TITLE[key]+suffix)
        for name, table in result.items():
            body.append('### '+name)
            for methods, title in ((METHODS, '分数'), (DELTA, '配对差值')):
                lines = [f'| {title} | 参照数 | AUC | ACC |', '| --- | --- | --- | --- |']
                for method in methods:
                    if method not in table[key]['10']:
                        continue
                    label = ' − '.join(LABELS[s] for s in method.split('-'))
                    for b in ('0', '5', '10'):
                        row = table[key][b][method]
                        a, c = [metric(row, m) for m in ('auc','acc')]
                        lines.append(f'| {label} | {b} | {a} | {c} |')
                body.append('\n'.join(lines))
    return '\n\n'.join(body)+'\n'


def main():
    tables, promoted = audit(EXPORT, RECEIPTS)
    out = ROOT.parents[1]/'tables'
    out.mkdir(exist_ok=True)
    for name, title, keys in SECTIONS:
        for candidate, values in tables.items():
            text = section(title+' · '+candidate, keys, {candidate: values})
            (out/(name+'_'+candidate[:2].lower()+'.md')).write_text(text, encoding='utf-8')
    for candidate, values in tables.items():
        for key in ('fm', 'hfm'):
            print(candidate, key, 'failed', [x for x, ok in gate(values, key).items() if not ok])
    print('branch', 'A' if promoted else 'B')


if __name__ == '__main__':
    main()
