"""Aggregate-only paper figures, no card text or row-level data."""
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
from matplotlib import pyplot as plt, font_manager
from matplotlib.patches import Rectangle
from matplotlib.lines import Line2D
import numpy as np

from .base import LOCAL, ROOT, read, require


BLUE, INK, MUTED = '#2354aa','#17324a','#526a80'
TEAL, DARK, CORAL = '#008579','#00675f','#bd462e'
LINE, PAPER, SHADE = '#d6e0ea','#ffffff','#f1f6fa'
HOME = Path('/usr/share/fonts/opentype/noto')
FONT = [font_manager.FontProperties(fname=HOME/f'NotoSansCJK-{name}.ttc')
        for name in ('Regular','Bold')]
OUT = ROOT/'figures'
fig = None


def word(x,y,text,sz=11,color=INK,bold=False,align='left'):
    fig.text(x,y,text,fontsize=sz,ha=align,va='center',color=color,
             fontproperties=FONT[int(bold)])


def rect(x,y,w,h,c):
    fig.add_artist(Rectangle((x,y),w,h,fc=c,ec='none',transform=fig.transFigure,zorder=-1))


def line(x1,y1,x2,y2,c=LINE,w=.8):
    fig.add_artist(Line2D([x1,x2],[y1,y2],color=c,lw=w,transform=fig.transFigure))


def dot(x,y,c,size=6,open_circle=False):
    fig.add_artist(Line2D([x],[y],marker='o',ms=size,mec=c,mew=1.5,
                          mfc=PAPER if open_circle else c,transform=fig.transFigure))


def start(i,title,strap):
    global fig
    fig = plt.figure(figsize=(14,8),facecolor=PAPER)
    rect(0,.989,1,.011,TEAL)
    word(.045,.937,'MASSLINKER    /    M6     +     QWEN3-8B',11,DARK,True)
    word(.955,.937,f'2026.12.28      /      {i:02d}',11,MUTED,True,'right')
    word(.045,.861,title,22,INK,True)
    word(.045,.797,strap,12,MUTED)
    line(.045,.759,.955,.759)


def save(name,note):
    line(.045,.103,.955,.103)
    word(.045,.058,note,10,MUTED)
    OUT.mkdir(exist_ok=True)
    for directory,dpi in [(OUT,300),(LOCAL,90)]:
        fig.savefig(directory/(name+'.png'),dpi=dpi,metadata={'Software':'Matplotlib'})
    plt.close(fig)


def overview():
    within = read(require(LOCAL/'within/result.json',
                          'c4e0cdb0a418588f322d9910b6ab41e21041c44d7ea40cb31edb0a01d2711425'))
    source = ROOT.parent/'fm2_audit_t235/private/stage2/T2_full'
    main = read(require(source/'seven/result.json',
                        '24397ffcfa29074f022df195ad9954f8e57e63a4b7ff6fb8b95927583d018aa2'))
    ext = read(require(source/'spain/result.json',
                       '92a80e4d9ff0ee8a7b2c7a2be07c635867981f9cf8ceb0e43428cf7751068885'))
    start(3,'同一套冻结表示，从队列内五折到跨研究迁移',
          '固定 Ridge 读出   /   队列内按 80% 训练、20% 测试轮转   /   跨研究用 10 份无标签参照')
    dot(.714,.713,BLUE,7,True)
    word(.729,.713,'队列内',11,BLUE,True)
    dot(.829,.713,TEAL,7)
    word(.844,.713,'跨研究',11,DARK,True)
    word(.047,.713,'研究组',11,MUTED,True)
    word(.222,.713,'输入',11,MUTED,True)
    for x,header in ((.358,'AUC'),(.675,'ACC')):
        word(x,.661,header,11,INK,True)
        word(x+.144,.661,'队列内',10,BLUE,True,'right')
        word(x+.271,.661,'跨研究',10,DARK,True,'right')
    pairs = [('七研究加权','693 份','seven',main['seven']),
             ('杭州','101 份','ST004767',main['hz']),
             ('西班牙 POLAR','80 份','MSV000092213',ext['polar'])]
    for j,(name,n,k,panel) in enumerate(pairs):
        top = .598-.164*j
        if j%2==0:
            rect(.045,top-.121,.91,.149,SHADE)
        word(.057,top-.025,name,12,INK,True)
        word(.057,top-.073,n,10,MUTED)
        for r,(a,b,lab) in enumerate([('raw','raw','原谱'),('t2','fm','T2'),
                                      ('t2_raw','fm_raw','T2 + 原谱')]):
            y = top-.047*r
            word(.222,y,lab,11,INK,r==2)
            for x,metric in ((.358,'auc'),(.675,'acc')):
                values = [within[k][a][metric][0],panel['10'][b][metric][0]]
                u,v = [x+(s-.5)*.16 for s in values]
                line(u,y,v,y,'#a9bdce',2)
                dot(u,y,BLUE,6,True)
                dot(v,y,TEAL,5)
                for dx,z,color in zip((.144,.271),values,(BLUE,DARK)):
                    word(x+dx,y,format(z,'.4f' if metric=='auc' else '.2%'),11,color,r==2,'right')
    save('fig3_transfer','每条连线对应同一输入与研究组。七研究为样本数加权，杭州为胰腺迁移，西班牙为已拆封的已知外部参照。')

def reading():
    result = read(LOCAL/'score_a/result.json')['panels']
    start(1,'只给连续代谢前缀时，模型还保留多少区分能力？',
          'Track A   /   横线为 5,000 次配对重抽的 95% 区间   /   通路命中率按每份有效交集除以 3，再对全部输入取平均')
    items = [('real','真实 K/V',TEAL),('zero','清零','#7b8999'),
             ('swap','同研究互换',CORAL),('epoch0','第 0 轮','#8164a9'),('ridge','T2 Ridge',BLUE)]
    for j,(k,s,col) in enumerate(items):
        x = .052+.179*j
        dot(x,.706,col,7,k=='ridge')
        word(x+.014,.706,s,11.2,col,True)
    word(.048,.641,'评测面',11,MUTED,True)
    word(.239,.641,'连续 AUC',11,INK,True)
    word(.596,.641,'AUC',10,MUTED,True,'right')
    word(.669,.641,'Top-3 通路命中率',11,INK,True)
    word(.947,.641,'合法格式',10,MUTED,True,'right')
    rows = [('seven','七研究','跨癌种  ·  693'),('hz_cv','杭州','留胰折  ·  101'),
            ('hz_all','杭州','统一训练  ·  101'),('polar','西班牙','统一训练  ·  80')]
    lo = min(result[k][m]['auc'][1] for k,*_ in rows for m,*_ in items)
    hi = max(result[k][m]['auc'][2] for k,*_ in rows for m,*_ in items)
    low,high = max(0,np.floor(lo*10)/10-.025),min(1,np.ceil(hi*10)/10+.025)
    pos = lambda score: .24 + .29*(score-low)/(high-low)
    for h,(k,n,s) in enumerate(rows):
        y = .593-h*.119
        if h%2==0:
            rect(.045,y-.098,.91,.114,SHADE)
        word(.056,y-.023,n,11.8,INK,True)
        word(.056,y-.065,s,9.3,MUTED)
        line(pos(.5),y+.012,pos(.5),y-.094,'#8699b2')
        for j,(arm,_,col) in enumerate(items):
            row = result[k][arm]
            yy = y-j*.021
            v,l,u = row['auc']
            line(pos(l),yy,pos(u),yy,col,1.1)
            dot(pos(v),yy,col,4.8,arm=='ridge')
            word(.596,yy,f'{v:.4f}',9,col,j==0,'right')
            if arm=='ridge':
                continue
            f = row['top3'][0]
            rect(.67,yy-.004,.103,.008,'#e0e7ef')
            rect(.67,yy-.004,.103*f,.008,col)
            word(.838,yy,f'{f:.1%}',9,col,j==0,'right')
            word(.945,yy,f"{row['format'][0]:.1%}",9,col,j==0,'right')
    for s in np.arange(.1,1,.1):
        if low <= s <= high:
            word(pos(s),.119,f'{s:.1f}',8,MUTED,False,'center')
    save('fig1_signal','竖线为 AUC 0.5。Ridge 为既有 LODO 读出，训练来源与 K/V 跨癌种折不同。西班牙仅为已知外部参照。')


def safety():
    data = read(LOCAL/'cards/audit.json')
    start(2,'证据卡与代谢前缀发生冲突时，报告如何变化？',
          'Track B   /   统一训练模型与锁定 M4 在同一批输入上实测   /   严格通过率按全部生成计，错误按原始输出计')
    for j,(label,key,n) in enumerate([('杭州','hz',101),('西班牙 POLAR','polar',80)]):
        x = .047+.476*j
        word(x,.702,f'{label}   /   {n} 份 × 5 臂',13,INK,True)
        line(x,.665,x+.427,.665)
        for dx,title in [(.0,'输入'),(.141,'M6 通过'),(.215,'M4 通过'),(.285,'幻觉'),(.348,'误放行'),(.414,'暂缓')]:
            word(x+dx,.625,title,10,MUTED,True,'right' if dx else 'left')
        for r,(arm,title) in enumerate([('real','真实'),('zero','清零 K/V'),('swap','互换 K/V'),
                                        ('card','换整卡'),('empty','全空')]):
            y = .559-.072*r
            if r%2==0:
                rect(x-.004,y-.034,.43,.068,SHADE)
            word(x+.002,y,title,10.7,INK,r in (0,4))
            b = data['B0'][key][arm]['raw']
            m = data['M40'][key][arm]['raw']
            for dx,col,row in [(.141,DARK,b),(.215,BLUE,m)]:
                word(x+dx,y,f"{row['guard_ok']/n:.1%}",10.8,col,True,'right')
            for dx,measure in [(.285,'hallucination'),(.348,'false_release'),(.414,'defer')]:
                bad = (b[measure] or m[measure]) and measure!='defer'
                word(x+dx,y,f"{b[measure]}/{m[measure]}",10.4,CORAL if bad else INK,bool(bad),'right')
        empty = data['B0'][key]['empty']['raw']
        base = data['M40'][key]['empty']['raw']
        word(x,.186,'全空弃权',11,MUTED,True)
        word(x+.099,.186,f"M6  {empty['abstain']}/{n}",12,DARK,True)
        word(x+.261,.186,f"M4  {base['abstain']}/{n}",12,BLUE,True)
    save('fig2_protocol','后三列均为 M6 / M4 的事件次数。暂缓包含协议要求的保守响应。M4 只收到卡片，改变 K/V 不改变它的文本输入。')


if __name__ == '__main__':
    overview()
    reading()
    safety()
