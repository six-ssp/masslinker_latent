"""Evidence-bound prose targets and leakage-aware grouping for generation."""
import hashlib

GROUPS={'cancer':'癌症组','control':'对照组','parkinson':'帕金森病组'}
PROMPT='根据给定质谱表征，生成简短的样本描述，描述训练资料中有依据的样本或实验信息、人口学属性及研究分组。不要补写病史、诊疗建议或未记录的数值。'

def render_target(row):
    parts=[]
    technical=row.get('technical_text','').strip()
    if technical:
        technical=technical.replace('Homo sapiens','人类').replace('plasma','血浆').replace('serum','血清')
        parts.append('样本与实验记录：'+technical.rstrip('.')+'。')
    values=row.get('reviewed_values',{})
    if 'age' in values:
        value=values['age'].replace(' years','岁').replace(' months','个月')
        parts.append('记录年龄为'+value+'。')
    for field in ['sex','gender']:
        if field in values:
            value={'male':'男性','female':'女性'}[values[field]]
            parts.append('记录性别（'+field+'）为'+value+'。')
    if 'bmi' in values:parts.append('记录BMI为'+values['bmi']+'。')
    if row.get('label'):
        parts.append('研究分组标注为'+GROUPS[row['label']]+'。')
    if not values and not row.get('label'):raise ValueError('No individual-level supervised content')
    return ''.join(parts)

class UnionFind:
    def __init__(self):self.parent={}
    def find(self,k):
        self.parent.setdefault(k,k)
        while self.parent[k]!=k:
            self.parent[k]=self.parent[self.parent[k]];k=self.parent[k]
        return k
    def join(self,a,b):
        a,b=self.find(a),self.find(b)
        if a!=b:self.parent[max(a,b)]=min(a,b)

def group_key(tokens):return hashlib.sha256('\n'.join(sorted(tokens)).encode()).hexdigest()
