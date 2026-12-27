"""Paired bars keep call frequency separate from the number of positions."""
import json
from pathlib import Path
def gapchart(cal):
    a=['<svg xmlns="http://www.w3.org/2000/svg" width="940" height="552" viewBox="0 0 940 552"><rect width="100%" height="100%" fill="#fafaf8"/><g font-family="PingFang SC, Noto Sans CJK SC, sans-serif" font-size="15" fill="#152c40">']
    def text(x,y,s,size=15,col='#193349'):
        a.append(f'<text x="{x}" y="{y}" font-size="{size}" fill="{col}">{s}</text>')
    text(42,52,'8B 补算缺口分布',30)
    text(42,86,f"V100 32GB    /    {cal['questions']} 题    /    {cal['calls']:,} 次调用    /    {cal['g']:,} 个可替代位置")
    text(42,134,'缺口 g');text(161,134,'占全部调用',16,'#125b9d');text(554,134,'占全部可替代位置',16,'#007568')
    for i,(g,z) in enumerate(cal['bins'].items()):
        y=158+46*i
        text(42,y+18,g)
        for j,(key,color) in enumerate([('call_frac','#24699c'),('g_frac','#068175')]):
            x=161+j*393;f=z[key] or 0
            a.append(f'<rect x="{x}" y="{y}" width="260" height="21" rx="3" fill="#e8ebec"/>')
            a.append(f'<rect x="{x}" y="{y}" width="{f*520}" height="21" rx="3" fill="{color}"/>')
            text(x+272,y+17,f'{f:.2%}',15,color)
    text(42,513,'每格全宽为 50%。g 排除提示词和产生当前预测的最后一个输入位置，位置占比不代表可节省时间。',14)
    a.append('</g></svg>');Path('gap.svg').write_text(''.join(a))
if __name__=='__main__':gapchart(json.loads(Path('cal_gap.json').read_text()))
