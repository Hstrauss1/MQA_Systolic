"""Render the size crossover directly from the measured-interval sweep."""
from xml.etree import ElementTree as ET

from experiment_width import ROOT, OUT, read

SERIES = [
    ('base', '512 B/cycle, 4 queries', '#126656'),
    ('batch16', '512 B/cycle, 16 queries', '#347ab8'),
    ('external2x', '1,024 B/cycle, 4 queries', '#a25418'),
    ('external2x_batch16', '1,024 B/cycle, 16 queries', '#7b52a8'),
]


def main():
    rows = read(OUT/'columns_vs_lanes.csv')
    rows = [r for r in rows if r['flow']=='flat']
    assert len(rows)==256
    svg=ET.Element('svg',xmlns='http://www.w3.org/2000/svg',viewBox='0 0 1120 650',
                   width='1120',height='650',role='img')
    def add(tag, **data):
        return ET.SubElement(svg,tag,{k.replace('_','-'):str(v) for k,v in data.items()})
    def label(x,y,text,size=16,color='#253649',weight=400,anchor='start'):
        add('text',x=x,y=y,fill=color,font_size=size,font_weight=weight,text_anchor=anchor,
            font_family='Segoe UI, Arial, sans-serif').text=text
    def line(x,y,u,v,color='#c8d3dc',width=1):
        add('line',x1=x,y1=y,x2=u,y2=v,stroke=color,stroke_width=width)
    def x(t):
        return 92+int(t)/8192*912
    def y(v):
        return 554-(float(v)-0.6)*420
    add('title').text='Throughput of 435 four-lane columns relative to 256 eight-lane columns'
    add('rect',width=1120,height=650,fill='#ffffff')
    label(44,47,'When do extra columns beat extra lanes?',30,weight=700)
    label(44,79,'Projected prefill throughput ratio  ·  435 four-lane columns / 256 eight-lane columns',19)
    for i,(_,name,color) in enumerate(SERIES):
        a=44+265*i
        line(a,118,a+25,118,color,4)
        label(a+32,123,name,15,color,600)
    for k in range(6,16):
        v=k/10
        line(92,y(v),1004,y(v),'#687d8d' if k==10 else '#e1e7ed',2 if k==10 else 1)
        label(78,y(v)+5,f'{v:.1f}×',15,anchor='end')
    for t in range(0,8193,1024):
        line(x(t),y(.6),x(t),y(.6)+6)
        label(x(t),581,f'{t:,}',15,anchor='middle')
    label(105,201,'More columns win',16,weight=600)
    label(992,531,'Wider PEs win',16,weight=600,anchor='end')
    for i,(key,_,color) in enumerate(SERIES):
        part=[(x(r['tokens']),float(r['c4_speedup'])) for r in rows if r['variant']==key]
        assert len(part)==64 and all(.6<=v<=1.5 for _,v in part)
        add('polyline',fill='none',stroke=color,stroke_width=3.2,stroke_linejoin='round',
            points=' '.join(f'{a:.2f},{y(v):.2f}' for a,v in part))
        a,v=part[-1]
        for xpos,ratio in (next(p for p in part if p[1]>1),part[-1]):
            add('circle',cx=xpos,cy=y(ratio),r=4.8,fill=color,stroke='white',stroke_width=1)
        label(a+12,y(v)+(11 if i==3 else 3),f'{v:.2f}×',16,color,700)
    label(548,608,'Prompt length in tokens',16,weight=600,anchor='middle')
    label(44,634,'PE arithmetic area only  ·  200 MHz assumed  ·  spill policy  ·  markers show first four-lane win and last sample',14)
    dst=ROOT/'experimental'/'columns-vs-lanes.svg'
    ET.ElementTree(svg).write(dst,encoding='utf-8',xml_declaration=True)
    ET.parse(dst)


if __name__=='__main__':
    main()
