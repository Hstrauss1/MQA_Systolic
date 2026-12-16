"""Draw a standalone two-panel figure from the trace-weighted cycle counts."""
import csv
from pathlib import Path

OUT=Path(__file__).resolve().parents[1]/'results/real'
INK='#142c3b'
TEAL='#007969'
BLUE='#3255a4'
AMBER='#ad540b'
MUTED='#435b6d'
LIGHT='#d8e1e8'


def rows(file):
    with (OUT/file).open(encoding='utf8') as f:
        return list(csv.DictReader(f))


def figure():
    times={(r['model'],int(r['lanes'])):float(r['mean_ms']) for r in rows('speedups.csv')
           if r['trace']=='pooled' and r['storage']=='sram'}
    margins={r['trace']:r for r in rows('broadcast.csv')
             if r['storage']=='sram' and r['policy']=='best_fixed'}
    page=['<svg xmlns="http://www.w3.org/2000/svg" width="1120" height="442" viewBox="0 0 1120 442">',
          '<title>SRAM attention latency and sensitivity to KV broadcasting</title>',
          '<desc>Cached tiling has the lowest projected pooled mean. Adding 5.22 exposed cycles per key erases its lead.</desc>',
          '<rect width="1120" height="442" fill="white"/>',
          '<g font-family="Segoe UI, Arial, sans-serif">']
    def label(x,y,s,size=15,color=INK,weight=400,anchor='start'):
        page.append(f'<text x="{x}" y="{y}" font-size="{size}" font-weight="{weight}" '
                    f'fill="{color}" text-anchor="{anchor}">{s}</text>')
    def line(x1,y1,x2,y2,color=LIGHT,width=1,dash=''):
        page.append(f'<path d="M{x1},{y1} L{x2},{y2}" stroke="{color}" stroke-width="{width}" {dash}/>')
    label(32,37,'Does the linked array beat tiled attention?',25,INK,700)
    label(32,65,'Causal prefill  /  28,185 Azure requests  /  modeled SRAM arrays  /  5 ns clock  /  512 B per cycle',16,MUTED)
    line(32,82,1084,82)
    label(32,115,'Mean latency per request (ms)',19,INK,600)
    for j,(w,color) in enumerate(((4,TEAL),(8,BLUE))):
        x=158+119*j
        line(x,140,x+21,140,color,8)
        label(x+29,145,f'{w} lanes',14)
    for t in range(0,9,2):
        x=157+43*t
        line(x,165,x,357)
        label(x,378,str(t),13,MUTED,anchor='middle')
    for i,(key,title) in enumerate((('tiled','Serial tiled'),('linked','Linked'),('cached','Cached tiled'))):
        y=196+64*i
        label(32,y+6,title,16)
        for j,(w,color) in enumerate(((4,TEAL),(8,BLUE))):
            ms=times[key,w]
            x=157+43*ms
            y0=y-11+23*j
            line(157,y0,x,y0,color,16)
            label(x+6,y0+5,f'{ms:.2f}',14,INK,600)
    line(550,102,550,382)
    label(580,115,'Extra broadcast stalls needed for a tie',19,INK,600)
    label(580,143,'Cached 8-lane time / linked 4-lane time',15,MUTED)
    X=lambda x:647+39*x
    Y=lambda y:358-940*(y-.90)
    for y in (.9,.95,1,1.05,1.10):
        line(X(0),Y(y),X(10),Y(y),INK if y==1 else LIGHT,1.5 if y==1 else 1)
        label(636,Y(y)+5,f'{y:.2f}×',13,MUTED,anchor='end')
    for x in range(0,11,2):
        label(X(x),378,str(x),13,MUTED,anchor='middle')
    for name,color,caption in [('code',AMBER,'Code'),('pooled',TEAL,'Pooled'),('conv',BLUE,'Chat')]:
        row=margins[name]
        y=float(row['cached_over_linked'])
        t=float(row['extra_cycles_per_broadcast'])
        line(X(0),Y(y),X(10),Y(y+(1-y)*10/t),color,3)
        page.append(f'<circle cx="{X(t)}" cy="{Y(1)}" r="5" fill="{color}"/>')
        label(X(t)-5,Y(1)-11,f'{t:.2f}',13,color,700,'end')
        label(X(10)+7,Y(y+(1-y)*10/t)+4,caption,13,color,600)
    label(842,406,'Exposed cycles per key',15,MUTED,anchor='middle')
    label(32,406,'Lower latency is better.',15,MUTED)
    page.append('</g></svg>')
    return '\n'.join(page)


if __name__=='__main__':
    (OUT/'latency.svg').write_text(figure(),encoding='utf8')
