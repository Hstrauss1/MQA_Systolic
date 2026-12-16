"""Render the two RTL schedules for N=16, C=4 as an accessible SVG."""
from pathlib import Path
import csv

ROOT = Path(__file__).resolve().parents[1]


def emit():
    out=['<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 1060 560" role="img" aria-labelledby="title desc">',
         '<title id="title">Four columns cover a causal attention triangle</title>',
         '<desc id="desc">A gap-free schedule uses 34 slots. Two aligned two-column broadcasts need 36 slots, with eight unused column slots shown in stripes.</desc>',
         '<defs><pattern id="idle" width="6" height="6" patternUnits="userSpaceOnUse"><rect width="6" height="6" fill="#f7e5de"/><path d="M-1 1l2 -2M0 6l6 -6M5 7l2 -2" stroke="#c06449" stroke-width="1.5"/></pattern></defs>',
         '<rect width="1060" height="560" rx="12" fill="#f8fafc"/>']
    def text(x,y,s,sz=15,color='#122a40',weight=400,anchor='start'):
        out.append(f'<text x="{x}" y="{y}" text-anchor="{anchor}" font-family="DejaVu Sans,Arial,sans-serif" font-size="{sz}" font-weight="{weight}" fill="{color}">{s}</text>')
    def box(x,y,w,h,c):
        out.append(f'<rect x="{x}" y="{y}" width="{w}" height="{h}" rx="2" fill="{c}"/>')
    text(28,38,'A full causal triangle in 34 key slots',25,weight=700)
    text(28,65,'One color block is one query. Its width counts the keys processed in order, starting at key 0.',16)
    left,dx=120,25
    colors=['#4c6893','#007a78','#974423','#007a78']
    for i,(name,filename) in enumerate([('Alternating waves','compact'),('Dual broadcast','dual16')]):
        with (ROOT/'results/cluster'/(filename+'.csv')).open() as f:
            rows=list(csv.DictReader(f))
        total=34 if i==0 else 36
        assert len(rows)==2 and all(int(r['slots'])==total and int(r['active_head_keys'])==136 for r in rows)
        top=121+i*212
        text(28,top-18,name,18,weight=700)
        text(1020,top-18,f'{total} slots   /   {4*total-136} idle column slots',16,'#344b60',600,'end')
        seen=[]
        for j in range(4):
            y=top+34*j
            text(28,y+20,f'Col {j}',14,'#344b60',600)
            ts=0
            if i==0:
                tasks=[j,10-2*j,5+2*j,15-j]
            else:
                ends=([2,6,12,16],[4,8,10,14])[j//2]
                tasks=[end-2+j%2 for end in ends]
            for k,q in enumerate(tasks):
                seen.append(q)
                x=left+ts*dx
                width=(q+1)*dx
                col=colors[k] if not i else ['#384f76','#5873a0'][k%2]
                box(x,y,width-2,28,col)
                text(x+(width-2)/2,y+19,('Q' if q else '')+str(q),14,'white',600,'middle')
                ts+=q+1
                if i and j%2==0:
                    box(left+ts*dx,y,dx-2,28,'url(#idle)')
                    ts+=1
            assert ts==total
        assert sorted(seen)==list(range(16))
        for j in [0,4,8,12,16,20,24,28,32,total]:
            text(left+j*dx,top+151,str(j),13,'#405468',anchor='middle')
    for x,c,s in [(28,colors[0],'Prefix'),(185,colors[1],'Forward'),(355,colors[2],'Reverse'),(520,'#384f76','Broadcast groups'),(785,'url(#idle)','Idle column')]:
        box(x,516,24,16,c)
        text(x+32,530,s,15,'#344b60')
    out.append('</svg>')
    return '\n'.join(out)+'\n'


if __name__=='__main__':
    (ROOT/'experimental/causal-waves.svg').write_text(emit(),encoding='utf-8',newline='\n')
