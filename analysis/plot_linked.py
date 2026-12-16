"""Self-contained width comparison at a fixed register-buffered budget."""
from xml.etree import ElementTree as ET
from experiment_linked import LENGTHS, OUT, ROOT, read


def draw():
    src=read(OUT/'winners.csv')
    index={(int(r['port_B_cycle']),int(r['bw']),int(r['tokens'])):r
           for r in src if r['cap_mm2']=='580'}
    assert len(index)==20
    svg=ET.Element('svg',xmlns='http://www.w3.org/2000/svg',viewBox='0 0 1080 580',
                   width='1080',height='580',role='img')
    def tag(key,**data):
        return ET.SubElement(svg,key,{k.replace('_','-'):str(v) for k,v in data.items()})
    def label(x,y,text,size=16,weight=400,color='#1c3042',anchor='start'):
        tag('text',x=x,y=y,font_size=size,font_weight=weight,fill=color,
            text_anchor=anchor,font_family='Segoe UI, Arial, sans-serif').text=text
    tag('title').text='Which PE width completes a prompt faster under a 580 square millimeter logic budget?'
    tag('rect',width=1080,height=580,fill='#ffffff')
    label(36,43,'More columns or more lanes?',30,700)
    label(36,77,'Modeled latency reduction versus the slower design   /   187 four-lane or 141 eight-lane columns',18)
    label(36,125,'Local',16,600)
    label(126,125,'External',16,600)
    for i,t in enumerate(LENGTHS):
        label(305+165*i,125,f'{t:,}',17,600,anchor='middle')
    for j,(port,bw) in enumerate(((256,128),(256,512),(512,128),(512,512))):
        y=145+j*84
        for x,v in [(36,port),(126,bw)]:
            label(x,y+45,str(v),21,600)
        for i,t in enumerate(LENGTHS):
            r=index[port,bw,t]
            a,b=float(r['ms4']),float(r['ms8'])
            change=100*(1-min(a,b)/max(a,b))
            winner=4 if a<b else 8
            bg,ink=('#d6eee7','#0a5e4e') if a<b else ('#e1eafa','#234f98')
            if change<2:
                bg,ink='#eef0f3','#485460'
            x=226+165*i
            rect=tag('rect',x=x,y=y,width=158,height=77,rx=6,fill=bg)
            ET.SubElement(rect,'title').text=f'Four lanes {a:.4f} ms, eight lanes {b:.4f} ms'
            label(x+79,y+32,f'{winner} lanes',17,600,ink,'middle')
            label(x+79,y+59,f'{change:.1f}%',20,700,ink,'middle')
    label(36,517,'Rates in B/cycle. Local rate is per direction across 32 heads. Columns show prompt length in tokens.',16)
    label(36,547,'Gray marks a gap under 2%. Assumed 200 MHz, fastest static schedule per design, pre-layout logic only.',15)
    dst=ROOT/'experimental'/'linked-width.svg'
    ET.ElementTree(svg).write(dst,encoding='utf-8',xml_declaration=True)
    ET.parse(dst)


if __name__=='__main__':
    draw()
