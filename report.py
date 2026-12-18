"""Generate a printable, self-contained evidence report without network rendering."""
from PIL import Image, ImageDraw, ImageFont
from io import BytesIO
from functools import lru_cache
import textwrap

NAVY='#112e43'
MINT='#087969'
INK='#243e50'
FADE='#536e7e'
PALETTE=['#0d897c','#ea8858','#527acd','#9870bc','#d5a23a','#587990','#8cab65','#d06079']

@lru_cache(None)
def font(size,bold=False):
    for face in (('arialbd.ttf','DejaVuSans-Bold.ttf') if bold else ('arial.ttf','DejaVuSans.ttf')):
        try: return ImageFont.truetype(face,size)
        except OSError: pass
    return ImageFont.load_default(size=size)

def pages(r):
    sheets=[]
    def start():
        nonlocal draw,y
        page=Image.new('RGB',(1240,1754),'white')
        sheets.append(page)
        draw=ImageDraw.Draw(page)
        draw.rectangle((0,0,1240,110),fill=NAVY)
        draw.text((72,36),'Autonomous AI Data Scientist',fill='white',font=font(33,True))
        draw.text((1165,42),'ANALYSIS REPORT',anchor='ra',fill='#9be5ce',font=font(22,True))
        draw.line((72,1662,1168,1662),fill='#cadbdc',width=2)
        draw.text((72,1684),f"{r['rows']:,} input rows   /   {r['retained']:,} retained   /   {r['missing']:,} missing cells",fill=FADE,font=font(22))
        draw.text((1168,1684),str(len(sheets)),anchor='ra',fill=FADE,font=font(22))
        y=150
    draw=None;y=0
    start()
    def room(h):
        if y+h>1625: start()
    def text(value,size=27,color=INK,bold=False,after=16):
        nonlocal y
        face=font(size,bold)
        for line in textwrap.wrap(str(value),width=max(15,int(1900/size))):
            while line:
                n=len(line)
                while n>1 and draw.textlength(line[:n],font=face)>1090: n-=1
                room(size+12)
                draw.text((72,y),line[:n],font=face,fill=color)
                y+=size+10
                line=line[n:]
        y+=after
    def heading(s):
        room(140);text(s,32,MINT,True,14)
    def clipped(t,w,f):
        t=str(t)
        if draw.textlength(t,font=f)<=w:return t
        while len(t)>1 and draw.textlength(t+'...',font=f)>w:t=t[:-1]
        return t+'...'
    text(r['prompt'][:550] or r['task'],39,NAVY,True,20)
    facts=r.get('facts',[])
    for idx in range(0,len(facts),4):
        room(123)
        for i,(k,v) in enumerate(facts[idx:idx+4]):
            x=72+i*276
            draw.rounded_rectangle((x,y,x+260,y+102),14,fill='#eaf6f3')
            draw.text((x+14,y+14),clipped(k,230,font(21)),font=font(21),fill=MINT)
            draw.text((x+14,y+43),clipped(v,230,font(34,True)),font=font(34,True),fill=NAVY)
        y+=125
    heading('Findings')
    for f in r.get('findings',[]): text(f)
    for chart in r.get('charts',[]):
        pairs=list(zip(chart['labels'],chart['values']))
        pie=chart['kind']=='pie' and len(pairs)<=8 and sum(chart['values'])>0
        height=max(335,len(pairs)*44+30) if pie else 44*len(pairs)+20
        room(height+100)
        text(clipped(chart['title'],1080,font(28,True)),28,MINT,True)
        if pie:
            angle=-90
            total=sum(chart['values'])
            for i,(k,v) in enumerate(pairs):
                end=angle+360*v/total
                draw.pieslice((100,y,405,y+305),angle,end,fill=PALETTE[i%8])
                angle=end
                t=y+i*44
                draw.rectangle((465,t+5,487,t+26),fill=PALETTE[i%8])
                draw.text((505,t),clipped(k,370,font(24)),fill=INK,font=font(24))
                draw.text((1150,t),f'{v:,.0f}  ({v/total:.1%})',anchor='ra',fill=INK,font=font(24,True))
            draw.ellipse((180,y+80,325,y+225),fill='white')
        else:
            lo=min([0]+chart['values']);hi=max([0]+chart['values'])
            sx=lambda v:430+int((v-lo)/(hi-lo or 1)*490)
            for i,(k,v) in enumerate(pairs):
                t=y+i*44
                draw.text((72,t),clipped(k,340,font(23)),fill=INK,font=font(23))
                draw.rectangle((430,t+4,920,t+27),fill='#eff4f6')
                if v: draw.rectangle((min(sx(0),sx(v)),t+4,max(sx(0),sx(v)),t+27),fill=MINT if v>=0 else '#c25642')
                unit={'%':'%','percentage points':' pp'}.get(chart['unit'],'')
                draw.text((1160,t),f'{v:,.3f}'.rstrip('0').rstrip('.')+unit,anchor='ra',fill=INK,font=font(23,True))
        y+=height
    if r.get('scores'):
        heading('Model evaluation')
        text(f"{r['winner']}   /   {r['metric']} {r['test']:.5g} on {r.get('test_rows','-')} held-out rows")
        text('Validation scores, higher is better',25,FADE,True)
        for k,v in sorted(r['scores'].items(),key=lambda kv:-kv[1]):
            text(f'{k}    {v:.5g}',24,after=6)
        heading('Permutation importance')
        for k,v in sorted(r['importance'].items(),key=lambda kv:-kv[1])[:6]:
            text(f'{k}    {v:.5g}',24,after=6)
    if r.get('ai_review'):
        heading('Optional AI interpretation')
        text(r['ai_review']['interpretation'])
        for check in r['ai_review']['checks']:text(check,25)
    for title,field in [('Recommended next steps','recommendations'),('Assumptions and limits','notes')]:
        if r.get(field):
            heading(title)
            for v in r[field]: text(v,25)
    return sheets

def pdf(r):
    sheets=pages(r)
    buf=BytesIO()
    sheets[0].save(buf,format='PDF',resolution=150,quality=89,save_all=True,append_images=sheets[1:])
    return buf.getvalue()
