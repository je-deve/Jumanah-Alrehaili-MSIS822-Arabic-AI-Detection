"""Render the notebook and source diagrams with Matplotlib."""
from pathlib import Path
import json
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.backends.backend_pdf import PdfPages
from matplotlib.patches import FancyBboxPatch, Circle, Polygon
from matplotlib.font_manager import FontProperties
from matplotlib.textpath import TextToPath

base = Path(__file__).resolve().parent
charts = json.loads((base / 'charts.json').read_text())
measure = TextToPath()
ink, muted, line = '#122e46','#344e64','#607c91'
teal, blue, amber = '#006d61','#205997','#914409'
W = 960
def font(size, bold):
    return FontProperties(family='DejaVu Sans',size=size,weight='bold' if bold else 'normal')
def width(s,size,bold):
    return measure.get_text_width_height_descent(s,font(size,bold),False)[0]
def wrap(s,limit,size,bold=False):
    lines=['']
    for word in s.split():
        test=(lines[-1]+' '+word).strip()
        if width(test,size,bold) > limit:
            assert lines[-1], (s,word,limit)
            lines.append(word)
        else: lines[-1]=test
    return lines
green='#278559'
purple='#7350a5'
magenta='#a32361'
sea='#006e7d'
def render(chart,pdf):
    slug,section,title,source,rows=chart
    overview=slug=='flow_project'
    layout=[]
    top=68
    for i,row in enumerate(rows if not overview else []):
        cells=[]
        for val in row:
            kind=val[0] if val[0] in '/?!' else '-'
            w=(800-24*(len(row)-1))/len(row) if len(row)>1 else (420 if kind in '?!' else 658)
            lines=wrap(val.lstrip('/?!'),w*(.60 if kind in '?!' else .8 if kind=='/' else .91),17,True)
            cells.append((kind,w,lines))
        h=max((62+42*(len(l)-1) if k in '?!' else 28+24*len(l)) for k,_,l in cells)
        layout.append((top,h,cells))
        top+=h+52
    height=310 if overview else top+135
    fig=plt.figure(figsize=(W/72,height/72),dpi=72,facecolor='white')
    ax=fig.add_axes([0,0,1,1],xlim=(0,W),ylim=(height,0));ax.set_axis_off()
    def label(x,y,t,size=17,color='white',bold=True,ha='center'):
        ax.text(x,y,t,va='center',ha=ha,fontproperties=font(size,bold),color=color,parse_math=False)
    def pill(x,y,w,h,col):
        ax.add_patch(FancyBboxPatch((x-w/2,y-h/2),w,h,boxstyle=f'round,pad=0,rounding_size={h/2}',fc=col,ec='none'))
    def line(points,col=green,lw=2.5):
        ax.plot(*zip(*points),color=col,lw=lw,solid_capstyle='round')
    def arrow(x,y):
        ax.add_patch(Polygon([(x-6,y-12),(x+6,y-12),(x,y)],color=green))
    if overview:
        colors=['#9635ae','#7350a5','#096b9e','#b35c03','#377b39']
        ax.add_patch(Circle((149,155),122,fc='#112f45',ec='#eff5fa',lw=8))
        label(149,137,'My project',28);label(149,174,'5 phases',22,'#abe5d6')
        for i,(name,color,row) in enumerate(zip(['Data','Cleaning','Features','Models','Results'],colors,rows)):
            y=35+i*60
            line([(264,155),(326,y),(334,y)],color,2)
            pill(654,y,596,49,color)
            ax.add_patch(Circle((356,y),21,fc='white',ec=color,lw=3))
            label(356,y,str(i+1),19,color)
            t=name+'   •   '+row[0]
            assert width(t,17,True)<545,t
            label(394,y,t,17,ha='left')
    else:
        assert width(title,23,True)<670
        label(30,27,title,23,ink,ha='left')
        label(930,27,section,13,sea,ha='right')
        pill(480,73,134,36,green);label(480,73,'Start')
        prev=[480];bottom=91;last=''
        for y,h,cells in layout:
            y+=65
            centers=[480+(n-(len(cells)-1)/2)*(cells[0][1]+24) for n in range(len(cells))]
            mid=(bottom+y)/2
            for x in prev:line([(x,bottom),(x,mid)])
            line([(min(prev+centers),mid),(max(prev+centers),mid)])
            for n,x in enumerate(centers):
                line([(x,mid),(x,y-9)]);arrow(x,y-1)
                if last=='?':label(x+13,mid+10,['Yes','No'][n],14,green,ha='left')
                if last=='!':label(x+13,mid,'Yes',14,green,ha='left')
            for x,(k,w,lines) in zip(centers,cells):
                a=x-w/2;b=x+w/2;cy=y+h/2
                if k in '?!':
                    pts=[(a,cy),(x,y),(b,cy),(x,y+h)];col=purple
                else:
                    off=22 if k=='/' else 0
                    pts=[(a+off,y),(b,y),(b-off,y+h),(a,y+h)];col=magenta if off else sea
                ax.add_patch(Polygon(pts,color=col))
                for m,t in enumerate(lines):
                    dy=(m-(len(lines)-1)/2)*23
                    assert width(t,17,True)+8 < (w*(1-2*(abs(dy)+10)/h) if k in '?!' else w-(44 if k=='/' else 0)),t
                    label(x,cy+dy,t)
                if k=='!':
                    back=layout[1][0]+39;line([(b,cy),(917,cy),(917,back),(480,back)])
                    label(b+22,cy-14,'No',14,green)
            prev=centers;bottom=y+h;last=cells[0][0]
        end=bottom+54
        for x in prev:line([(x,bottom),(x,bottom+18)])
        line([(min(prev+[480]),bottom+18),(max(prev+[480]),bottom+18)])
        line([(480,bottom+18),(480,end-24)]);arrow(480,end-19)
        pill(480,end,134,36,green);label(480,end,'End')
        label(480,end+42,source,13,muted)
    fig.savefig(base/(slug+'.png'),dpi=180 if overview else 144)
    pdf.savefig(fig);plt.close(fig)
if __name__=='__main__':
    matplotlib.rcParams['pdf.fonttype']=42
    with PdfPages(base/'Flowcharts.pdf',metadata={'Title':'MSIS822 | Project flowcharts'}) as pdf:
        for chart in charts:render(chart,pdf)
    report=base.parents[1]/'reports/figures'
    if report.is_dir():(report/'pipeline.png').write_bytes((base/'flow_project.png').read_bytes())
    print(len(charts),'verified charts')
