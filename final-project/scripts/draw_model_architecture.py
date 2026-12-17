"""Draw the M3 FiLM U-Net architecture for the README."""
from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch

OUT = Path(__file__).resolve().parents[1] / 'docs/images/architecture.png'
INK, MUTED, BLUE, TEAL, GOLD = '#193047', '#617689', '#e8f1fc', '#e2f4ee', '#be8827'


def box(ax, x, y, w, h, title, subtitle, color):
    ax.add_patch(FancyBboxPatch((x,y), w,h, boxstyle='round,pad=0.01,rounding_size=0.09',
                                fc=color, ec='#c6d7e5', lw=1.1, zorder=3))
    ax.text(x+w/2,y+h*.65,title,ha='center',va='center',fontsize=10.5,weight='bold',color=INK,zorder=4)
    ax.text(x+w/2,y+h*.29,subtitle,ha='center',va='center',fontsize=9,color=MUTED,zorder=4)


def line(ax, pts, color='#8198aa', dashed=False, arrow=True):
    for a,b in zip(pts[:-2],pts[1:-1]):
        ax.plot([a[0],b[0]],[a[1],b[1]],color=color,lw=1.5,ls='--' if dashed else '-',zorder=1)
    a,b=pts[-2:]
    if arrow:
        ax.add_patch(FancyArrowPatch(a,b,arrowstyle='-|>',mutation_scale=12,lw=1.5,color=color,
                                     linestyle='--' if dashed else '-',zorder=2))
    else:
        ax.plot([a[0],b[0]],[a[1],b[1]],color=color,lw=1.5,zorder=1)


def main():
    fig=plt.figure(figsize=(15,9),facecolor='white')
    ax=fig.add_axes((.03,.03,.94,.94)); ax.set_xlim(0,15); ax.set_ylim(0,9); ax.axis('off')
    ax.text(.25,8.75,'COLOR EN GARDE  /  MODEL M3',color='#218184',weight='bold',fontsize=10)
    ax.text(.25,8.30,'A U-Net guided by image, settings and expert',color=INK,weight='bold',fontsize=22)
    ax.text(.25,7.95,'The conditions modulate the encoder; skip connections carry image detail into the decoder.',color=MUTED,fontsize=10.5)
    ax.text(.25,7.5,'CONDITIONING',color=INK,weight='bold',fontsize=10)
    goldfill='#fff2d6'
    box(ax,.25,6.55,2.25,.7,'Develop values  P','7 normalized controls',goldfill)
    box(ax,.25,5.65,2.25,.7,'Expert identity  E','categorical: A–E',goldfill)
    box(ax,2.95,6.55,2.1,.7,'Preference MLP','7 → 64 → 64',goldfill)
    box(ax,2.95,5.65,2.1,.7,'Expert embedding','5 identities → 64',goldfill)
    box(ax,5.7,6.08,2.25,.75,'Joint condition  c','concat → 128 → 64',goldfill)
    line(ax,[(2.5,6.9),(2.95,6.9)]); line(ax,[(2.5,6),(2.95,6)])
    line(ax,[(5.05,6.9),(5.4,6.9),(5.4,6.58),(5.7,6.58)])
    line(ax,[(5.05,6),(5.4,6),(5.4,6.33),(5.7,6.33)])
    ax.text(8.5,6.86,'FiLM: 4 encoders + bottleneck',fontsize=11,weight='bold',color='#8e631a')
    ax.text(8.5,6.53,'F′ = F · (1 + γ) + β',fontsize=13,color=INK)
    ax.text(8.5,6.23,'Each stage predicts γ and β from c.',fontsize=9.5,color=MUTED)
    line(ax,[(7.95,6.48),(8.35,6.48)],color=GOLD)
    line(ax,[(6.82,6.08),(6.82,5.37),(2.78,5.37)],color=GOLD,arrow=False)
    line(ax,[(6.82,5.37),(12.0,5.37)],color=GOLD,arrow=False)
    ax.text(.25,4.97,'IMAGE PATH',fontsize=10,weight='bold',color=INK)
    xs=[2.0,4.2,6.4,8.6,10.8]
    enc=[('Encoder 1','16 channels · H'),('Encoder 2','32 channels · H/2'),
         ('Encoder 3','64 channels · H/4'),('Encoder 4','128 channels · H/8'),
         ('Bottleneck','256 channels · H/16')]
    for x,(title,sub) in zip(xs,enc):
        box(ax,x,3.8,1.65,.78,title,sub,BLUE)
        line(ax,[(x+.825,5.37),(x+.825,4.63)],color=GOLD)
        ax.text(x+.825,4.69,'FiLM',ha='center',fontsize=9,weight='bold',color='#8e631a',
                bbox=dict(facecolor='white',edgecolor='none',pad=1))
    for x,n in zip(xs[:-1],xs[1:]): line(ax,[(x+1.65,4.19),(n,4.19)])
    ax.text(.25,4.38,'RGB input',fontsize=10,weight='bold',color=INK)
    ax.text(.25,4.1,'X · 3 channels',fontsize=9,color=MUTED)
    line(ax,[(1.3,4.19),(2,4.19)])
    ax.text(6.1,3.25,'SKIP CONNECTIONS  ·  CONCATENATE',ha='center',fontsize=9,color=MUTED,weight='bold',
            bbox=dict(facecolor='white',edgecolor='none',pad=3))
    for x in xs[:4]: line(ax,[(x+.825,3.8),(x+.825,2.48)],color='#8aaac3',dashed=True)
    dec=[('Decoder 1','16 channels · H'),('Decoder 2','32 channels · H/2'),
         ('Decoder 3','64 channels · H/4'),('Decoder 4','128 channels · H/8')]
    for x,(title,sub) in zip(xs[:4],dec): box(ax,x,1.7,1.65,.78,title,sub,TEAL)
    for i in range(3,0,-1): line(ax,[(xs[i],2.09),(xs[i-1]+1.65,2.09)])
    line(ax,[(12.45,4.19),(13.4,4.19),(13.4,2.09),(10.25,2.09)])
    ax.text(13.05,3.15,'upsample',fontsize=9,color=MUTED,rotation=90)
    line(ax,[(2,2.09),(1.3,2.09)])
    ax.text(.25,2.28,'Prediction',fontsize=10,weight='bold',color=INK)
    ax.text(.25,2.0,'Ŷ · RGB',fontsize=9,color=MUTED)
    ax.text(.25,.78,'OUTPUT',fontsize=9,weight='bold',color='#218184')
    ax.text(1.1,.78,'1×1 convolution + sigmoid · sRGB [0,1]',fontsize=10,color=INK)
    ax.text(8.0,.78,'Training: compare Ŷ with expert target Y using masked L1.',fontsize=9.5,color=MUTED)
    fig.savefig(OUT,dpi=200,facecolor='white',bbox_inches='tight'); plt.close(fig)
    print(f'wrote {OUT}')


if __name__=='__main__':
    main()
