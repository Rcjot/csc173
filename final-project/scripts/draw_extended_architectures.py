"""Generate the M4 and M7.1 architecture figures linked from README."""
from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch
OUT=Path(__file__).resolve().parents[1]/'docs/images'
INK='#193047'; MUTED='#617689'; BLUE='#e8f1fc'; TEAL='#e2f4ee'; GOLD='#fff1d0'; PURPLE='#eee8fa'
def box(a,x,y,w,h,t,s='',c=BLUE):
 a.add_patch(FancyBboxPatch((x,y),w,h,boxstyle='round,pad=.01,rounding_size=.08',fc=c,ec='#c6d7e5',lw=1,zorder=3)); a.text(x+w/2,y+h*.64,t,ha='center',va='center',fontsize=9.5,weight='bold',color=INK,zorder=4)
 if s:a.text(x+w/2,y+h*.27,s,ha='center',va='center',fontsize=7.5,color=MUTED,zorder=4)
def ar(a,p,c='#8198aa',d=False): a.add_patch(FancyArrowPatch(p[0],p[1],arrowstyle='-|>',mutation_scale=11,lw=1.3,color=c,linestyle='--' if d else '-',zorder=2))
def start(title,sub):
 f=plt.figure(figsize=(13,7.4),facecolor='white'); a=f.add_axes((.035,.04,.93,.92)); a.set_xlim(0,13);a.set_ylim(0,7.4);a.axis('off');a.text(.25,7.05,title,fontsize=20,weight='bold',color=INK);a.text(.25,6.67,sub,fontsize=9.5,color=MUTED);return f,a
def m4():
 f,a=start('M4  /  M3 + frozen semantic prior','A frozen ADE20K SegFormer branch produces class-probability features, fused only into the first convolutional encoder stage.')
 box(a,.35,4.45,1.45,.7,'RGB image X','input',BLUE);box(a,2.25,4.45,1.85,.7,'Conv encoder 1','DoubleConv · 16 ch',BLUE);box(a,4.7,4.45,1.85,.7,'Feature fusion','concat → 1×1 conv',TEAL);box(a,7.2,4.45,2.0,.7,'Remaining M3 U-Net','encoders 2–4 + decoder',TEAL);box(a,10,4.45,2.0,.7,'RGB prediction Ŷ','1×1 conv + sigmoid','#fbe5e5')
 for x,y in [((1.8,4.8),(2.25,4.8)),((4.1,4.8),(4.7,4.8)),((6.55,4.8),(7.2,4.8)),((9.2,4.8),(10,4.8))]:ar(a,(x,y))
 box(a,.55,1.65,1.65,.7,'RGB copy','resize + normalize',BLUE);box(a,2.9,1.65,2.25,.7,'Frozen SegFormer-B0','ADE20K logits',PURPLE);box(a,5.85,1.65,1.75,.7,'Softmax maps','class probabilities',PURPLE);box(a,8.25,1.65,2.0,.7,'Prior projection','1×1 conv → 16 ch',PURPLE)
 for x,y in [((2.2,2),(2.9,2)),((5.15,2),(5.85,2)),((7.6,2),(8.25,2))]:ar(a,(x,y),'#907cb0')
 ar(a,((1.05,4.45),(1.05,3.4)),'#907cb0');ar(a,((1.05,3.4),(.35,3.4)),'#907cb0');ar(a,((.35,3.4),(.35,2)),'#907cb0');ar(a,((9.25,2.35),(9.25,3.15)),'#907cb0');ar(a,((9.25,3.15),(5.6,3.15)),'#907cb0');ar(a,((5.6,3.15),(5.6,4.45)),'#907cb0')
 a.text(5.6,3.34,'semantic feature fusion at encoder stage 1',ha='center',fontsize=8.5,color='#715b8e',weight='bold');box(a,.55,.55,2.2,.58,'Preferences P + expert E','joint condition c',GOLD);ar(a,((2.75,.84),(3.5,.84)),GOLD);a.text(3.6,.7,'same M3 FiLM path through U-Net',fontsize=9,color='#89621d')
 f.savefig(OUT/'architecture_m4.png',dpi=200,bbox_inches='tight',facecolor='white');plt.close(f)
def m71():
 f,a=start('M7.1  /  SegFormer encoder + detail skips','SegFormer supplies coarse semantic features; two image-only convolutional paths restore high-resolution detail.')
 box(a,.35,4.45,1.55,.7,'RGB image X','256 × 256',BLUE);box(a,2.45,4.45,2.1,.7,'Frozen SegFormer-B0','features at H/4…H/32',PURPLE);box(a,5.25,4.45,2.0,.7,'Conditioned decoder','fuse stages + FiLM',TEAL);box(a,7.85,4.45,1.6,.7,'Decoder map','H/4 features',BLUE)
 for x,y in [((1.9,4.8),(2.45,4.8)),((4.55,4.8),(5.25,4.8)),((7.25,4.8),(7.85,4.8))]:ar(a,(x,y))
 box(a,.6,2.65,2.25,.65,'Half-resolution detail','avg-pool ×2 + DoubleConv',GOLD);box(a,.6,1.35,2.25,.65,'Full-resolution detail','DoubleConv on RGB',GOLD)
 ar(a,((.85,4.45),(.85,3.3)),GOLD);ar(a,((1.55,4.45),(1.55,2)) ,GOLD)
 box(a,4.05,2.65,2.05,.65,'Upsample to H/2','concat half detail',TEAL);box(a,6.85,2.65,2.05,.65,'Upsample to H','concat full detail',TEAL);box(a,9.75,2.65,2.45,.65,'RGB output Ŷ','refine + conv + sigmoid','#fbe5e5')
 ar(a,((8.65,4.45),(5.05,3.3)));ar(a,((2.85,2.98),(4.05,2.98)));ar(a,((6.1,2.98),(6.85,2.98)));ar(a,((8.9,2.98),(9.75,2.98)));ar(a,((2.85,1.68),(7.7,2.65)),GOLD)
 box(a,.55,.48,2.35,.58,'Preferences P + expert E','same conditions as M3',GOLD);ar(a,((2.9,.77),(3.6,.77)),GOLD);a.text(3.7,.63,'FiLM in decoder only · detail branches are unconditioned',fontsize=9,color=INK)
 f.savefig(OUT/'architecture_m7_1.png',dpi=200,bbox_inches='tight',facecolor='white');plt.close(f)
def main():
 OUT.mkdir(parents=True,exist_ok=True);m4();m71();print('wrote M4 and M7.1 diagrams to',OUT)
if __name__=='__main__':main()
