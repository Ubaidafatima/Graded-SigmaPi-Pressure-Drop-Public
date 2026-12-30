from pathlib import Path
import argparse
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.ticker import MultipleLocator, FormatStrFormatter

root=Path(__file__).resolve().parents[1]
parser=argparse.ArgumentParser(description='Reproduce the manuscript pressure-drop figure from result tables.')
parser.add_argument('--within', type=Path, default=root/'results/repeated_seeds/summary/NMSE_by_seed.csv')
parser.add_argument('--held', type=Path, default=root/'results/optimization_sensitivity/extended_NMSE_by_system.csv')
parser.add_argument('--out', type=Path, default=root/'reruns/figures/pressure_drop_transfer_figure', help='Output path stem (no extension).')
args=parser.parse_args()
within=pd.read_csv(args.within)
held=pd.read_csv(args.held)
assert len(within)==10 and within.seed.tolist()==list(range(42,52))
assert len(held)==5 and held.outer.nunique()==5
models=['Graded Sigma-Pi','Wrapped MLP','Ordinary MLP','Graded polynomial ridge']
names=['Graded $\\Sigma\\Pi$','Wrapped MLP','Ordinary MLP','Graded ridge']
colors=['#0072B2','#E69F00','#D55E00','#009E73']
markers=['o','s','^','D']
plt.rcParams.update({'font.family':'DejaVu Sans','font.size':8.3,'axes.labelsize':8.7,
                     'axes.titlesize':9.2,'axes.spines.top':False,'axes.spines.right':False,
                     'axes.spines.left':False,'pdf.fonttype':42,'ps.fonttype':42,
                     'axes.edgecolor':'#66727D','xtick.color':'#374151','ytick.color':'#374151'})
fig=plt.figure(figsize=(6.4,5.7),facecolor='white')
gs=fig.add_gridspec(2,1,height_ratios=[1,1.55],hspace=.57,left=.30,right=.965,top=.94,bottom=.18)
ax=fig.add_subplot(gs[0])
for k,(m,c,mk) in enumerate(zip(models,colors,markers)):
    x=within[m].to_numpy()
    y=np.arange(len(x))
    # Stable offsets reflect only visual separation, not an additional variable.
    offsets=np.array([0,.11,-.11,.22,-.22,.055,-.055,.165,-.165,0])
    yy=k+offsets
    ax.scatter(x,yy,s=28,marker=mk,c=c,alpha=.82,edgecolor='white',linewidth=.35,zorder=3)
    ax.scatter([x.mean()],[k+.35],s=48,marker='D',facecolors='white',edgecolors='#20242A',linewidth=1.4,zorder=5)
ax.set_yticks(np.arange(4),names)
ax.set_ylim(3.62,-.55)
ax.set_xlim(0,.041)
ax.set_title('(a) Within-system: 2,000-iteration cap, 2 starts',loc='left',fontweight='semibold',pad=8)
ax.set_xlabel('Test NMSE (lower is better)')
ax.xaxis.set_major_locator(MultipleLocator(.01))
ax.xaxis.set_major_formatter(FormatStrFormatter('%.2f'))
ax.grid(axis='x',color='#D8DEE4',linewidth=.65)
ax.tick_params(axis='y',length=0,pad=5)
ax.set_axisbelow(True)
ax2=fig.add_subplot(gs[1])
systems=['0.5% surfactant','25% CaBr$_2$ +\n0.004% surfactant','30% glycerin','75% CaBr$_2$ +\n0.02% surfactant','Water']
# CSV retains source system order.
assert held.outer.str.contains('Glycerin').tolist()==[False,False,True,False,False]
for j in range(5):
    if j%2==0: ax2.axhspan(j-.48,j+.48,color='#F2F5F8',zorder=0)
for k,(m,c,mk) in enumerate(zip(models,colors,markers)):
    ax2.scatter(held[m],np.arange(5)+(k-1.5)*.17,c=c,marker=mk,s=37,edgecolor='white',linewidth=.35,zorder=3)
ax2.set_yticks(np.arange(5),systems)
ax2.set_ylim(4.55,-.55)
ax2.set_xlim(0,.325)
ax2.xaxis.set_major_locator(MultipleLocator(.05))
ax2.xaxis.set_major_formatter(FormatStrFormatter('%.2f'))
ax2.set_title('(b) Unseen fluid systems: 4,000-iteration cap, 4 starts',loc='left',fontweight='semibold',pad=8)
ax2.set_xlabel('Held-out system NMSE (lower is better)')
ax2.grid(axis='x',color='#D8DEE4',linewidth=.65)
ax2.tick_params(axis='y',length=0,pad=5)
ax2.set_axisbelow(True)
y=2+(1-1.5)*.17
ax2.annotate(f"{held.loc[2,'Wrapped MLP']:.4f}",xy=(held.loc[2,'Wrapped MLP'],y),xytext=(-6,-12),textcoords='offset points',
             ha='right',va='center',fontsize=7.5,color='#905D00',arrowprops={'arrowstyle':'-','lw':.7,'color':'#905D00'})
handles=[Line2D([0],[0],marker=mk,color='none',markerfacecolor=c,markeredgecolor=c,
                markersize=5.5,label=n) for c,mk,n in zip(colors,markers,names)]
handles.append(Line2D([0],[0],marker='D',color='none',markerfacecolor='white',markeredgecolor='#20242A',
                      markersize=6,label='Mean (panel a)'))
fig.legend(handles=handles,loc='lower center',ncol=3,frameon=False,fontsize=7.4,
           columnspacing=1.4,handletextpad=.4, bbox_to_anchor=(.5,.012))
out=args.out
out.parent.mkdir(parents=True,exist_ok=True)
fig.savefig(out.with_suffix('.pdf'),facecolor='white')
fig.savefig(out.with_suffix('.png'),dpi=400,facecolor='white')
print('NMSE means, within:',within[models].mean().round(8).to_dict())
print('NMSE means, held out:',held[models].mean().round(8).to_dict())
