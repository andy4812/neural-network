import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
d=pd.read_csv('data.csv')
m='gaussian_ensemble_m3'
a=d[d.method==m]
assert list(a.horizon)==list(range(1,97))
b=a[a.horizon==24].iloc[0]
plt.rcParams.update({'font.size':9,'axes.spines.top':False,'axes.spines.right':False,'pdf.fonttype':42})
f,(ax,g)=plt.subplots(1,2,figsize=(8.35,2.8),gridspec_kw={'width_ratios':[1.6,1]},layout='constrained')
navy='#162f49';blue='#166b96';red='#b63617';light='#cde5f3'
ax.fill_between(a.horizon.to_numpy(),a.q05.to_numpy(),a.q95.to_numpy(),color=light)
ax.plot(a.horizon,a.q50,color=blue,ls='--',lw=1.4)
ax.plot(a.horizon,a.y_true,color=navy,lw=1.1)
ax.axvline(24,ls=':',color=red,lw=1)
ax.scatter(24,b.y_true,c=red,zorder=4,s=22)
ax.set(xlabel='Forecast lead (hours)',ylabel='Oil temperature (OT)',xticks=[1,24,48,72,96],xlim=(1,96))
ax.set_title('A   Ensemble forecast',loc='left',weight='bold',fontsize=10)
ax.legend([Line2D([],[],color=navy),Line2D([],[],color=blue,ls='--'),Patch(color=light)],['Observed','Median','90% interval'],ncol=3,loc='upper center',bbox_to_anchor=(.5,-.24),frameon=False,fontsize=8)
g.set_title('B   At 24 hours',loc='left',weight='bold',fontsize=10)
g.axvline(b.y_true,ls='--',color=red,lw=1.3)
for j,method in enumerate([m,'gaussian_single','quantile']):
 r=d[(d.horizon==24)&(d.method==method)].iloc[0]
 g.plot([r.q05,r.q95],[j,j],color=blue,lw=2,marker='|',ms=9)
 g.scatter(r.q50,j,color=navy,s=23,zorder=3)
 for x in [r.q05,r.q95]:g.text(x,j+.17,f'{x:.2f}',ha='center',fontsize=8)
g.set(yticks=[0,1,2],yticklabels=['Ensemble','Single Gaussian','Quantile'],xlim=(1,12.5),ylim=(-.5,2.65),xlabel='Oil temperature (OT)')
g.text(.5,-.29,'Dashed line: observed 1.90',ha='center',color=red,transform=g.transAxes,fontsize=8)
f.savefig('case24.pdf')
