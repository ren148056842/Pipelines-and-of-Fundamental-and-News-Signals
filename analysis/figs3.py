import pandas as pd, numpy as np, matplotlib
matplotlib.use('Agg'); import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap, TwoSlopeNorm
plt.rcParams.update({'font.size':7.5,'axes.edgecolor':'#666666','xtick.color':'#666666','ytick.color':'#666666','font.family':'DejaVu Sans','pdf.fonttype':42})
DIV=LinearSegmentedColormap.from_list('div',['#c62f30','#f19595','#efefef','#84b9f3','#1757ac'])
OUT='figures/'
y=pd.read_csv('bt_yearly.csv'); e=y[(y.seed=='ens')&(y.topk==50)&(y.ndrop==5)&(y.feat=='base')&(y.year.str.contains('Q'))]
TOP=['TRA','MASTER','RegimeRankFormer','ALSTM','LSTM','GRU','KANGRU','Transformer','Localformer','XGBoost','LightGBM']
NAME={'RegimeRankFormer':'RRF'}
f,ax=plt.subplots(1,3,figsize=(7.4,3.0),gridspec_kw={'wspace':0.08})
norm=TwoSlopeNorm(vmin=-0.6,vcenter=0,vmax=0.6)
for j,(mk,mn) in enumerate([('csi300','CSI300'),('csi500','CSI500'),('csi1000','CSI1000')]):
    h=e[e.market==mk].pivot_table(index='model',columns='year',values='ann_excess_net').reindex(TOP)
    im=ax[j].imshow(h.values,cmap=DIV,norm=norm,aspect='auto')
    for a in range(h.shape[0]):
        for b in range(h.shape[1]): ax[j].text(b,a,f"{h.values[a,b]*100:.0f}",ha='center',va='center',fontsize=6,color='#191919')
    ax[j].set_xticks(range(h.shape[1])); ax[j].set_xticklabels([c[2:] for c in h.columns],rotation=90)
    ax[j].set_yticks(range(len(TOP))); ax[j].set_yticklabels([NAME.get(m,m) for m in TOP] if j==0 else [])
    ax[j].set_title(mn,fontsize=8.5,color='#191919')
    for s in ax[j].spines.values(): s.set_visible(False)
    ax[j].tick_params(length=0)
cb=f.colorbar(im,ax=ax,shrink=0.85,pad=0.02); cb.set_label('Net ann. excess return (%)'); cb.set_ticks([-0.6,-0.3,0,0.3,0.6]); cb.set_ticklabels(['-60','-30','0','30','60'])
f.savefig(OUT+'fig_quarterly.pdf',bbox_inches='tight'); f.savefig(OUT+'fig_quarterly.png',dpi=200,bbox_inches='tight')
