import pandas as pd, numpy as np, matplotlib
matplotlib.use('Agg'); import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap, TwoSlopeNorm
plt.rcParams.update({'font.size':8,'axes.edgecolor':'#666666','axes.labelcolor':'#191919','xtick.color':'#666666','ytick.color':'#666666',
 'axes.spines.top':False,'axes.spines.right':False,'axes.grid':True,'grid.color':'#e6e6e6','grid.linewidth':0.6,'font.family':'DejaVu Sans','pdf.fonttype':42})
CAT=['#257de0','#f47230','#00b894','#f2a600']; MARK=['o','s','^','D']
DIV=LinearSegmentedColormap.from_list('div',['#c62f30','#f19595','#efefef','#84b9f3','#1757ac'])
OUT='figures/'
s=pd.read_csv('bt_summary.csv'); y=pd.read_csv('bt_yearly.csv'); p=pd.read_csv('plugin_final.csv')
MK=['csi300','csi500','csi1000']; MKN={'csi300':'CSI300','csi500':'CSI500','csi1000':'CSI1000'}
def save(f,n): f.savefig(OUT+n+'.pdf',bbox_inches='tight'); f.savefig(OUT+n+'.png',dpi=200,bbox_inches='tight'); plt.close(f)
# Fig cost: net ann excess vs cost level (impact 0), ens 50/5 close
models=['ALSTM','LSTM','TRA','MASTER']; costs=['0/0','5/15','10/20','20/30']
f,ax=plt.subplots(1,3,figsize=(7.2,2.4),sharey=True)
for j,mk in enumerate(MK):
    d=s[(s.seed=='ens')&(s.deal=='close')&(s.topk==50)&(s.ndrop==5)&(s.feat=='base')&(s.impact_bp==0)&(s.market==mk)]
    for i,m in enumerate(models):
        v=d[d.model==m].set_index('cost').ann_excess.reindex(costs)*100
        ax[j].plot(range(4),v.values,color=CAT[i],lw=2,marker=MARK[i],ms=5,label=m)
    ax[j].axhline(0,color='#666666',lw=0.8); ax[j].set_xticks(range(4)); ax[j].set_xticklabels(costs)
    ax[j].set_title(MKN[mk],color='#191919'); ax[j].set_xlabel('Cost, open/close (bp)')
ax[0].set_ylabel('Annualised excess return (%)'); ax[2].legend(frameon=False,loc='upper right')
save(f,'fig_cost')
# Fig slippage: impact 0..20 at 5/15
f,ax=plt.subplots(1,3,figsize=(7.2,2.4),sharey=True)
for j,mk in enumerate(MK):
    d=s[(s.seed=='ens')&(s.deal=='close')&(s.topk==50)&(s.ndrop==5)&(s.feat=='base')&(s.cost=='5/15')&(s.market==mk)]
    for i,m in enumerate(models):
        v=d[d.model==m].set_index('impact_bp').ann_excess.reindex([0,5,10,20])*100
        ax[j].plot([0,5,10,20],v.values,color=CAT[i],lw=2,marker=MARK[i],ms=5,label=m)
    ax[j].axhline(0,color='#666666',lw=0.8); ax[j].set_title(MKN[mk]); ax[j].set_xlabel('Extra slippage per side (bp)'); ax[j].set_xticks([0,5,10,20])
ax[0].set_ylabel('Annualised excess return (%)'); ax[2].legend(frameon=False,loc='upper right')
save(f,'fig_slippage')
# Fig sensitivity heatmap
TOP=['LSTM','ALSTM','GRU','Localformer','Transformer','KANGRU','TRA','MASTER','RegimeRankFormer','XGBoost','LightGBM']
e=s[(s.seed=='ens')&(s.deal=='close')&(s.feat=='base')&(s.cost=='5/15')&(s.impact_bp==0)&(s.model.isin(TOP))]
f,ax=plt.subplots(1,3,figsize=(7.6,2.3),gridspec_kw={'wspace':0.35})
norm=TwoSlopeNorm(vmin=-0.11,vcenter=0,vmax=0.11)
for j,mk in enumerate(MK):
    h=e[e.market==mk].groupby(['topk','ndrop']).ann_excess.mean().unstack()
    im=ax[j].imshow(h.values,cmap=DIV,norm=norm,aspect='auto'); ax[j].grid(False)
    ax[j].set_xticks(range(3)); ax[j].set_xticklabels(h.columns); ax[j].set_yticks(range(3)); ax[j].set_yticklabels(h.index)
    ax[j].set_xlabel('Dropout n'); ax[j].set_title(MKN[mk])
    for a in range(3):
        for b in range(3): ax[j].text(b,a,f"{h.values[a,b]*100:.1f}",ha='center',va='center',color='#191919',fontsize=7.5)
    for sp in ax[j].spines.values(): sp.set_visible(False)
ax[0].set_ylabel('TopK'); cb=f.colorbar(im,ax=ax,shrink=0.85); cb.set_label('Net ann. excess (%)'); cb.set_ticks([-0.1,-0.05,0,0.05,0.1]); cb.set_ticklabels(['-10','-5','0','5','10'])
save(f,'fig_sensitivity')
# Fig quarterly feature effect
M8=['LightGBM','XGBoost','CatBoost','LSTM','GRU','ALSTM','Transformer','Localformer']
fq=y[(y.seed.isin(['s0','s1','s2']))&(y.deal=='close')&(y.topk==50)&(y.model.isin(M8))&(y.year.str.contains('Q'))]
q=fq.groupby(['market','feat','year']).ann_excess_net.mean().unstack('feat'); q['d']=(q['fac_news']-q['base'])*100
qs=sorted(fq.year.unique()); x=np.arange(len(qs)); w=0.26
f,ax=plt.subplots(figsize=(7.2,2.5))
for i,mk in enumerate(MK):
    ax.bar(x+(i-1)*w,q.loc[mk].reindex(qs)['d'].values,w-0.02,color=CAT[i],label=MKN[mk])
ax.axhline(0,color='#666666',lw=0.8); ax.set_xticks(x); ax.set_xticklabels(qs); ax.set_ylabel('Δ net ann. excess (pp)\n(+fac+news − base)')
ax.legend(frameon=False,ncol=3,loc='lower center',bbox_to_anchor=(0.5,1.0)); ax.grid(axis='x',visible=False)
save(f,'fig_quarterly_featdiff')
# Fig ablation delta RankIC heatmap
a=pd.read_csv('T_ablation_long.csv'); a=a[a.feat!='base']
cols=[(m,fe) for m in MK for fe in ['fac','news','fac_news']]
H=a.pivot_table(index='model',columns=['market','feat'],values='delta').reindex(columns=pd.MultiIndex.from_tuples(cols))
H=H.reindex(['LightGBM','XGBoost','CatBoost','LSTM','GRU','ALSTM','Transformer','Localformer','GATs'])
f,ax=plt.subplots(figsize=(6.4,3.0))
im=ax.imshow(H.values,cmap=DIV,norm=TwoSlopeNorm(vmin=-26,vcenter=0,vmax=26),aspect='auto'); ax.grid(False)
for a_ in range(H.shape[0]):
    for b_ in range(H.shape[1]):
        v=H.values[a_,b_]; ax.text(b_,a_,'–' if np.isnan(v) else f"{v:.1f}",ha='center',va='center',fontsize=7,color='#191919')
ax.set_yticks(range(len(H))); ax.set_yticklabels(['GATs (fixed)' if m=='GATs' else m for m in H.index])
ax.set_xticks(range(9)); ax.set_xticklabels(['+fac','+news','+both']*3)
for k,mk in enumerate(MK): ax.text(1+3*k,-1.0,MKN[mk],ha='center',fontsize=8)
for k in [2.5,5.5]: ax.axvline(k,color='#ffffff',lw=2)
for sp in ax.spines.values(): sp.set_visible(False)
cb=f.colorbar(im,ax=ax,shrink=0.85); cb.set_label('Δ test RankIC (×10⁻³)')
save(f,'fig_ablation')
print('ok')
