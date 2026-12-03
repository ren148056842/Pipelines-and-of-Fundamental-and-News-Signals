import pandas as pd, numpy as np, matplotlib
matplotlib.use('Agg'); import matplotlib.pyplot as plt
exec(open('figs.py').read().split("s=pd.read_csv")[0])
g=pd.read_csv('T_main_long2.csv'); tr=pd.read_csv('diag_expo.csv'); tr=tr[tr.feat=='base'].groupby(['market','model']).RankIC.mean().rename('trunc').reset_index()
OUT='figures/'
def save(f,n): f.savefig(OUT+n+'.pdf',bbox_inches='tight'); f.savefig(OUT+n+'.png',dpi=200,bbox_inches='tight'); plt.close(f)
MKN={'csi300':'CSI300','csi500':'CSI500','csi1000':'CSI1000'}
NAME={'GATs':'GATs','Nonstationary_Transformer':'Nonstationary','RegimeRankFormer':'RRF'}
f,ax=plt.subplots(1,3,figsize=(7.4,3.6),gridspec_kw={'wspace':0.9})
for j,mk in enumerate(['csi300','csi500','csi1000']):
    x=g[g.market==mk][['model','RankIC']].merge(tr[tr.market==mk],on='model')
    x['r0']=x.RankIC.rank(ascending=False); x['r1']=x.trunc.rank(ascending=False)
    for _,r in x.iterrows():
        big=abs(r.r0-r.r1)>=6
        c='#257de0' if r.r1<r.r0 else '#f47230'
        ax[j].plot([0,1],[r.r0,r.r1],color=c if big else '#c8c8c8',lw=1.8 if big else 1,marker='o',ms=3,zorder=3 if big else 2)
        ax[j].text(-0.05,r.r0,NAME.get(r.model,r.model),ha='right',va='center',fontsize=6,color='#191919' if big else '#666666')
        if big: ax[j].text(1.05,r.r1,NAME.get(r.model,r.model),ha='left',va='center',fontsize=6,color='#191919')
    ax[j].set_ylim(len(x)+0.5,0.5); ax[j].set_xlim(-0.1,1.1); ax[j].set_xticks([0,1]); ax[j].set_xticklabels(['Full','Truncated'])
    ax[j].set_yticks([]); ax[j].grid(False); ax[j].spines['left'].set_visible(False)
    from scipy.stats import spearmanr
    ax[j].set_title(f"{MKN[mk]}  (ρ = {spearmanr(x.r0,x.r1)[0]:.2f})")
save(f,'fig_rankshift')
# size scatter
A=pd.read_csv('T_ablation_nw.csv'); A['dsize']=A.size_feat-A.size_base
y=pd.read_csv('bt_yearly.csv'); y=y[(y.seed.isin(['s0','s1','s2']))&(y.deal=='close')&(y.topk==50)]
q=y.groupby(['market','model','feat','year']).ann_excess_net.mean().unstack('feat')
rows=[]
for fe in ['fac','news','fac_news']:
    dq=(q[fe]-q['base']).rename('dret').reset_index(); dq['feat']=fe; rows.append(dq)
Q=pd.concat(rows).merge(A[['market','model','feat','dsize']],on=['market','model','feat']).dropna()
f,ax=plt.subplots(1,2,figsize=(7.0,2.7),sharey=False)
for j,yr in enumerate(['2024Q1','2024Q3']):
    x=Q[Q.year==yr]
    for i,mk in enumerate(['csi300','csi500','csi1000']):
        z=x[x.market==mk]; ax[j].scatter(z.dsize,z.dret*100,s=22,color=CAT[i],marker=MARK[i],edgecolor='white',linewidth=0.8,label=MKN[mk],zorder=3)
    b=np.polyfit(x.dsize,x.dret*100,1); xs=np.linspace(x.dsize.min(),x.dsize.max(),10); ax[j].plot(xs,np.polyval(b,xs),color='#666666',lw=1.2,ls='--')
    ax[j].axhline(0,color='#999999',lw=0.7); ax[j].axvline(0,color='#999999',lw=0.7)
    ax[j].set_title(f"{yr}  (corr = {x.dsize.corr(x.dret):.2f})"); ax[j].set_xlabel('Δ size exposure (feature set − base)')
ax[0].set_ylabel('Δ net ann. excess return (pp)'); ax[1].legend(frameon=False,fontsize=7,loc='upper right')
save(f,'fig_size')
print('ok')
