import pandas as pd, numpy as np
pd.set_option('display.width',250); pd.set_option('display.max_rows',500)
p=pd.read_csv('plugin_final.csv')
b=pd.read_csv('bench_final.csv',on_bad_lines='skip')
b['IC']=pd.to_numeric(b['IC'],errors='coerce'); b=b[b.IC.notna()].copy(); b['RankIC']=pd.to_numeric(b['RankIC'])
for c in ['IC','RankICIR']: b[c]=pd.to_numeric(b[c])
b=b.rename(columns={'RankIC_y1':'RankIC_2024','RankIC_y2':'RankIC_2025'})
b['feat']='base'
cols=['market','model','feat','seed','IC','RankIC','RankICIR','RankIC_2024','RankIC_2025']
allp=pd.concat([p[cols],b[cols]])
base=allp[allp.feat=='base']
g=base.groupby(['model','market']).agg(IC=('IC','mean'),RankIC=('RankIC','mean'),sd=('RankIC','std'),ICIR=('RankICIR','mean'),n=('seed','count')).reset_index()
t=g.pivot(index='model',columns='market',values='RankIC')[['csi300','csi500','csi1000']]
t['avg']=t.mean(1); print((t.sort_values('avg',ascending=False)*1).round(4))
print(g.pivot(index='model',columns='market',values='sd').round(4))
print(g.pivot(index='model',columns='market',values='n'))
g.to_csv('T_main_long.csv',index=False)
# ablation
M8=['LightGBM','XGBoost','CatBoost','LSTM','GRU','ALSTM','Transformer','Localformer','GATs']
pp=p[p.seed<3]
a=pp.groupby(['market','model','feat']).RankIC.agg(['mean','std']).reset_index()
bm=a[a.feat=='base'].set_index(['market','model'])['mean']
a['delta']=a.apply(lambda r:(r['mean']-bm[(r.market,r.model)])*1000,axis=1)
from scipy import stats
def tt(r):
    x=pp[(pp.market==r.market)&(pp.model==r.model)&(pp.feat==r.feat)].sort_values('seed').RankIC.values
    y=pp[(pp.market==r.market)&(pp.model==r.model)&(pp.feat=='base')].sort_values('seed').RankIC.values
    return stats.ttest_ind(x,y,equal_var=False).pvalue if r.feat!='base' else np.nan
a['p']=a.apply(tt,axis=1)
A=a[a.feat!='base'].pivot_table(index='model',columns=['market','feat'],values='delta')
print(A.round(1))
print(a[a.feat!='base'].groupby(['market','feat']).apply(lambda d: f"{(d.delta>0).sum()}/{len(d)} mean{d.delta.mean():.1f}"))
a.to_csv('T_ablation_long.csv',index=False)
# yearly ablation stability
