import pandas as pd, numpy as np
pd.set_option('display.width',250); pd.set_option('display.max_rows',500)
s=pd.read_csv('bt_summary.csv'); y=pd.read_csv('bt_yearly.csv')
MK=['csi300','csi500','csi1000']
TOP=['LSTM','ALSTM','GRU','Localformer','Transformer','KANGRU','TRA','MASTER','RegimeRankFormer','XGBoost','LightGBM']
e=s[(s.seed=='ens')&(s.deal=='close')&(s.feat=='base')&(s.cost=='5/15')&(s.impact_bp==0)]
print('== sensitivity: mean ann_excess over TOP models (net 5/15)')
print(e[e.model.isin(TOP)].groupby(['market','topk','ndrop']).ann_excess.mean().unstack(['ndrop']).round(3))
print(e[e.model.isin(TOP)].groupby(['market','topk','ndrop']).turnover.mean().unstack(['ndrop']).round(3))
print('gross:')
eg=s[(s.seed=='ens')&(s.deal=='close')&(s.feat=='base')&(s.cost=='0/0')&(s.impact_bp==0)]
print(eg[eg.model.isin(TOP)].groupby(['market','topk','ndrop']).ann_excess.mean().unstack(['ndrop']).round(3))
print('best cell per model:')
print(e[e.model.isin(TOP)].loc[e[e.model.isin(TOP)].groupby(['market','model']).ann_excess.idxmax()][['market','model','topk','ndrop','ann_excess','IR']].round(3).to_string())
print('== deal price (seed mean, base, 50/5, 5/15)')
d=s[(s.seed!='ens')&(s.feat=='base')&(s.topk==50)&(s.cost=='5/15')&(s.impact_bp==0)]
print(d[d.model.isin(TOP)].groupby(['market','deal']).ann_excess.mean().unstack().round(3))
print(d[d.model.isin(TOP)].groupby(['model','market','deal']).ann_excess.mean().unstack(['market','deal']).round(3))
print('== feature sets backtest (seed s0-2 mean, close 50/5, 5/15)')
f=s[(s.seed.isin(['s0','s1','s2']))&(s.deal=='close')&(s.topk==50)&(s.cost=='5/15')&(s.impact_bp==0)]
M9=['LightGBM','XGBoost','CatBoost','LSTM','GRU','ALSTM','Transformer','Localformer','GATs']
ff=f[f.model.isin(M9)].groupby(['market','model','feat']).ann_excess.mean().unstack('feat')
for c in ['fac','news','fac_news']: ff['d_'+c]=ff[c]-ff['base']
print(ff.round(3))
print(ff.groupby('market')[['d_fac','d_news','d_fac_news']].agg(['mean',lambda x:(x>0).sum()]).round(3))
