import pandas as pd, numpy as np
pd.set_option('display.width',250); pd.set_option('display.max_rows',500)
s=pd.read_csv('bt_summary.csv'); y=pd.read_csv('bt_yearly.csv')
MK=['csi300','csi500','csi1000']
m=s[(s.seed=='ens')&(s.deal=='close')&(s.topk==50)&(s.ndrop==5)&(s.feat=='base')]
for cost,imp in [('0/0',0),('5/15',0),('10/20',0),('5/15',10)]:
    d=m[(m.cost==cost)&(m.impact_bp==imp)]
    print('== ens close 50/5 cost',cost,'impact',imp)
    print(d.pivot(index='model',columns='market',values='ann_excess')[MK].assign(IR300=d.pivot(index='model',columns='market',values='IR')['csi300'],IR500=d.pivot(index='model',columns='market',values='IR')['csi500'],IR1000=d.pivot(index='model',columns='market',values='IR')['csi1000']).sort_values('csi1000',ascending=False).round(3))
d=m[(m.cost=='5/15')&(m.impact_bp==0)]
print(d.pivot(index='model',columns='market',values='MDD_excess')[MK].round(3))
print(d.pivot(index='model',columns='market',values='turnover')[MK].round(3))
print(d.pivot(index='model',columns='market',values='breakeven_bp')[MK].round(1))
# seed-level vs ens
sd=s[(s.seed!='ens')&(s.deal=='close')&(s.feat=='base')&(s.cost=='5/15')&(s.impact_bp==0)]
print('== seed-level mean/std ann_excess 5/15')
q=sd.groupby(['model','market']).ann_excess.agg(['mean','std','count']).unstack('market')
print(q.round(3))
