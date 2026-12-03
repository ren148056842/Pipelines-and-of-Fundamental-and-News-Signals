import pandas as pd, numpy as np
pd.set_option('display.width',250); pd.set_option('display.max_rows',300)
D='results_p1/diag/'
d=pd.read_csv(D+'diag_expo.csv'); ic=pd.read_pickle(D+'daily_ic.pkl'); icsn=pd.read_pickle(D+'daily_ic_sn.pkl'); sz=pd.read_pickle(D+'daily_size.pkl')
MK=['csi300','csi500','csi1000']
def nw_t(x,L=5):
    x=np.asarray(x.dropna()); n=len(x); m=x.mean(); e=x-m
    v=e@e/n
    for l in range(1,L+1): v+=2*(1-l/(L+1))*(e[l:]@e[:-l])/n
    return m/np.sqrt(v/n)
def avg(keys,src=ic): return src[keys].mean(axis=1)
def keys(mk,m,f,seeds=None):
    k=[c for c in ic.columns if c.startswith(f'{mk}|{m}|{f}|')]
    if seeds: k=[c for c in k if c.split('|')[3] in seeds]
    return k
# 1. MASTER and main stats with NW t of seed-averaged daily IC
rows=[]
for mk in MK:
    for m in sorted(d[d.market==mk].model.unique()):
        k=keys(mk,m,'base'); s=avg(k); ssn=avg(k,icsn)
        rows.append(dict(market=mk,model=m,n=len(k),RankIC=s.mean(),t_nw=nw_t(s),RankIC_SN=ssn.mean(),size=avg(k,sz).mean(),
          IC_seedstd=d[d.key.isin(k)].RankIC.std()))
R=pd.DataFrame(rows); R.to_csv('T_main_nw.csv',index=False)
print(R.pivot(index='model',columns='market',values='t_nw')[MK].round(1))
print(R[R.model=='MASTER'])
# 2. pairwise: best model vs others NW on daily IC diff
for mk in MK:
    r=R[R.market==mk].sort_values('RankIC',ascending=False); best=r.model.iloc[0]; sb=avg(keys(mk,best,'base'))
    out=[]
    for m in r.model.iloc[1:]:
        dd=sb-avg(keys(mk,m,'base')); out.append((m,round(dd.mean()*100,2),round(nw_t(dd),2)))
    print(mk,'best',best, [o for o in out if abs(o[2])<1.96])
# 3. ablation NW (seeds s0-s2 averaged daily)
ab=[]
for mk in MK:
    for m in ['LightGBM','XGBoost','CatBoost','LSTM','GRU','ALSTM','Transformer','Localformer','GATs']:
        b=avg(keys(mk,m,'base',['s0','s1','s2']))
        for f in ['fac','news','fac_news']:
            k=keys(mk,m,f,['s0','s1','s2'])
            if not k: continue
            x=avg(k); dd=x-b; dsn=avg(k,icsn)-avg(keys(mk,m,'base',['s0','s1','s2']),icsn)
            ab.append(dict(market=mk,model=m,feat=f,dRankIC=dd.mean()*1000,t_nw=nw_t(dd),dSN=dsn.mean()*1000,
                 size_base=avg(keys(mk,m,'base',['s0','s1','s2']),sz).mean(),size_feat=avg(k,sz).mean()))
A=pd.DataFrame(ab); A.to_csv('T_ablation_nw.csv',index=False)
print(A.pivot_table(index='model',columns=['market','feat'],values='t_nw').round(1))
print('sig neg/pos counts:'); print(A.groupby(['market','feat']).apply(lambda x: f"neg{(x.t_nw<-1.96).sum()} pos{(x.t_nw>1.96).sum()} of {len(x)}"))
print('size exposure by feat'); print(A.groupby(['market','feat'])[['size_base','size_feat']].mean().round(3))
