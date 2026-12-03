import pandas as pd, numpy as np
exec(open('an2.py').read().split('# 1.')[0])  # helpers, data
g=pd.read_csv('T_main_long.csv')
# add MASTER from diag
for mk in MK:
    k=keys(mk,'MASTER','base'); ric=[ic[c].mean() for c in k]; ir=[ic[c].mean()/ic[c].std() for c in k]
    g=pd.concat([g,pd.DataFrame([dict(model='MASTER',market=mk,IC=np.nan,RankIC=np.mean(ric),sd=np.std(ric,ddof=1),ICIR=np.mean(ir),n=len(k))])])
g.to_csv('T_main_long2.csv',index=False)
# NW: indistinguishable from best
indist={}
for mk in MK:
    r=g[g.market==mk].sort_values('RankIC',ascending=False); best=r.model.iloc[0]; sb=avg(keys(mk,best,'base'))
    indist[mk]={best}|{m for m in r.model.iloc[1:] if abs(nw_t(sb-avg(keys(mk,m,'base'))))<1.96}
    print(mk,best,sorted(indist[mk]))
NAME={'GATs':'GATs (fixed)','Nonstationary_Transformer':'Nonstationary'}
ORDER=['LightGBM','XGBoost','CatBoost','LSTM','GRU','ALSTM','KANGRU','Transformer','Localformer','GATs','TRA','MASTER','RegimeRankFormer',None,
 'Informer','Autoformer','Nonstationary_Transformer','TimesNet','DLinear','PatchTST','PITS','iTransformer','TimeMixer']
best={mk:g[g.market==mk].RankIC.max() for mk in MK}; bestir={mk:g[g.market==mk].ICIR.max() for mk in MK}
L=[]
for m in ORDER:
    if m is None: L.append('\\midrule'); continue
    row=[NAME.get(m,m)]
    for mk in MK:
        r=g[(g.model==m)&(g.market==mk)].iloc[0]
        icv='--' if np.isnan(r.IC) else f"{r.IC*100:.2f}"
        ric=f"{r.RankIC*100:.2f}"+(f"$\\pm${r.sd*100:.2f}" if not np.isnan(r.sd) else '')
        if np.isclose(r.RankIC,best[mk]): ric='\\textbf{'+ric+'}'
        elif m in indist[mk]: ric+='$^{\\dagger}$'
        ir=f"{r.ICIR:.2f}"; ir='\\textbf{'+ir+'}' if np.isclose(r.ICIR,bestir[mk]) else ir
        row+=[icv,ric,ir]
    L.append(' & '.join(row)+' \\\\')
open('tab_main.tex','w').write('\n'.join(L))
A=pd.read_csv('T_ablation_nw.csv'); L=[]
for m in ['LightGBM','XGBoost','CatBoost','LSTM','GRU','ALSTM','Transformer','Localformer','GATs']:
    row=[NAME.get(m,m)]
    for mk in MK:
        for f in ['fac','news','fac_news']:
            r=A[(A.model==m)&(A.market==mk)&(A.feat==f)]
            if len(r)==0: row.append('--'); continue
            r=r.iloc[0]; row.append(f"{r.dRankIC:+.1f}"+('$^{*}$' if abs(r.t_nw)>1.96 else ''))
    L.append(' & '.join(row)+' \\\\')
L.append('\\midrule')
for lab,fn in [('\\# improved',lambda x:(x.dRankIC>0).sum()),('\\# sig.\\ worse',lambda x:(x.t_nw<-1.96).sum())]:
    row=[lab]
    for mk in MK:
        for f in ['fac','news','fac_news']:
            x=A[(A.market==mk)&(A.feat==f)]; row.append(f"{fn(x)}/{len(x)}")
    L.append(' & '.join(row)+' \\\\')
open('tab_ablation.tex','w').write('\n'.join(L))
# size table
S=A.groupby(['market','feat'])[['size_base','size_feat','dRankIC','dSN']].mean()
print(S.round(3))
L=[]
for f,lab in [('fac','+fac'),('news','+news'),('fac_news','+both')]:
    row=[lab]
    for mk in MK:
        r=S.loc[(mk,f)]; row+=[f"{r.size_base:+.3f}",f"{r.size_feat:+.3f}"]
    L.append(' & '.join(row)+' \\\\')
open('tab_size.tex','w').write('\n'.join(L))
