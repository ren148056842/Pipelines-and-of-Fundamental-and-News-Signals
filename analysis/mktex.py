import pandas as pd, numpy as np
g=pd.read_csv('T_main_long.csv'); MK=['csi300','csi500','csi1000']
NAME={'GATs':'GATs (fixed)','Nonstationary_Transformer':'Nonstationary'}
ORDER=['LightGBM','XGBoost','CatBoost','LSTM','GRU','ALSTM','KANGRU','Transformer','Localformer','GATs','TRA','MASTER','RegimeRankFormer',None,
 'Informer','Autoformer','Nonstationary_Transformer','TimesNet','DLinear','PatchTST','PITS','iTransformer','TimeMixer']
best={mk:g[g.market==mk].RankIC.max() for mk in MK}; bestir={mk:g[g.market==mk].ICIR.max() for mk in MK}
L=[]
for m in ORDER:
    if m is None: L.append('\\midrule'); continue
    row=[NAME.get(m,m)]
    for mk in MK:
        r=g[(g.model==m)&(g.market==mk)]
        if len(r)==0: row+=['\\tbd','\\tbd','\\tbd']; continue
        r=r.iloc[0]; ic=f"{r.IC*100:.2f}"; ric=f"{r.RankIC*100:.2f}"
        if not np.isnan(r.sd): ric+=f"$\\pm${r.sd*100:.2f}"
        if np.isclose(r.RankIC,best[mk]): ric='\\textbf{'+ric+'}'
        ir=f"{r.ICIR:.2f}"; ir='\\textbf{'+ir+'}' if np.isclose(r.ICIR,bestir[mk]) else ir
        row+=[ic,ric,ir]
    L.append(' & '.join(row)+' \\\\')
open('tab_main.tex','w').write('\n'.join(L))
a=pd.read_csv('T_ablation_long.csv'); a=a[a.feat!='base']
L=[]
for m in ['LightGBM','XGBoost','CatBoost','LSTM','GRU','ALSTM','Transformer','Localformer','GATs']:
    row=[NAME.get(m,m)]
    for mk in MK:
        for fe in ['fac','news','fac_news']:
            r=a[(a.model==m)&(a.market==mk)&(a.feat==fe)]
            if len(r)==0: row.append('--'); continue
            r=r.iloc[0]; v=f"{r.delta:+.1f}"+('$^{*}$' if r.p<0.05 else '')
            row.append(v)
    L.append(' & '.join(row)+' \\\\')
L.append('\\midrule'); row=['\\# improved']
for mk in MK:
    for fe in ['fac','news','fac_news']:
        d=a[(a.market==mk)&(a.feat==fe)]; row.append(f"{(d.delta>0).sum()}/{len(d)}")
L.append(' & '.join(row)+' \\\\')
open('tab_ablation.tex','w').write('\n'.join(L))
s=pd.read_csv('bt_summary.csv')
d=s[(s.seed=='ens')&(s.deal=='close')&(s.topk==50)&(s.ndrop==5)&(s.feat=='base')&(s.cost=='5/15')&(s.impact_bp==0)]
L=[]
for m in ORDER:
    if m is None: L.append('\\midrule'); continue
    row=[NAME.get(m,m)]
    for mk in MK:
        r=d[(d.model==m)&(d.market==mk)].iloc[0]
        row+=[f"{r.ann_excess*100:.1f}",f"{r.IR:.2f}",f"{r.MDD_excess*100:.1f}",f"{r.breakeven_bp:.0f}"]
    L.append(' & '.join(row)+' \\\\')
open('tab_bt.tex','w').write('\n'.join(L))
