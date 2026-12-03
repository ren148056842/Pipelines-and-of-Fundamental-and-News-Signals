M8="LightGBM,XGBoost,CatBoost,LSTM,GRU,ALSTM,Localformer,Transformer"
for m in csi300 csi500 csi1000; do
  python -u run_plugin.py --market $m --models $M8,GATs --feat base --seeds 0,1,2,3,4 --final > logs/p1_final_base_$m.log 2>&1
done
for m in csi300 csi500 csi1000; do
  python -u run_plugin.py --market $m --models $M8 --feat fac,news,fac_news --seeds 0,1,2 --final > logs/p1_final_plug_$m.log 2>&1
  python -u run_plugin.py --market $m --models GATs --feat fac --seeds 0,1,2 --final > logs/p1_final_plug_gats_$m.log 2>&1
done
