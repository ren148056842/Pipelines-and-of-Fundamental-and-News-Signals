while pgrep -f "queue_plugin.sh" > /dev/null; do sleep 120; done
for m in csi300 csi500 csi1000; do
  for s in 0 1 2 3 4; do
    FINAL=1 SEED=$s python -u run_bench_valid.py TRA $m "workflow_config_tra_Alpha158.yaml" >> logs/p1_final_bench_$m.log 2>&1
    [ -f results/preds/${m}_master_s${s}_test.pkl ] || python -u train.py --market $m --model master --final --seed $s > logs/p1_final_master_${m}_s$s.log 2>&1
  done
  for s in 0 1 2; do
    for md in KANGRU DLinear PatchTST PITS iTransformer Autoformer TimesNet TimeMixer Nonstationary_Transformer; do
      FINAL=1 SEED=$s python -u run_bench_valid.py $md $m >> logs/p1_final_bench_$m.log 2>&1
    done
    FINAL=1 SEED=$s python -u run_bench_valid.py RegimeRankFormer $m "workflow_config_rrf_alpha158_p1.yaml" >> logs/p1_final_bench_$m.log 2>&1
  done
  FINAL=1 SEED=0 python -u run_bench_valid.py Informer $m >> logs/p1_final_bench_$m.log 2>&1
done
