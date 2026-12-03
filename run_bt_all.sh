set -x
# 1) 主设置：收盘价成交，topk=50，ndrop=5，所有模型和特征组、每个种子
python bt.py run --deal close --topk 50 --ndrop 5
# 2) 换成交价：次日开盘价和 VWAP（只跑价量基线 base）
python bt.py run --deal open --topk 50 --ndrop 5 --feat base
python bt.py run --deal vwap --topk 50 --ndrop 5 --feat base
# 3) 多种子集成预测
python bt.py ens
# 4) 敏感性：topk 取 30/50/100，ndrop 取 2/5/10，用集成预测
for k in 30 50 100; do for d in 2 5 10; do
  python bt.py run --src ens --feat base --topk $k --ndrop $d
done; done
# 5) 汇总：手续费 4 档 × 滑点 4 档、年度和季度、盈亏平衡成本
python bt.py summary
