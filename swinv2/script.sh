#  单卡训练
python train.py --config=CONFIG_PATH --use_parallel=False --device_num=1
#   分布式微调
python train.py --config=CONFIG_PATH --use_parallel=True --device_num=16

# 单卡评估
python eval.py --config=CONFIG_PATH --use_parallel=False --device_num=1