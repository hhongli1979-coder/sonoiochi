# run bert distribute pretrain

## description
The number of D chips can be automatically allocated based on the device_num set in hccl config file, You don not need to specify that.


## how to use
in `model_zoo/bert/` dir:
```
python ./scripts/run_distribute_pretrain_python_script/run_distribute_pretrain.py --epoch_size 8 --data_dir /data/small_512/ --schema_dir "" --hccl_config_dir /model_zone/bert/hccl_2p_56_x.x.x.x.json
```


output:

```
hccl_config_dir: /model_zone/bert/hccl_2p_56_x.x.x.x.json
the number of logical core: 192
avg_core_per_rank: 96
rank_size: 2

start training for rank 0, device 5:
rank_id: 0
device_id: 5
core nums: 0-95
epoch_size: 8
data_dir: /data/small_512/
schema_dir:
log file dir: ./LOG5/log.txt

start training for rank 1, device 6:
rank_id: 1
device_id: 6
core nums: 96-191
epoch_size: 8
data_dir: /data/small_512/
schema_dir:
log file dir: ./LOG6/log.txt
```

## Note

Note that `hccl_2p_56_x.x.x.x.json` can use [hccl_tools.py](https://gitee.com/mindspore/mindspore/tree/master/model_zoo/utils/hccl_tools) generate.
