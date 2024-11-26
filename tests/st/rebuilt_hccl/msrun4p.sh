#export SIMULATE_RECOVERY=1
export MS_ENABLE_RECOVERY=2
#export MS_RECOVERY_PATH=./recovery/

msrun --worker_num=2 --local_worker_num=2 --master_addr=127.0.0.1  \
        --master_port=10970 --join=True --log_dir=./logs  \
        python rebuild_hccl_with_mindio.py
