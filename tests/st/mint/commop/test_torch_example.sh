#!/bin/bash
# ============================================================================

#python test_comm_op_performance.py --case init_process_group --platform torch --begin 160 --dtype fp16 --worker_num 8 --local_worker_num 8 --profling False --iters 1 --master_port 12224  --join True
#python test_comm_op_performance.py --case destroy_process_group --platform torch --begin 160 --dtype fp16 --worker_num 8 --local_worker_num 8 --profling False --iters 1 --master_port 12224  --join True
python test_comm_op_performance.py --case get_rank --platform torch --begin 160 --dtype fp16 --worker_num 8 --local_worker_num 8 --profling False --iters 1000 --master_port 12224  --join True
python test_comm_op_performance.py --case get_world_size --platform torch --begin 160 --dtype fp16 --worker_num 8 --local_worker_num 8 --profling False --iters 1000 --master_port 12224  --join True
python test_comm_op_performance.py --case new_group --platform torch --begin 160 --dtype fp16 --worker_num 8 --local_worker_num 8 --profling False --iters 1 --master_port 12224  --join True
python test_comm_op_performance.py --case get_backend --platform torch --begin 160 --dtype fp16 --worker_num 8 --local_worker_num 8 --profling False --iters 1000 --master_port 12224  --join True
python test_comm_op_performance.py --case get_global_rank --platform torch --begin 160 --dtype fp16 --worker_num 8 --local_worker_num 8 --profling False --iters 1000 --master_port 12224  --join True
python test_comm_op_performance.py --case get_process_group_ranks --platform torch --begin 160 --dtype fp16 --worker_num 8 --local_worker_num 8 --profling False --iters 1000 --master_port 12224  --join True
python test_comm_op_performance.py --case get_group_rank --platform torch --begin 160 --dtype fp16 --worker_num 8 --local_worker_num 8 --profling False --iters 1000 --master_port 12224  --join True
python test_comm_op_performance.py --case all_reduce --platform torch --begin 160 --dtype fp16 --worker_num 8 --local_worker_num 8 --profling False --iters 1000 --master_port 12224  --join True
python test_comm_op_performance.py --case all_gather_into_tensor --platform torch --begin 160 --dtype fp16 --worker_num 8 --local_worker_num 8 --profling False --iters 1000 --master_port 12224  --join True
python test_comm_op_performance.py --case all_to_all --platform torch --begin 160 --dtype fp16 --worker_num 8 --local_worker_num 8 --profling False --iters 1000 --master_port 12224  --join True
python test_comm_op_performance.py --case all_to_all_single --platform torch --begin 160 --dtype fp16 --worker_num 8 --local_worker_num 8 --profling False --iters 1000 --master_port 12224  --join True
python test_comm_op_performance.py --case reduce_scatter_tensor --platform torch --begin 160 --dtype fp16 --worker_num 8 --local_worker_num 8 --profling False --iters 1000 --master_port 12224  --join True
python test_comm_op_performance.py --case isend --platform torch --begin 160 --dtype fp16 --worker_num 8 --local_worker_num 8 --profling False --iters 1000 --master_port 12224  --join True
python test_comm_op_performance.py --case irecv --platform torch --begin 160 --dtype fp16 --worker_num 8 --local_worker_num 8 --profling False --iters 1000 --master_port 12224  --join True
python test_comm_op_performance.py --case send --platform torch --begin 160 --dtype fp16 --worker_num 8 --local_worker_num 8 --profling False --iters 1000 --master_port 12224  --join True
python test_comm_op_performance.py --case recv --platform torch --begin 160 --dtype fp16 --worker_num 8 --local_worker_num 8 --profling False --iters 1000 --master_port 12224  --join True
python test_comm_op_performance.py --case barrier --platform torch --begin 160 --dtype fp16 --worker_num 8 --local_worker_num 8 --profling False --iters 1000 --master_port 12224  --join True
python test_comm_op_performance.py --case reduce --platform torch --begin 160 --dtype fp16 --worker_num 8 --local_worker_num 8 --profling False --iters 1000 --master_port 12224  --join True
python test_comm_op_performance.py --case P2POp --platform torch --begin 160 --dtype fp16 --worker_num 8 --local_worker_num 8 --profling False --iters 1000 --master_port 12224  --join True
python test_comm_op_performance.py --case batch_isend_irecv --platform torch --begin 160 --dtype fp16 --worker_num 8 --local_worker_num 8 --profling False --iters 1000 --master_port 12224  --join True
python test_comm_op_performance.py --case gather --platform torch --begin 160 --dtype fp16 --worker_num 8 --local_worker_num 8 --profling False --iters 1000 --master_port 12224  --join True
python test_comm_op_performance.py --case scatter --platform torch --begin 160 --dtype fp16 --worker_num 8 --local_worker_num 8 --profling False --iters 1000 --master_port 12224  --join True
python test_comm_op_performance.py --case all_gather --platform torch --begin 160 --dtype fp16 --worker_num 8 --local_worker_num 8 --profling False --iters 1000 --master_port 12224  --join True
python test_comm_op_performance.py --case reduce_scatter --platform torch --begin 160 --dtype fp16 --worker_num 8 --local_worker_num 8 --profling False --iters 1000 --master_port 12224  --join True
python test_comm_op_performance.py --case all_gather_object --platform torch --begin 160 --dtype fp16 --worker_num 8 --local_worker_num 8 --profling False --iters 1000 --master_port 12224  --join True
python test_comm_op_performance.py --case broadcast_object_list --platform torch --begin 160 --dtype fp16 --worker_num 8 --local_worker_num 8 --profling False --iters 1000 --master_port 12224  --join True
python test_comm_op_performance.py --case gather_object --platform torch --begin 160 --dtype fp16 --worker_num 8 --local_worker_num 8 --profling False --iters 1000 --master_port 12224  --join True
python test_comm_op_performance.py --case scatter_object_list --platform torch --begin 160 --dtype fp16 --worker_num 8 --local_worker_num 8 --profling False --iters 1000 --master_port 12224  --join True
