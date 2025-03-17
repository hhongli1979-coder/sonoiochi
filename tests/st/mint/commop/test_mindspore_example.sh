#!/bin/bash
# ============================================================================

#python test_comm_op_performance.py --case init_process_group --platform mindspore --begin 160 --dtype fp16 --worker_num 8 --local_worker_num 8 --profling False --iters 1 --master_port 12224 --join True
#python test_comm_op_performance.py --case destroy_process_group --platform mindspore --begin 160 --dtype fp16 --worker_num 8 --local_worker_num 8 --profling False --iters 1 --master_port 12224 --join True
python test_comm_op_performance.py --case get_rank --platform mindspore --begin 160 --dtype fp16 --worker_num 8 --local_worker_num 8 --profling False --iters 1000 --master_port 12224 --join True
python test_comm_op_performance.py --case get_world_size --platform mindspore --begin 160 --dtype fp16 --worker_num 8 --local_worker_num 8 --profling False --iters 1000 --master_port 12224 --join True
python test_comm_op_performance.py --case new_group --platform mindspore --begin 160 --dtype fp16 --worker_num 8 --local_worker_num 8 --profling False --iters 1 --master_port 12224 --join True
python test_comm_op_performance.py --case get_backend --platform mindspore --begin 160 --dtype fp16 --worker_num 8 --local_worker_num 8 --profling False --iters 1000 --master_port 12224 --join True
python test_comm_op_performance.py --case get_global_rank --platform mindspore --begin 160 --dtype fp16 --worker_num 8 --local_worker_num 8 --profling False --iters 1000 --master_port 12224 --join True
python test_comm_op_performance.py --case get_process_group_ranks --platform mindspore --begin 160 --dtype fp16 --worker_num 8 --local_worker_num 8 --profling False --iters 1000 --master_port 12224 --join True
python test_comm_op_performance.py --case get_group_rank --platform mindspore --begin 160 --dtype fp16 --worker_num 8 --local_worker_num 8 --profling False --iters 1000 --master_port 12224 --join True
python test_comm_op_performance.py --case all_reduce --platform mindspore --begin 160 --dtype fp16 --worker_num 8 --local_worker_num 8 --profling False --iters 1000 --master_port 12224 --join True
python test_comm_op_performance.py --case all_gather_into_tensor --platform mindspore --begin 160 --dtype fp16 --worker_num 8 --local_worker_num 8 --profling False --iters 1000 --master_port 12224 --join True
python test_comm_op_performance.py --case all_to_all --platform mindspore --begin 160 --dtype fp16 --worker_num 8 --local_worker_num 8 --profling False --iters 1000 --master_port 12224 --join True
python test_comm_op_performance.py --case all_to_all_single --platform mindspore --begin 160 --dtype fp16 --worker_num 8 --local_worker_num 8 --profling False --iters 1000 --master_port 12224 --join True
python test_comm_op_performance.py --case reduce_scatter_tensor --platform mindspore --begin 160 --dtype fp16 --worker_num 8 --local_worker_num 8 --profling False --iters 1000 --master_port 12224 --join True
python test_comm_op_performance.py --case isend --platform mindspore --begin 160 --dtype fp16 --worker_num 8 --local_worker_num 8 --profling False --iters 1000 --master_port 12224 --join True
python test_comm_op_performance.py --case irecv --platform mindspore --begin 160 --dtype fp16 --worker_num 8 --local_worker_num 8 --profling False --iters 1000 --master_port 12224 --join True
python test_comm_op_performance.py --case send --platform mindspore --begin 160 --dtype fp16 --worker_num 8 --local_worker_num 8 --profling False --iters 1000 --master_port 12224 --join True
python test_comm_op_performance.py --case recv --platform mindspore --begin 160 --dtype fp16 --worker_num 8 --local_worker_num 8 --profling False --iters 1000 --master_port 12224 --join True
python test_comm_op_performance.py --case barrier --platform mindspore --begin 160 --dtype fp16 --worker_num 8 --local_worker_num 8 --profling False --iters 1000 --master_port 12224 --join True
python test_comm_op_performance.py --case broadcast --platform mindspore --begin 160 --dtype fp16 --worker_num 8 --local_worker_num 8 --profling False --iters 1000 --master_port 12224 --join True
python test_comm_op_performance.py --case reduce --platform mindspore --begin 160 --dtype fp16 --worker_num 8 --local_worker_num 8 --profling False --iters 1000 --master_port 12224 --join True
python test_comm_op_performance.py --case P2POp --platform mindspore --begin 160 --dtype fp16 --worker_num 8 --local_worker_num 8 --profling False --iters 1000 --master_port 12224 --join True
python test_comm_op_performance.py --case batch_isend_irecv --platform mindspore --begin 160 --dtype fp16 --worker_num 8 --local_worker_num 8 --profling False --iters 1000 --master_port 12224 --join True
python test_comm_op_performance.py --case gather --platform mindspore --begin 160 --dtype fp16 --worker_num 8 --local_worker_num 8 --profling False --iters 1000 --master_port 12224 --join True
python test_comm_op_performance.py --case scatter --platform mindspore --begin 160 --dtype fp16 --worker_num 8 --local_worker_num 8 --profling False --iters 1000 --master_port 12224 --join True
python test_comm_op_performance.py --case all_gather --platform mindspore --begin 160 --dtype fp16 --worker_num 8 --local_worker_num 8 --profling False --iters 1000 --master_port 12224 --join True
python test_comm_op_performance.py --case reduce_scatter --platform mindspore --begin 160 --dtype fp16 --worker_num 8 --local_worker_num 8 --profling False --iters 1000 --master_port 12224 --join True
python test_comm_op_performance.py --case all_gather_object --platform mindspore --begin 160 --dtype fp16 --worker_num 8 --local_worker_num 8 --profling False --iters 1000 --master_port 12224 --join True
python test_comm_op_performance.py --case broadcast_object_list --platform mindspore --begin 160 --dtype fp16 --worker_num 8 --local_worker_num 8 --profling False --iters 1000 --master_port 12224 --join True
python test_comm_op_performance.py --case gather_object --platform mindspore --begin 160 --dtype fp16 --worker_num 8 --local_worker_num 8 --profling False --iters 1000 --master_port 12224 --join True
python test_comm_op_performance.py --case scatter_object_list --platform mindspore --begin 160 --dtype fp16 --worker_num 8 --local_worker_num 8 --profling False --iters 1000 --master_port 12224 --join True
