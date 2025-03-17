op_list=("all_gather_into_tensor" "all_reduce" "all_to_all_single_with_output_shape" "all_to_all_with_output_shape" "barrier" "batch_isend_irecv" "broadcast" "gather_into_tensor" "irecv" "isend" "recv" "send" "reduce" "reduce_scatter_tensor" "scatter_tensor")

# op_list=("all_to_all_single_with_output_shape")

for op in "${op_list[@]}"
do
    echo "run op test: ${op}"
    python test_comm_op_performance.py --case ${op} --platform mindspore --begin 132 --dtype fp16 --worker_num 8 --local_worker_num 8 --profling False --iters 1000 --join True
done