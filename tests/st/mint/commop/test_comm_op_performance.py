import ast
import os
import re
import shutil
import numpy as np
from argparse import REMAINDER, ArgumentParser
from common import TYPES_LIST
import subprocess
import time

def get_args():
    """
    Parses and retrieves command-line arguments.

    """
    parser = ArgumentParser()
    parser.add_argument(
        "--case", type=str,
        help="Collection communication performance test case name."
    )
    parser.add_argument(
        "--begin", default="1M", type=str,
        help="Starting value for test data size. with a default value of 1M."
    )
    parser.add_argument(
        "--end", default=None, type=str,
        help="Ending value for test data size. with a default of begin value. "
        "if the starting value of the test data size is 1M, the end value is 4M, "
        "and the data increment multiplication factor is 2. Then each iteration will "
        "take data with sizes of 1M, 2M, and 4M for testing."
    )
    parser.add_argument(
        "--warmup", type=int, default=1,
        help="the warmup iters of communication, an integer variable, "
        "with a default value of 1. Number of preheating iterations, "
        "this parameter does not participate in performance statistics"
    )
    parser.add_argument(
        "--iters", type=int, default=20,
        help="the iters of communication, an integer variable, "
        "with a default value of 20."
    )
    parser.add_argument(
        "--dtype", default="fp32", type=str,
        help="Data types supported by HCCL execution command, "
        "like int8、int16、int32、int64、fp16、fp32、bfp16. "
        "the default value is fp32."
    )
    parser.add_argument(
        "--op", default="sum", type=str,
        help="Specifies an operation used for element-wise reductions, like sum, prod, max, and min. "
        "the default value is sum."
    )
    parser.add_argument(
        "--platform", default="mindspore", type=str,
        help="Specifies the platform for test, support mindspore and torch. "
        "the default value is mindspore."
    )
    parser.add_argument(
        "--check", default=True,
        type=ast.literal_eval,
        choices=[True, False],
        help="Whether to enable correctness verification of collective communication operation results."
    )
    parser.add_argument(
        "--profling", default=False,
        type=ast.literal_eval,
        choices=[True, False],
        help="Whether to enable profling to collective communication operation performance."
    )
    parser.add_argument(
        "--worker_num", type=int, default=8,
        help="the total number of nodes participating in the training, an integer variable, "
        "with a default value of 8."
    )
    parser.add_argument(
        "--local_worker_num",
        type=int, default=8,
        help="the number of nodes participating in local training, an integer variable, "
        "with a default value of 8."
    )
    parser.add_argument(
        "--master_addr",
        default="127.0.0.1", type=str,
        help="specifies the IP address or the host name of the scheduler and its data type is string."
        " Allowed values: valid IP addresses or valid host name."
    )
    parser.add_argument(
        "--master_port", default=12244, type=int,
        help="specifies the port number of the scheduler, and its data type is integer."
        " Allowed values: port numbers within the range of 1024 to 65535 that are not "
        "already in use."
    )
    parser.add_argument(
        "--log_dir", default="", type=str,
        help="specifies the log output file path."
    )
    parser.add_argument(
        "--join",
        default=False,
        type=ast.literal_eval,
        choices=[True, False],
        help="specifies whether msrun should join spawned processes and return distributed job results."
             "If set to True, msrun will check process status and parse the log files."
    )
    parser.add_argument(
        "--cluster_time_out",
        default=600,
        type=int,
        help="specifies time out window of cluster building procedure in second. "
             "If only scheduler is launched, or spawned worker number is not enough, "
             "other processes will wait for 'cluster_time_out' seconds and then exit. "
             "If this value is negative, other processes will wait infinitely."
    )
    return parser.parse_args()

SIZES_LIST = [r'[1-9][0-9]*(\.)?[0-9]*k|0\.[0-9]*k',
              r'[1-9][0-9]*(\.)?[0-9]*kB|0\.[0-9]*kB',
              r'[1-9][0-9]*(\.)?[0-9]*M|0\.[0-9]*M',
              r'[1-9][0-9]*(\.)?[0-9]*MB|0\.[0-9]*MB',
              r'[1-9][0-9]*(\.)?[0-9]*G|0\.[0-9]*G',
              r'[1-9][0-9]*(\.)?[0-9]*GB|0\.[0-9]*GB'
            ]

OP_LIST = {'sum', 'prod', 'max', 'min'}
MAX_TEST_SIZE = 32 * 1024 * 1024 * 1024

class CommOpArgsClass:
    def __init__(self):
        self.begin_size = 0
        self.end_size = 0
        self.dtype = np.float32
        self.dtype_len = 4
        self.op = "sum"
        self.worker_num = 8
        self.local_worker_num =8
        self.master_addr = "127.0.0.1"
        self.master_port = 8118
        self.join=False
        self.warmup = 1
        self.iters = 1
        self.profling = 0
    def set_datasize(self, begin_size, end_size):
        self.begin_size = begin_size
        self.end_size = end_size
    def set_dtype(self, dtype):
        self.dtype = dtype
    def set_profling(self, profling):
        self.profling = profling
    def set_args(self, args):
        self.op = args.op
        self.worker_num = args.worker_num
        self.local_worker_num =args.local_worker_num
        self.master_addr = args.master_addr
        self.master_port = args.master_port
        self.join = args.join
        self.warmup = args.warmup
        self.iters = args.iters

my_instance = CommOpArgsClass()

def hello(args):
    """
    Runs the performance of distributed op .

    Args:
        args: An object containing the command-line arguments.

    """
    print("Hello World!")


def test_mindspore(args):
    global my_instance
    mint_op = False
    if mint_op:
        command_line = ("msrun --worker_num=" + str(my_instance.worker_num) + " --local_worker_num=" + str(my_instance.local_worker_num)
                        + " --master_addr=" + my_instance.master_addr + " --master_port=" + str(my_instance.master_port)
                        + " --join=" + str(my_instance.join) + " --bind_core False"
                        + " " + shutil.which("pytest") + " -sv  --begin_size " + str(my_instance.begin_size) + " --end_size " + str(my_instance.end_size)
                        + " --data_type " + str(args.dtype) + " --ranks " + str(my_instance.worker_num)
                        + " --warmup " + str(my_instance.warmup) + " --iters " + str(my_instance.iters) + " --profling " + str(my_instance.profling)
                        + " --op " + str(my_instance.op) + " test_mindspore.py::test_" + args.case)
    else:
        command_line = ("msrun --worker_num=" + str(my_instance.worker_num) + " --local_worker_num=" + str(my_instance.local_worker_num)
                        + " --master_addr=" + my_instance.master_addr + " --master_port=" + str(my_instance.master_port)
                        + " --join=" + str(my_instance.join) + " --bind_core False" + f" --log_dir ./all_logs/{args.case}"
                        + " " + shutil.which("pytest") + " -sv  --begin_size " + str(my_instance.begin_size) + " --end_size " + str(my_instance.end_size)
                        + " --data_type " + str(args.dtype) + " --ranks " + str(my_instance.worker_num)
                        + " --warmup " + str(my_instance.warmup) + " --iters " + str(my_instance.iters) + " --profling " + str(my_instance.profling)
                        + " --op " + str(my_instance.op) + " test_mindspore_comm.py::test_" + args.case)
    '''
    command_line = ("mpirun -n 2 --bind-to numa --allow-run-as-root "
                    + " " + shutil.which("pytest") + " -sv  --begin_size " + str(my_instance.begin_size) + " --end_size " + str(my_instance.end_size)
                    + " --data_type " + str(args.dtype) + " --ranks " + str(my_instance.worker_num)
                    + " --warmup " + str(my_instance.warmup) + " --iters " + str(my_instance.iters) + " --profling " + str(my_instance.profling)
                    + " --op " + str(my_instance.op) + " test_mindspore.py::test_" + args.case)
    '''
    print(command_line)
    # return_code = os.system(command_line)
    process = subprocess.Popen(command_line, shell=True)
    process.wait()
    print(process.returncode)
    time.sleep(10)
    assert process.returncode == 0

def test_torch(args):
    global my_instance
    command_line = ("torchrun --nproc_per_node=" + str(my_instance.local_worker_num) + " --nnodes=" + str((my_instance.worker_num + 7) // 8)
                    + " --master_addr=" + my_instance.master_addr + " --master_port=" + str(my_instance.master_port)
                    + " " + shutil.which("pytest") + " -sv  --begin_size " + str(my_instance.begin_size)
                    + " --end_size " + str(my_instance.end_size) + " --data_type " + str(args.dtype) + " --ranks " + str(my_instance.worker_num)
                    + " --warmup " + str(my_instance.warmup) + " --iters " + str(my_instance.iters) + " --profling " + str(my_instance.profling)
                    + " --op " + str(my_instance.op) + " test_torch.py::test_" + args.case)
    print(command_line)
    return_code = os.system(command_line)
    assert return_code == 0


def run(args):
    global my_instance
    begin = None
    end = None
    index = 0
    for item in SIZES_LIST:
        index += 1
        if re.match(item, args.begin, re.ASCII) is not None:
            begin = float(args.begin[:-(index % 2)]) * pow(1024, (index+1)//2)
        if args.end is not None:
            if re.match(item, args.end, re.ASCII) is not None:
                end = float(args.end[:-(index % 2)]) * pow(1024, (index+1)//2)

    if begin is None and re.match('[1-9][0-9]*(\.)?[0-9]*|0\.[0-9]*', args.begin, re.ASCII) is not None:
        begin = float(args.begin)
    if args.end is not None and end is None:
        if re.match('[1-9][0-9]*(\.)?[0-9]*|0\.[0-9]*', args.end, re.ASCII) is not None:
            end = float(args.end)

    if begin is None or begin >= MAX_TEST_SIZE:
        raise ValueError("The input args args.begin should be efficient, but got '{args.begin}'.")
    if end is not None and end >= MAX_TEST_SIZE:
        raise ValueError("The input args args.begin should be efficient, but got '{args.end}'.")

    dtype = TYPES_LIST.get(args.dtype, None)
    if dtype is None:
        raise ValueError("The input args args.dtype should be efficient, but got '{args.dtype}'.")

    if end is None:
        end = begin
    
    if args.profling:
        my_instance.set_profling(1)

    my_instance.set_args(args)
    my_instance.set_dtype(dtype)
    my_instance.set_datasize(int(begin), int(end))
    if args.platform.lower() == "mindspore":
        test_mindspore(args)
    elif args.platform.lower() == "torch" or args.platform.lower() == "torch_npu":
        test_torch(args)
    else:
        raise ValueError("The input args args.platform should be efficient, but got '{args.platform}'.")

def main():
    """the main function"""
    args = get_args()
    run(args)

#export ASCEND_RT_VISIBLE_DEVICES=4,5,6,7
#python test_comm_op_performance.py --case all_reduce --platform mindspore --begin 1k --dtype fp16 --worker_num 2 --local_worker_num 2 --profling False
#python test_comm_op_performance.py --case all_reduce --platform torch --begin 1k --dtype fp16 --worker_num 2 --local_worker_num 2 --profling False
if __name__ == "__main__":
    main()
    print("------here-----")
