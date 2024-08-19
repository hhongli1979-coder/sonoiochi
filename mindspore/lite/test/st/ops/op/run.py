import os
import sys
import logging
import argparse

parent_dir = os.path.abspath(os.path.join(os.path.dirname(__file__), "../frame"))
sys.path.append(parent_dir)

import optest
from configs import *

total_ms_op_num = 0


def run_all(output_path):
    current_directory = os.getcwd()
    current_directory = current_directory+"/ops/op"
    op_directories = [
        d
        for d in os.listdir(current_directory)
        if os.path.isdir(os.path.join(current_directory, d))
    ]
    total_ms_op_num = len(op_directories)
    total_test_num = 0
    total_success_num = 0
    total_failed_test_name = []
    total_failed_gold_in = []
    total_onnx_op_num = 0
    for op_ in op_directories:
        yaml_files = [
            f
            for f in os.listdir(os.path.join(current_directory, op_))
            if f.endswith(".yaml")
        ]
        total_onnx_op_num+=len(yaml_files)
        for yaml_file in yaml_files:
            yaml_path = current_directory + "/" + op_ + "/" + yaml_file
            conv_test_suit = optest.OpTest(yaml_path, output_path)
            conv_test_suit.exec_st()
            total_test_num += conv_test_suit.test_nums
            total_success_num += conv_test_suit.num_success
            if conv_test_suit.failed_test_name != []:
                total_failed_test_name.append(set(conv_test_suit.failed_test_name))
            total_failed_gold_in.append(conv_test_suit.failed_gold_in)
    logger.info(f"total mslite op nums: {total_ms_op_num}")
    logger.info(f"total onnx op nums: {total_onnx_op_num}")
    logger.info(f"total test num: {total_test_num}")
    logger.info(f"total success: {total_success_num}")
    logger.info(f"failed model name: {total_failed_test_name}")


def run_one(output_path, op_name):
    current_directory = os.getcwd()
    op_dir = os.path.join(current_directory+"/ops/op", op_name)
    yaml_files = [f for f in os.listdir(op_dir) if f.endswith(".yaml")]
    total_test_num = 0
    total_success_num = 0
    total_failed_test_name = []
    total_failed_gold_in = []
    for yaml_file in yaml_files:
        yaml_path = op_dir + "/" + yaml_file
        conv_test_suit = optest.OpTest(yaml_path, output_path)
        conv_test_suit.exec_st()
        total_test_num += conv_test_suit.test_nums
        total_success_num += conv_test_suit.num_success
        if conv_test_suit.failed_test_name != []:
            total_failed_test_name.append(set(conv_test_suit.failed_test_name))
        total_failed_gold_in.append(conv_test_suit.failed_gold_in)
    logger.info(f"total test num: {total_test_num}")
    logger.info(f"total success: {total_success_num}")
    logger.info(f"failed model name: {total_failed_test_name}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser("run all test or one op")
    parser.add_argument("-a", "--all", action="store_true", help="是否测试全部算子")
    parser.add_argument("-o", "--output", type=str, help="输出路径", required=True)
    parser.add_argument("-n", "--name", type=str, help="测试算子名称")
    args = parser.parse_args()
    if args.all and args.name != None:
        print("Can't set -a and -n same time!")

    if args.all:
        run_all(args.output)
    else:
        run_one(args.output, args.name)
