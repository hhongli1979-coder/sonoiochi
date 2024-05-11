#!/usr/bin/env python
# -*- coding: utf-8 -*-
import os
import sys
import json
import time
import argparse
import random
import string
import threading
import multiprocessing
from multiprocessing.sharedctypes import Value
from copy import deepcopy
from subprocess import getstatusoutput
import yaml

script_path = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, script_path)

# command line parameters
parser = argparse.ArgumentParser()
parser.add_argument("--case_file", dest="case_file", required=True,
                    help='csv file which contains testcase info', type=str)
parser.add_argument("--stat_file", dest="stat_file",
                    required=False,
                    help='statistical info of testcase execution result', type=str)
parser.add_argument("--case_root", dest="case_root", required=True,
                    help='case root path', type=str)
parser.add_argument("--log_path", dest="log_path", required=True,
                    help='execution log path', type=str)


def wait_card_ready(card_id):
    cmd = f"npu-smi info | grep '^| 2[ \t]\+910[A-Z]' -A 1 | grep -v '910[A-Z]'" + \
          "| awk -F '|' '{ print $4 }' | awk -F '/' '{ print $2 , $3 }' | awk '{ print $2 , $3}'"
    while True:
        retval, output = getstatusoutput(cmd)
        if retval:
            print('call npu-smi info failed, sleep 1 second')
            time.sleep(1)
            continue
        items = output.split()
        hbm_used = float(items[0])
        hbm_full = float(items[1])
        threshod = 1.8 / 32 # total HBM of 910A is 32GB, set threshold to 1.8G/32G = 1.8 / 32
        used_pct = hbm_used / hbm_full  # HBM used percentage
        if used_pct > threshod:
            # print(f'card {card_id} used HBM is high(used: {hbm_used} / total: {hbm_full}), sleep 1 second')
            time.sleep(1)
            continue
        break


class FileClass:
    def __init__(self, fname, flags, mode):
        self.fd = os.open(fname, flags, mode)

    def __enter__(self):
        return self

    def __exit__(self, etype, evalue, etrace):
        os.close(self.fd)

    def write(self, text):
        os.write(self.fd, str.encode(text))


def fopen(file_name, file_flags, file_mode):
    return FileClass(file_name, file_flags, file_mode)


class CaseRunner:
    def __init__(self, case_file, case_root, log_path):
        self.case_file = case_file
        self.case_root = case_root
        self.log_path = log_path

        self.extend_envs = 'export GRAPH_OP_RUN=1'
        self.device_ids = [0, 1, 2, 3, 4, 5, 6, 7]
        self.one_card_txt_info = None
        self.single_txt_info = None

        # testcase output log format
        self.stty_col = 150
        self.env_type_width = 15
        self.result_width = 15
        self.run_time_width = 15
        self.test_case_width = 90
        self.progress_width = 15

    @staticmethod
    def write_header_to_csv():
        with fopen("run_cmds.csv", os.O_WRONLY|os.O_CREAT|os.O_TRUNC, 0o644) as fo:
            fo.write("test_case, case_idx, device_id, begin_time, end_time, num_executed, num_total, run_result, run_cmd\n")

    @staticmethod
    def write_result_to_csv(result_record):
        test_case, case_idx, dev_id, beg_t, end_t, num_executed, num_total, run_result, run_cmd = result_record
        with fopen("run_cmds.csv", os.O_WRONLY|os.O_CREAT|os.O_APPEND, 0o644) as fo:
            fo.write('%s, %d, %d, %f, %f, %d, %d, %s, %s\n'
                     % (test_case, case_idx, dev_id, beg_t, end_t, num_executed, num_total, run_result, run_cmd))

    def group_cases_by_run_mode(self):
        """ group testcases by run mode: env_onecard/env_single """
        self.one_card_txt_info = []
        self.single_txt_info = []

        with open(self.case_file, 'r') as f:
            # cases_attr_info = json.load(f)
            line = f.readline()
            while line:
                items = line.strip().split(',')
                if len(items) == 3 and items[2] != 'OK':
                    case_type = items[1]
                    if case_type == '1P':
                        self.one_card_txt_info.append((items[0], items[2]))
                    elif case_type == '8P':
                        self.single_txt_info.append((items[0], items[2]))
                line = f.readline()


        print(f"\nSummary of testcases 1P: {len(self.one_card_txt_info)}, 8P: {len(self.single_txt_info)}\n")

    def run_multi_card_testcases(self, num_all_st):
        num_pass = 0
        num_fail = 0
        time_beg = time.time()
        for case_idx, case_info in enumerate(self.single_txt_info):
            test_case = case_info[0]

            run_cmd = f'cd {self.case_root}; {self.extend_envs}; ' + \
                        f'python -u -m pytest -s -v --disable-warnings {test_case} &> {self.log_path}/{case_idx}.log'
            beg_t = time.time()
            retval, _ = getstatusoutput(run_cmd)
            end_t = time.time()

            case_type = "8P"
            run_time = float(end_t - beg_t)
            run_time = "%.3f" % (run_time)
            result = '\033[32mPASS\033[0m' if retval == 0 else '\033[31mFAIL\033[0m'
            if retval == 0:
                num_pass += 1
            else:
                num_fail += 1
            progress = "[%4d / %4d]" % (case_idx + 1, num_all_st)
            case_name = test_case
            test_result = (progress, case_name, case_type, result, run_time)
            self.write_result_to_csv((test_case, case_idx, -1, beg_t, end_t, case_idx + 1, num_all_st, result, run_cmd))
            self.out_summary_result(test_result)
        time_end = time.time()
        return (num_pass, num_fail, time_end - time_beg)

    def run_one_card_testcases(self, num_all_st, num_8p=None):
        time_beg = time.time()
        # one card  work function
        def one_card_task(print_lock, device_id, testcases, num_total, num_executed, num_failed):
            while not testcases.empty():
                # wait card ready by checking the HBM usage percentage
                wait_card_ready(device_id)

                case_idx, case_info = testcases.get()
                test_case = case_info[0]

                run_cmd = f'cd {self.case_root}; export DEVICE_ID={device_id}; {self.extend_envs}; ' + \
                          f'python -u -m pytest -s -v --disable-warnings {test_case} &> {self.log_path}/{case_idx}.log'
                beg_t = time.time()
                retval, _ = getstatusoutput(run_cmd)
                end_t = time.time()

                num_executed.value += 1
                if retval != 0:
                    num_failed.value += 1

                case_type = "1P"
                run_time = float(end_t - beg_t)
                run_time = "%.3f" % (run_time)
                result = '\033[32mPASS\033[0m' if retval == 0 else '\033[31mFAIL\033[0m'
                progress = "[%4d / %4d]" % (num_executed.value, num_all_st)
                case_name = test_case
                test_result = (progress, case_name, case_type, result, run_time)

                # acquire print lock
                with print_lock:
                    self.write_result_to_csv((test_case, case_idx, device_id, beg_t, end_t, num_executed.value,
                                              num_all_st, result, run_cmd))

                    if retval == 0:
                        os.system(f'rm -f logs/{case_idx}.log')

                    # output summary of testcase
                    self.out_summary_result(test_result)


        testcases = multiprocessing.Queue()
        for idx, testcase in enumerate(self.one_card_txt_info):
            testcases.put((idx, testcase))
        lock = multiprocessing.Lock()
        jobs = []
        num_executed = Value('i', 0 if num_8p is None else num_8p)
        num_failed = Value('i', 0)
        num_total = testcases.qsize()
        for dev_id in self.device_ids:
            p = multiprocessing.Process(target=one_card_task, args=(lock, dev_id, testcases, num_total, num_executed,
                                                                    num_failed))
            jobs.append(p)
            p.start()

        for job in jobs:
            job.join()

        time_end = time.time()
        return (num_total - num_failed.value, num_failed.value, time_end - time_beg)

    def out_summary_head_info(self):
        print("Start Run Case\n")
        print("[Case Result Info]\n")
        print("-" * self.stty_col, flush=True)

        print(format("Progress", f"<{self.progress_width}"),
              format("Testcase", f"<{self.test_case_width}"),
              format("EnvType", f"<{self.env_type_width}"),
              format("Result", f"<{self.result_width}"),
              format("RunTime", f"<{self.run_time_width}"),
              flush=True)
        print(format("------------", f"<{self.progress_width}"),
              format("------------", f"<{self.test_case_width}"),
              format("------------", f"<{self.env_type_width}"),
              format("------", f"<{self.result_width}"),
              format("------", f"<{self.run_time_width}"),
              flush=True)

    def out_summary_result(self, result):
        """output result info of one testcase"""
        progress, case_name, case_type, result, run_time = result

        print(format(progress, f"<{self.progress_width}"),
              format(case_name, f"<{self.test_case_width}"),
              format(case_type, f"<{self.env_type_width}"),
              format(result, f"<{self.result_width + 9}"),
              format(run_time, f"<{self.run_time_width}"),
              flush=True)

    def out_summary_tail_info(self, result_1p, result_8p=None):
        print("-" * self.stty_col, flush=True)
        # result_1p --> (num_pass, num_fail, run_time)
        def print_resut_by_env(env_type, result):
            if result is None:
                return
            num_pass, num_fail, run_time = result
            print(f"\n\n[EnvType    ] {env_type}", flush=True)
            print(f"[CaseNumbers] {num_pass + num_fail}", flush=True)
            print(f"[RunTime    ] %.3f" % run_time, flush=True)


        num_pass_total, num_fail_total, _ = result_1p
        if result_8p is not None:
            num_pass_total += result_8p[0]
            num_fail_total += result_8p[1]
        print("Total Tests   : %d" % (num_pass_total + num_fail_total), flush=True)
        print("Total Failures: %d" % num_fail_total, flush=True)
        print("Total Success : %d" % num_pass_total, flush=True)
        print("\n\nEnd Run Case", flush=True)
        print_resut_by_env("8P", result_8p)
        print_resut_by_env("1P", result_1p)


if __name__ == '__main__':
    cmd_args = parser.parse_args()
    input_args = (cmd_args.case_file, cmd_args.case_root, cmd_args.log_path)
    runner_handle = CaseRunner(*input_args)

    runner_handle.group_cases_by_run_mode()

    runner_handle.out_summary_head_info()
    runner_handle.write_header_to_csv()

    number_all = len(runner_handle.one_card_txt_info)
    if len(runner_handle.single_txt_info) > 0:
        number_8p = len(runner_handle.single_txt_info)
        number_all += number_8p
        result_multi_card = runner_handle.run_multi_card_testcases(number_all)
        result_one_card = runner_handle.run_one_card_testcases(number_all, number_8p)
        runner_handle.out_summary_tail_info(result_one_card, result_multi_card)
    else:
        result_one_card = runner_handle.run_one_card_testcases(number_all)
        runner_handle.out_summary_tail_info(result_one_card)

    print("\nExecute testcases finished!")
    sys.exit(0)
