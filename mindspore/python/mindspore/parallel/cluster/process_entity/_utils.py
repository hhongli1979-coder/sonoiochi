# Copyright 2023 Huawei Technologies Co., Ltd
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
# http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
# ============================================================================
"""Utils for ms_run"""
import os
import re
import json
import socket
import ipaddress
import mindspore.log as logger
from mindspore import context
from mindspore.runtime.thread_bind_core import _customize_generate_policy, _get_cpu_available, \
    _auto_generate_policy

CURRENT_IP = None

def _generate_cmd(cmd, cmd_args, output_name):
    """
    Generates a command string to execute a Python script in the background, r
    edirecting the output to a log file.

    """
    if cmd not in ['python', 'pytest', 'python3']:
        # If user don't set binary file name, defaulty use 'python' to launch the job.
        command = f"python {cmd} {' '.join(cmd_args)} > {output_name} 2>&1 &"
    else:
        command = f"{cmd} {' '.join(cmd_args)} > {output_name} 2>&1 &"
    return command


def _generate_cmd_args_list(cmd, cmd_args):
    """
    Generates arguments list for 'Popen'. It consists of a binary file name and subsequential arguments.
    """
    if cmd not in ['python', 'pytest', 'python3']:
        # If user don't set binary file name, defaulty use 'python' to launch the job.
        return ['python'] + [cmd] + cmd_args
    return [cmd] + cmd_args


def _generate_cmd_args_list_with_core(cmd, cmd_args, cpu_start, cpu_end):
    """
    Generates arguments list for 'Popen'. It consists of a binary file name and subsequential arguments.
    """
    # Bind cpu cores to this process.
    taskset_args = ['taskset'] + ['-c'] + [str(cpu_start) + '-' + str(cpu_end)]
    final_cmd = []
    if cmd not in ['python', 'pytest', 'python3']:
        # If user don't set binary file name, defaulty use 'python' to launch the job.
        final_cmd = taskset_args + ['python'] + [cmd] + cmd_args
    else:
        final_cmd = taskset_args + [cmd] + cmd_args
    logger.warning(f"Launch process with command: {' '.join(final_cmd)}")
    return final_cmd


def _generate_url(addr, port):
    """
    Generates a url string by addr and port

    """
    url = f"http://{addr}:{port}/"
    return url


def _get_local_ip(ip_address):
    """
    Get current IP address.

    """
    global CURRENT_IP
    if CURRENT_IP is None:
        try:
            s = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
            s.connect((ip_address, 0))
            CURRENT_IP = s.getsockname()[0]
            s.close()
        except Exception as e:
            raise RuntimeError(f"Get local ip failed: {e}. Please check whether an accessible address "
                               "is input by '--master_address'.")
    return CURRENT_IP


def _is_local_ip(ip_address):
    """
    Check if the current input IP address is a local IP address.

    """
    p = os.popen("ip -j addr")
    addr_info_str = p.read()
    p.close()
    current_ip = _get_local_ip(ip_address)
    if not addr_info_str:
        return current_ip == ip_address

    addr_infos = json.loads(addr_info_str)
    for info in addr_infos:
        for addr in info["addr_info"]:
            if addr["local"] == ip_address:
                logger.info(f"IP address found on this node. Address info:{addr}. Found address:{ip_address}")
                return True
    return False


def _convert_addr_to_ip(master_addr):
    """
    Check whether the input parameter 'master_addr' is IPv4. If a hostname is inserted, it will be converted
    to IP and then set as master host's IP.

    """
    try:
        ipaddress.IPv4Address(master_addr)
        return master_addr
    except ipaddress.AddressValueError:
        try:
            ip_address = socket.gethostbyname(master_addr)
            logger.info(f"Convert input host name:{master_addr} to ip address:{ip_address}.")
            return ip_address
        except socket.gaierror as e:
            raise RuntimeError(f"DNS resolution failed: {e}. Please check whether a correct host name "
                               "is input by '--master_address'.")


def _send_scale_num(url, scale_num):
    """
    Send an HTTP request to a specified URL, informing scale_num.

    """
    return ""


def _generate_bind_core_policy(arg_bind_core, local_rank_id, local_worker_num):
    # TODO 目前taskset 8-16，需要增加越界校验
    # local rank id为逻辑id，是不是需要改为物理id
    # 只有msrun --bind_core=True才会传环境变量使C++不再次解析 去设置环境变量 os.environ["MSRUN_CPU_LIST"] = str(cpu_list_rank)
    # 手动时，传什么taskset绑什么；自动时要划分范围段
    # 自动传参时会不会越界
    cpu_start, cpu_end = 0, 0
    device_to_cpu_map = []
    try:
        available_cpus = _get_cpu_available()
    except RuntimeError as e:
        logger.warning(f"Failed to acquire available cpu info, error: {e} Will not launch process with taskset.")
        return None, None, None
    if isinstance(arg_bind_core, dict):
        device_to_cpu_map = _customize_generate_policy(arg_bind_core, available_cpus)
        cpu_start = device_to_cpu_map[local_rank_id][0]
        cpu_end = device_to_cpu_map[local_rank_id][-1]
    if arg_bind_core == True:
        if context.get_context("device_target") != "Ascend":
            cpu_num = len(device_to_cpu_map)
            avg = int(cpu_num) // local_worker_num
            cpu_end = avg * (local_rank_id + 1) - 13
            cpu_start = cpu_end - 7
            # os.environ["MSRUN_CPU_LIST"] = str(device_to_cpu_map[(avg*local_rank_id):cpu_end])
            logger.warning("taskset with no affinity for not ascend")
            return cpu_start, cpu_end, device_to_cpu_map[(avg*local_rank_id):cpu_end]
        else:
            device_to_cpu_map, bind_policy_flag = _auto_generate_policy(available_cpus)
            if not device_to_cpu_map:
                logger.warning("Fail to auto generate bind core policy, will not taskset.")
                return None, None, None
            if bind_policy_flag:
                cpu_end = device_to_cpu_map[local_rank_id][-13]
                cpu_start = cpu_end - 7
                os.environ["MSRUN_CPU_LIST"] = str(device_to_cpu_map)
                logger.warning("taskset with npu affinity")
            else:
                cpu_num = len(device_to_cpu_map)
                avg = int(cpu_num) // local_worker_num
                cpu_end = avg * (local_rank_id + 1) - 13
                cpu_start = cpu_end - 7
                # os.environ["MSRUN_CPU_LIST"] = str(device_to_cpu_map[(avg*local_rank_id):cpu_end])
                logger.warning("taskset with no affinity")
                return cpu_start, cpu_end, device_to_cpu_map[(avg*local_rank_id):cpu_end]
    return cpu_start, cpu_end, device_to_cpu_map[local_rank_id]
