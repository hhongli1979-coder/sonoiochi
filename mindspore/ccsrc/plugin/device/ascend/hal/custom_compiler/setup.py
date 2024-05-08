# Copyright 2024 Huawei Technologies Co., Ltd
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
import argparse
import json
import os
import subprocess
import shutil
from mindspore import log as logger


def get_config():
    parser = argparse.ArgumentParser()
    parser.add_argument("--op_host_path", type=str, default="")
    parser.add_argument("--op_kernel_path", type=str, default="")
    parser.add_argument("--soc_version", type=str, default="")
    parser.add_argument("--ascend_cann_package_path", type=str, default="")
    return parser.parse_args()


def check_args(args):
    if not os.path.isdir(args.op_host_path):
        logger.error("op host path [{}] is not exist".format(args.op_host_path))
        raise

    if not os.path.isdir(args.op_kernel_path):
        logger.error("op host path [{}] is not exist".format(args.op_kernel_path))
        raise


def compile_config(args):
    with open('CMakePresets.json', 'r', encoding='utf-8') as f:
        data = json.load(f)

    cann_package_path = os.environ.get('ASCEND_AICPU_PATH')
    if cann_package_path is None:
        logger.error(
            "CANN package environment is not set, please check your environment variable by 'env | grep ASCEND'. ")
    else:
        if not os.path.isdir(cann_package_path):
            logger.error(f"The path '{path}' is not a valid path.")
        logger.info("ASCEND_CANN_PACKAGE_PATH is {}".format(cann_package_path))
        data['configurePresets'][0]["cacheVariables"]["ASCEND_CANN_PACKAGE_PATH"][
            "value"] = cann_package_path

    with open('CMakePresets.json', 'w', encoding='utf-8') as f:
        json.dump(data, f, ensure_ascii=False, indent=4)


def compile_custom(args):
    if not os.path.isdir(args.op_host_path):
        logger.error("op host path [{}] is not exist".format(args.op_host_path))
        raise
    if not os.path.isdir(args.op_kernel_path):
        logger.error("op host path [{}] is not exist".format(args.op_kernel_path))
        raise

    script_path = os.path.abspath(__file__)
    project_path = os.path.dirname(script_path)

    # 遍历源目录并拷贝每个文件到目标目录
    for item in os.listdir(args.op_host_path):
        item_path = os.path.join(args.op_host_path, item)
        target_path = os.path.join(project_path, "op_host", item)
        if os.path.isfile(item_path):
            shutil.copy(item_path, target_path)
    for item in os.listdir(args.op_kernel_path):
        item_path = os.path.join(args.op_kernel_path, item)
        target_path = os.path.join(project_path, "op_kernel", item)
        if os.path.isfile(item_path):
            shutil.copy(item_path, target_path)

    for root, dirs, files in os.walk(os.path.join(project_path, "cmake")):
        for d in dirs:
            os.chmod(os.path.join(root, d), 0o700)
        for f in files:
            os.chmod(os.path.join(root, f), 0o700)

    command = ['bash', 'build.sh']
    result = subprocess.run(command,
                            stdout=open("build.log", 'w'),
                            stderr=subprocess.STDOUT)
    if result.returncode == 0:
        logger.info("Compile custom op successfully!")
    else:
        logger.error("Compile custom op failed with return code: {}".format(result.returncode))
        logger.error("Error output:\n{}".format(result.stderr))
        logger.error("Please view detailed information in the [build.log]")
        raise

    command = ['bash', 'build_out/*.run']
    result = subprocess.run(command, stdout=open("install.log", 'w'),
                            stderr=subprocess.STDOUT)
    if result.returncode == 0:
        logger.info("Install custom opp successfully!")
    else:
        logger.error("Install custom opp failed with return code: ".format(result.returncode))
        logger.error("Error output:\n{}".format(result.stderr))
        logger.error("Please view detailed information in the [install.log]")
        raise

    # TODO(jiaorui) delete build out, install.log  build.log


if __name__ == "__main__":
    args = get_config()
    check_args(args)
    compile_config(args)
    compile_custom(args)
