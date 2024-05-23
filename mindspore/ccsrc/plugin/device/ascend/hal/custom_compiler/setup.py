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
"""setup package for custom compiler tool"""
import argparse
import json
import os
import subprocess
import shutil
from mindspore import log as logger


def get_config():
    """get config from user"""
    parser = argparse.ArgumentParser()
    parser.add_argument("-o", "--op_host_path", type=str, required=True)
    parser.add_argument("-k", "--op_kernel_path", type=str, required=True)
    parser.add_argument("--soc_version", type=str, default="")
    parser.add_argument("--ascend_cann_package_path", type=str, default="")
    parser.add_argument("--vendor_name", type=str, default="customize")
    parser.add_argument("--install_path", type=str, default="")
    parser.add_argument("-c", "--clear", action="store_true")
    parser.add_argument("-i", "--install", action="store_true")
    return parser.parse_args()


class CustomOOP():
    """
    Custom Operator Offline Compilation
    """

    def __init__(self, args):
        self.args = args

    def _check_args(self):
        """check config"""
        if not os.path.isdir(self.args.op_host_path):
            logger.error(
                "op host path [{}] is not exist, please check your set --op_host_path".format(self.args.op_host_path))
            raise ValueError("Config error!")

        if not os.path.isdir(self.args.op_kernel_path):
            logger.error(
                "op kernel path [{}] is not exist, please check your set --op_kernel_path".format(
                    self.args.op_kernel_path))
            raise ValueError("Config error!")

        if self.args.soc_version != "":
            support_soc_version = {"ascend310p", "ascend310b", "ascend910", "ascend910b", "ascend910c"}
            for item in self.args.soc_version.split(';'):
                if item not in support_soc_version:
                    logger.error(
                        "Unsupported soc version {}! Please check your set --soc_version and use ';' to separate "
                        "multiple soc_versions, support soc version is {}".format(
                            self.args.soc_version, support_soc_version))
                    raise ValueError("Config error!")

        if self.args.ascend_cann_package_path != "":
            if not os.path.isdir(self.args.ascend_cann_package_path):
                logger.error(
                    "ascend cann package path [{}] is not valid path, please check your set "
                    "--ascend_cann_package_path".format(self.args.op_host_path))
                raise ValueError("Config error!")

        if self.args.install or self.args.install_path != "":
            if self.args.install_path == "":
                opp_path = os.environ.get('ASCEND_OPP_PATH')
                if opp_path is None:
                    logger.error("Can not find install path, please set install path by --install_path")
                    raise ValueError("Config error!")
                self.args.install_path = opp_path

            if not os.path.isdir(self.args.install_path):
                logger.error(
                    "Install path [{}] is not valid path, please check your set --install_path is set correctly".format(
                        self.args.install_path))

    def _compile_config(self):
        """create CMakePresets.json by config"""
        script_path = os.path.abspath(__file__)
        dir_path, _ = os.path.split(script_path)
        with open(os.path.join(dir_path, 'CMakePresetsDefault.json'), 'r', encoding='utf-8') as f:
            data = json.load(f)
        self.ori_cmake_preset = data
        if self.args.ascend_cann_package_path != "":
            cann_package_path = self.args.ascend_cann_package_path
        else:
            cann_package_path = os.environ.get('ASCEND_AICPU_PATH')
            if cann_package_path is None:
                logger.error(
                    "Can not find cann package path, please set cann package path by --ascend_cann_package_path.")
                raise ValueError("Config error!")
        if not os.path.isdir(cann_package_path):
            logger.error(f"The path '{cann_package_path}' is not a valid path.")
        logger.info("ASCEND_CANN_PACKAGE_PATH is {}".format(cann_package_path))
        data['configurePresets'][0]["cacheVariables"]["ASCEND_CANN_PACKAGE_PATH"][
            "value"] = cann_package_path

        if self.args.soc_version != "":
            data['configurePresets'][0]["cacheVariables"]["ASCEND_COMPUTE_UNIT"][
                "value"] = self.args.soc_version

        data['configurePresets'][0]["cacheVariables"]["vendor_name"][
            "value"] = self.args.vendor_name

        with open(os.path.join(dir_path, 'CMakePresets.json'), 'w', encoding='utf-8') as f:
            json.dump(data, f, ensure_ascii=False, indent=4)

    def _clear(self):
        if self.args.clear:
            command = ['rm -rf build_out install.log build.log']
            result = subprocess.run(command, shell=True, stderr=subprocess.STDOUT)
            if result.returncode == 0:
                logger.info("Delete build_out install.log build.log successfully!")
            else:
                logger.error("Delete failed with return code: {} ".format(result.returncode))
                logger.error("Error output:\n{}".format(result.stderr))
                raise RuntimeError("Delete failed!")

    def _install_custom(self):
        """install custom run"""
        if self.args.install or self.args.install_path != "":
            logger.info("Install custom opp run in {}".format(self.args.install_path))
            os.environ['ASCEND_CUSTOM_OPP_PATH'] = self.args.install_path
            command = ['bash build_out/*.run']
            result = subprocess.run(command, shell=True, stdout=open("install.log", 'w'),
                                    stderr=subprocess.STDOUT)
            if result.returncode == 0:
                logger.info("Install custom run opp successfully!")
                logger.info(
                    "Please set [source ASCEND_CUSTOM_OPP_PATH={}/vendors/{}:$ASCEND_CUSTOM_OPP_PATH] to "
                    "make the custom operator effective in the current path.".format(
                        self.args.install_path, self.args.vendor_name))
            else:
                logger.error("Install custom opp run failed with return code: {} ".format(result.returncode))
                logger.error("Error output:\n{}".format(result.stderr))
                logger.error("Please view detailed information in the [install.log]")
                raise RuntimeError("Install failed!")

    def _compile_custom(self):
        """compile custom op"""
        script_path = os.path.abspath(__file__)
        project_path = os.path.dirname(script_path)

        for item in os.listdir(self.args.op_host_path):
            if item.split('.')[-1] in {'cpp', 'h'}:
                item_path = os.path.join(self.args.op_host_path, item)
                target_path = os.path.join(project_path, "op_host", item)
                if os.path.isfile(item_path):
                    shutil.copy(item_path, target_path)
        for item in os.listdir(self.args.op_kernel_path):
            if item.split('.')[-1] in {'cpp', 'h'}:
                item_path = os.path.join(self.args.op_kernel_path, item)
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
            raise RuntimeError("Compile failed!")

    def compile(self):
        self._check_args()
        self._compile_config()
        self._compile_custom()
        self._install_custom()
        self._clear()


if __name__ == "__main__":
    config = get_config()
    custom_ooc = CustomOOP(config)
    custom_ooc.compile()
