# Copyright 2025 Huawei Technologies Co., Ltd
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
"""
APIs of both subprocess and multiprocess.
"""

import Process
from process_handler import ProcessHandlerBase, SubprocessHandler, MultiprocessHandler


def start_single_process(
    entrypoint: Union[Callable, str],
    args: Union[list, tuple] = (),
    envs: dict[str, str] = None,
    start_method: str = "spawn",
    stdout: str = None,
    stderr: str = None
) -> ProcessHandlerBase:
    """
    This function start one process.
    """
    p_handler = None
    if isinstance(entrypoint, str):
        # If `entrypoint` is a string, it should be a binary file, call `subprocess` to launch this process.
        p_handler = SubprocessHandler(entrypoint, args, envs, start_method, stdout, stderr))
    else:
        # If `entrypoint` is not a string, it is a callable function, call `multiprocessing` to launch this process.
        p_handler = MultiprocessHandler(entrypoint, args, envs, start_method
    p_handler.start()
    return p_handler


def _start_processes(
    entrypoint: Union[Callable, str],
    nprocs: int = 1,
    args: Union[Union[list, tuple], dict[int, Union[list, tuple]]] = None,
    envs: Union[dict[str, str], dict[int, dict[str, str]]] = None,
    start_method: str = "spawn",
):
    """
    This function starts ``n`` copies of processes.
    """
    pass