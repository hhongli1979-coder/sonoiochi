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
Process handler classes for both `subprocess` and `multiprocessing`,
encapsulating process' operations like join, wait, poll, etc.
"""

import os
import multiprocessing as mp
import subprocess
import Process

import mindspore.log as logger

class ProcessHandlerBase():
    '''
    This base class of process handler encapsulates standard operations of processes
    launched via different mechanisms, including `multiprocessing` and ``subprocess``.
    '''
    def __init__(self,
                 entrypoint: Union[Callable, str],
                 args: Union[list, tuple] = (),
                 envs: dict[str, str] = None):
        self._exitcode = 0
        # Set environment variables in base class.
        for key, value in envs.items():
            os.environ[key] = value


    def start(self):
        '''
        Run callable entrypoint with `args` and `envs` passed to constructor.
        '''
        raise NotImplementedError("'start' method of ProcessHandlerBase is not implemented.")


    def poll(self):
        '''
        Check if proces has terminated. Set and return `exitcode`. Otherwise, returns None.
        '''
        raise NotImplementedError("'poll' method of ProcessHandlerBase is not implemented.")


    def wait(self, timeout: int = -1):
        '''
        Wait process to terminate. Set and return `exitcode`.
        '''
        raise NotImplementedError("'wait' method of ProcessHandlerBase is not implemented.")


    @property
    def exitcode(self):
        return self._exitcode


    @property.setter
    def exitcode(self, value: int):
        self._exitcode = value


    def _check_exitcode(self):
        '''
        Check exitcode to confirm the status of this process.
        '''
        if self.exitcode == None:
            logger.debug(f'Process {self.proc.pid} is still running.')
        elif self.exitcode == 0:
            logger.info(f'Process {self.proc.pid} has exited successfully.')
        else:
            logger.warning(f'Process {self.proc.pid} has exited with code {self.exitcode}.')



class SubprocessHandler(ProcessHandlerBase):
    def __init__(self, entrypoint, args, envs, stdout=None, stderr=None):
        # For `subprocess`, start method is 'fork' by default.
        super().__init__(entrypoint, args, envs):
        if not isinstance(entrypoint, str):
            raise TypeError(f"entrypoint for subprocess is {entrypoint}, not string.")
        self.cmd = [entrypoint] + args
        self.stdout = open(stdout, 'w') if stdout else None
        self.stderr = open(stderr, 'w') if stderr else None

    
    def start(self):
        '''
        Start subprocess.
        '''
        logger.info(f"Start subprocess with command: '{' '.join(cmd)}'")
        self.proc = subprocess.Popen(cmd, stdout=self.stdout, stderr=self.stderr)


    def poll(self):
        '''
        Check if `subprocess` has terminated. Set and return `exitcode`. Otherwise, return None.
        '''
        self.exitcode = self.proc.poll()
        return self.exitcode


    def wait(self, timeout=None):
        '''
        Wait `subprocess` to terminate. Set and return `exitcode`.
        '''
        self.exitcode = self.proc.wait(timeout)
        _check_exitcode()
        return self.exitcode


class MultiprocessHandler(ProcessHandlerBase):
    def __init__(self, entrypoint, args, envs, start_method):
        super().__init__(entrypoint, args, envs):
        if not callable(entrypoint):
            raise TypeError(f"entrypoint for multiprocessing is {entrypoint}, not callable.")
        mp.set_start_method(start_method, force=True)


    def start(self):
        '''
        Start multiprocessing.
        '''
        self.proc = Process(target=entrypoint, args=tuple(args))
        self.proc.start()


    def poll(self):
        '''
        Check if `multiprocessing` has terminated. Set and return `exitcode`. Otherwise, return None.
        '''
        self.exitcode = self.proc.exitcode
        return self.exitcode


    def wait(self, timeout=None):
        '''
        Wait `multiprocessing` to terminate. Set and return `exitcode`.
        '''
        self.proc.join(timeout)
        self.exitcode = self.proc.exitcode
        _check_exitcode()
        return self.exitcode
