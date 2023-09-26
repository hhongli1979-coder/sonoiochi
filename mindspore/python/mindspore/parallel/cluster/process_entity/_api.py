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
"""API for ms_run"""
import os
import subprocess
import sys
import time
from enum import Enum
from mindspore import log as logger
from ._utils import  _generate_url, _is_local_ip, _send_scale_num, _get_status_and_params

class _NodeBase:
    """
    Base class for dynamic networking nodes.

    """
    def __init__(self, worker_num, sched_host, sched_port, entrypoint, entrypoint_args, restart_count):
        self.worker_num = worker_num
        self.sched_host = sched_host
        self.sched_port = sched_port
        self.entrypoint = entrypoint
        self.entrypoint_args = entrypoint_args
        self.restart_count = restart_count
    def run(self):
        """
        Runs the node by setting environment variables and executing the entrypoint command or script.

        """
        os.environ["MS_WORKER_NUM"] = str(self.worker_num)
        os.environ["MS_SCHED_HOST"] = self.sched_host
        os.environ["MS_SCHED_PORT"] = str(self.sched_port)

class _MetaServerNode(_NodeBase):
    """
    Scheduler node for dynamic networking. Inherits from the Node class.

    """
    def run(self):
        """
        Runs the MetaServerNode by setting environment variables, setting the MS_ROLE variable to
         "MS_SCHED",  and executing the entrypoint command or script.

        """
        super().run()
        os.environ["MS_ROLE"] = "MS_SCHED"
        with open(str(self.restart_count) + "scheduler.log", "w", encoding="utf-8") as output_file:
            process = subprocess.Popen(["python", self.entrypoint] + self.entrypoint_args, stdout=output_file,
                                       stderr=subprocess.STDOUT)
            logger.info("The scheduler process's pid is {}.".format(process.pid))
            return process

class _ComputeGraphNode(_NodeBase):
    """
    Worker node for dynamic networking. Inherits from the Node class.

    """
    def __init__(self, worker_num, sched_host, sched_port, node_id, entrypoint, entrypoint_args, restart_count):
        super().__init__(worker_num, sched_host, sched_port, entrypoint, entrypoint_args, restart_count)
        self.node_id = node_id


    def run(self):
        """
        Runs the ComputeGraphNode by setting environment variables, setting the MS_NODE_ID variable
        to the node ID, setting the MS_ROLE variable to "MS_WORKER", and executing the entrypoint
        command or script.

        """
        super().run()
        os.environ["MS_ROLE"] = "MS_WORKER"
        with open(str(self.restart_count) + "worker_" +str(self.node_id) + ".log", "w",
                  encoding="utf-8") as output_file:
            process = subprocess.Popen(["python", self.entrypoint] + self.entrypoint_args, stdout=output_file,
                                       stderr=subprocess.STDOUT)
            logger.info("The worker process's pid is {}.".format(process.pid))
            return process


class ElasticState(Enum):
    """
    Enum representing the state of the network
    - INITIALIZING: Indicates that the network state has not changed
    - LISTENING: Indicates that the network state has changed and restarting is needed
    - WAITINGSCALE: Indicates that the network operation has finished or encountered an error
    - SCALING:

    """
    INITIALIZING = 0
    LISTENING = 1
    WAITINGSCALE = 2
    SCALING = 3
    NOHTTP = 4

class _ProcessManager:
    """
    Manages the local dynamic networking process. Responsible for dynamic networking and elastic
    training

    """
    def __init__(self, args):
        """
        Initializes a ProcessManager object.

        Args:
            args: An object containing the command-line arguments.

        """
        self.processes = []

        """`is_master` flags whether the current node is the master node."""
        self.is_master = _is_local_ip(args.master_addr)

        self.master_addr = args.master_addr
        self.master_port = args.master_port

        self.total_nodes = args.total_nodes
        self.local_nodes = args.local_nodes

        self.cmd = args.training_script
        self.cmd_args = args.training_script_args

        self.is_scale_in = args.is_scalein
        self.is_scale_out = args.is_scaleout

        self.scale_num = args.scale_num

        self.scheduler_url = _generate_url(self.master_addr, self.master_port+2)

        self.restart_count = 0

        self.heartbeat_interval = 30


    def run(self):
        """
        Runs the process manager.

        """
        if self.is_scale_in or self.is_scale_out:
            logger.info("Current is a scale request.")
            if not self.request_scale_to_scheduler():
                sys.exit()
        else:
            if self.is_master:
                logger.info("This is the master machine and need to start scheduler.")
                self.start_scheduler()
            self.start_workers()
            logger.info("Finish starting scheduler and workers.")
        while True:
            time.sleep(self.heartbeat_interval)
            state = self.listen_state_from_scheduler()
            if state == ElasticState.NOHTTP:
                logger.info("The training is done or something wrong, and the manager exit.")
                return
            if state == ElasticState.INITIALIZING or state == ElasticState.LISTENING:
                logger.info("There are nothing changed and don't need to elastic.")
                continue
            elif state == ElasticState.WAITINGSCALE or state == ElasticState.SCALING:
                logger.info("Need to elastic, begin to stop and restart the scheduler and workers.")
                self.stop_and_restart()
            else:
                raise ValueError(f"bad result in {self.__class__.__name__}")

    def start_scheduler(self):
        """
        Starts the scheduler node.

        """
        msn = _MetaServerNode(self.total_nodes, self.master_addr, self.master_port,
                              self.cmd, self.cmd_args, self.restart_count)
        logger.info("Start the scheduler with total node is %d, master addr is %s, master port is %d.",
                    self.total_nodes, self.master_addr, self.master_port)
        self.processes.append(msn.run())

    def start_workers(self):
        """
        Starts the worker nodes.

        """
        if self.local_nodes == 0:
            logger.warning("This manager has no worker now, ")
            sys.exit()
        for i in range(self.local_nodes):
            cgn = _ComputeGraphNode(self.total_nodes, self.master_addr, self.master_port,
                                    i, self.cmd, self.cmd_args, self.restart_count)
            logger.info("Start the worker %d with total node is %d, master addr is %s, master port is %d.",
                        i, self.total_nodes, self.master_addr, self.master_port)
            self.processes.append(cgn.run())

    def request_scale_to_scheduler(self):
        """
        Sends a post to the scheduler and check whether current host have had manager.
        Returns:
            bool:  whether current host exists manager.

        """
        logger.info("Start sending the scale num to scheduler.")
        response = _send_scale_num(self.scheduler_url + "scalerequest", self.is_scale_in, self.scale_num)
        if response is None:
            logger.warning("The scale request is failed.")
            return False
        elastic_state = ElasticState(response.get("elastic-state"))
        if elastic_state == ElasticState.INITIALIZING or elastic_state == ElasticState.SCALING:
            logger.warning("The current network is not networked or is being scale in/out. Request failed.")
            return False
        if response.get("host-existed"):
            logger.warning("Manager existed, it will start the scaling workers later.")
            return False
        return True

    def listen_state_from_scheduler(self):
        """
        Sends a heartbeat to the scheduler and updates the total_nodes and local_nodes.

        Returns:
            ElasticState: The state of the network, indicating if it has changed and if scaling is needed.

        """
        logger.info("Start listening the state, total node num and local node num from scheduler.")
        response = _get_status_and_params(self.scheduler_url + "listenstate")
        if response is None:
            logger.warning("The get request is failed.")
            return ElasticState.NOHTTP
        elastic_state = ElasticState(response.get("elastic-state"))
        if elastic_state == ElasticState.WAITINGSCALE or elastic_state == ElasticState.SCALING:
            self.total_nodes = response.get("total-node-num")
            self.local_nodes = response.get("local-node-num")
            logger.info("Total node num is {} and local node num is{}.".format(self.total_nodes, self.local_nodes))

        return elastic_state

    def stop_processes(self):
        """
        Stops all running processes.

        """
        for process in self.processes:
            process.terminate()
            logger.info("Terminated the processes {}.".format(process.pid))
        self.processes.clear()

    def stop_and_restart(self):
        """
        Stops all running processes and restarts the scheduler and workers.

        """
        time.sleep(self.heartbeat_interval)
        self.stop_processes()
        self.restart_count = self.restart_count + 1
        logger.info("Current restart time is {} times.".format(self.restart_count))
        if self.is_master:
            self.start_scheduler()
        else:
            time.sleep(self.heartbeat_interval)
        self.start_workers()
