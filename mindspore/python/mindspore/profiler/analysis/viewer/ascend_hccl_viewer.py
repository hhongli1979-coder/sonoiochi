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
import os
import json
import copy
import numpy as np
from decimal import Decimal

from base_viewer import BaseViewer
from mindspore import log as logger
from mindspore.profiler.common.file_manager import FileManager
from mindspore.profiler.common.profiler_context import ProfilerContext    


class AscendHCCLViewer(BaseViewer):
    DEFAULT_MODEL_ID = 4294967295
    hccl_raw_path = "hccl_raw_{}.csv"
    hccl_raw_header = [
        "step_num",
        "communication_cost",
        "wait_cost",
        "link_info",
        "communication_operator_cost",
    ]

    def __init__(self):
        super().__init__()
        self._prof_context = ProfilerContext()  
        self._output_path = self._prof_context.output_path
        self._rank_id = self._prof_context.rank_id
        self._hccl_raw_path = os.path.join(
            self._output_path, self.hccl_raw_path.format(self._rank_id)
        )
        self._step_trace = None
        self._msprof_json_data = None
        self._hccl_raw = []

    def save(self, data):
        try:
            self._check_input_data(data)
            self._parse_data()
            self._write_data()
        except Exception as e:
            logger.error("Failed to save hccl data: %s", e)

    def _write_data(self):
        for row in self._hccl_raw:
            row[3] = json.dumps(row[3])
            row[4] = json.dumps(row[4])

        FileManager.create_csv_file(
            self._hccl_raw_path, self._hccl_raw, self.hccl_raw_header
        )

    def _init_data_dtype(self):
        self._hccl_data_dtype = np.dtype(
            [
                ("model_id", int),
                ("iteration_id", int),
                ("name", object),
                ("pid", int),
                ("tid", int),
                ("ts", float),
                ("te", float),
                ("dur", float),
                ("ph", object),
                ("task_type", object),
                ("link_info", object),
                ("transport_type", object),
                ("size", int),
                ("tag", object),
            ]
        )

    def _check_input_data(self, data):
        self._step_trace = data.get("step_trace", [])
        self._msprof_json_data = data.get("msprof_json_data", [])

        if not self._step_trace or not isinstance(self._step_trace, np.ndarray):
            raise ValueError("step_trace is empty or not a numpy array")

        if not self._msprof_json_data:
            raise ValueError("msprof_json_data is empty")

    def _parse_data(self):
        hccl_data = self._original_data_analyse(self._msprof_json_data)
        for model_id in np.unique(hccl_data["model_id"]):
            hccl_data_model = hccl_data[hccl_data["model_id"] == model_id]
            for iteration_id in np.unique(hccl_data_model["iteration_id"]):
                hccl_data_model_iteration = hccl_data_model[
                    hccl_data_model["iteration_id"] == iteration_id
                ]

                hccl_abstract_data = hccl_data_model_iteration[
                    hccl_data_model_iteration["task_type"] == ""
                ]
                hccl_detail_data = hccl_data_model_iteration[
                    hccl_data_model_iteration["task_type"] != ""
                ]
                hccl_abstract_data = np.sort(hccl_abstract_data, order="ts")
                hccl_detail_data = np.sort(hccl_detail_data, order="ts")

                tag = (
                    np.searchsorted(
                        hccl_abstract_data["ts"], hccl_detail_data["ts"], side="right"
                    )
                    - 1
                )

                hccl_detail_data["tag"] = [
                    x[-1]
                    for x in np.char.split(
                        hccl_abstract_data[tag]["name"].astype(str), sep="/"
                    )
                ]

                self._hccl_raw.append(
                    self._iteration_analyse(hccl_detail_data, iteration_id)
                )

        self._hccl_raw = sorted(self._hccl_raw, key=lambda x: x[0])
        if self._hccl_raw:
            self._hccl_raw.append(copy.deepcopy(self._hccl_raw[-1]))
            self._hccl_raw[-1][0] = "-"
            for _, value in self._hccl_raw[-1][4].items():
                value[0] = "-"

    def _iteration_analyse(self, hccl_detail_data, iteration):
        """analyse data by iteration"""
        communication_cost, wait_cost = self._cost_analyse(hccl_detail_data)
        link_info = self._link_info_analyse(hccl_detail_data)
        communication_operator_cost = self._communication_operator_cost_analyse(
            hccl_detail_data, iteration
        )
        return [
            iteration,
            communication_cost,
            wait_cost,
            link_info,
            communication_operator_cost,
        ]

    @staticmethod
    def _cost_analyse(iteration):
        """analyse communication cost and wait cost"""
        communication_cost = np.sum(
            iteration[iteration["name"] != "Notify_Wait"]["dur"]
        )
        wait_cost = np.sum(iteration[iteration["name"] == "Notify_Wait"]["dur"])
        return communication_cost, wait_cost

    @staticmethod
    def _rdma_analyse(groupby_transport):
        """rdma analyse"""
        thread_groups = np.unique(groupby_transport["tid"])
        thread_information = []
        for thread_index in thread_groups:
            groupby_thread = groupby_transport[groupby_transport["tid"] == thread_index]
            rdma_communication_time = 0
            rdma_communication_size = 0
            rdma_communication_wait_time = 0
            start_index = 0
            end_index = groupby_thread.size - 2
            while start_index < end_index:
                first_task_type = groupby_thread[start_index]["task_type"]
                if first_task_type == "RDMASend":
                    second_index = start_index + 1
                    third_index = start_index + 2
                    second_task_type = groupby_thread[second_index]["task_type"]
                    third_task_type = groupby_thread[third_index]["task_type"]
                    if (
                        second_task_type == "RDMASend"
                        and third_task_type == "Notify Wait"
                    ):
                        rdma_send_cost = groupby_thread[start_index]["dur"]
                        notify_record_cost = groupby_thread[second_index]["dur"]
                        notify_wait_cost = groupby_thread[third_index]["dur"]
                        rdma_communication_time += (
                            rdma_send_cost + notify_record_cost + notify_wait_cost
                        )
                        rdma_communication_wait_time += notify_wait_cost
                        rdma_communication_size += (
                            groupby_thread[start_index]["size"]
                            + groupby_thread[second_index]["size"]
                        )
                        start_index += 2
                start_index += 1
            rdma_communication_wait_time = rdma_communication_wait_time / 1e3
            rdma_communication_size = rdma_communication_size / 1e3
            rdma_communication_time = rdma_communication_time / 1e3
            rdma_bandwidth = (
                rdma_communication_size / (rdma_communication_time / 1e3)
                if rdma_communication_size
                else 0
            )
            thread_information.append(
                [
                    rdma_communication_time,
                    rdma_communication_size,
                    rdma_bandwidth,
                    rdma_communication_wait_time,
                ]
            )
        if len(thread_information) > 1:
            thread_information = np.sum(thread_information, axis=0).tolist()

        return thread_information

    def _link_info_analyse(self, hccl_detail_data):
        """analyse link info data"""
        groupby_iteration = hccl_detail_data[
            hccl_detail_data["task_type"] != "Notify Record"
        ]
        link_info_groups = np.unique(groupby_iteration["link_info"])
        link_info_information = dict()
        for link_info_index in link_info_groups:
            groupby_link_info = groupby_iteration[
                groupby_iteration["link_info"] == link_info_index
            ]
            transport_groups = np.unique(groupby_iteration["transport_type"])
            transport_information = dict()
            for transport_index in transport_groups:
                groupby_transport = groupby_link_info[
                    groupby_link_info["transport_type"] == transport_index
                ]
                if transport_index == "SDMA" and groupby_transport.size > 0:
                    groupby_sdma = groupby_transport[
                        np.isin(
                            groupby_transport["task_type"], ["Memcpy", "Reduce Inline"]
                        )
                    ][["dur", "size"]]
                    sdma_communication_time = np.sum(groupby_sdma["dur"]) * 1e-3
                    sdma_communication_size = np.sum(groupby_sdma["size"]) * 1e-3
                    sdma_bandwidth = (
                        sdma_communication_size / sdma_communication_time * 1e-3
                        if sdma_communication_time != 0
                        else 0
                    )
                    transport_information["SDMA"] = [
                        sdma_communication_time,
                        sdma_communication_size,
                        sdma_bandwidth,
                    ]
                elif transport_index == "RDMA" and groupby_transport.size > 0:
                    transport_information["RDMA"] = self._rdma_analyse(
                        groupby_transport
                    )
            link_info_information[link_info_index] = transport_information
        return link_info_information

    def _original_data_analyse(self, original_data):
        groups_steptrace = {
            model_id: np.sort(
                self._step_trace[self._step_trace["Model ID"] == model_id],
                order="Iteration ID",
            )
            for model_id in np.unique(self._step_trace["Model ID"])
        }

        hccl_pid = None
        for row in original_data:
            if (
                row.get("ph") == "M"
                and row.get("name") == "process_name"
                and row.get("args", {}).get("name") == "HCCL"
            ):
                hccl_pid = row.get("pid")
                break

        target_data = []
        for row in original_data:
            model_id = row.get("args", {}).get("model id")
            pid = row.get("pid")
            if hccl_pid == pid and row.get("ph") == "X" and model_id is not None:
                name = row.get("name")
                tid = row.get("tid")
                ts = float(row.get("ts"))
                dur = float(row.get("dur"))
                te = ts + dur
                ph = row.get("ph")
                task_type = row.get("args", {}).get("task type", "")
                src_rank = row.get("args", {}).get("src rank", 0)
                dst_rank = row.get("args", {}).get("dst rank", 0)
                if src_rank == int("0xffffffff", 16):
                    src_rank = dst_rank
                if dst_rank == int("0xffffffff", 16):
                    dst_rank = src_rank
                transport_type = row.get("args", {}).get("transport type", "")
                if transport_type == "LOCAL":
                    src_rank, dst_rank = dst_rank, src_rank
                link_info = str(src_rank) + "-" + str(dst_rank)
                size = row.get("args", {}).get("size(Byte)", 0)
                size = size if isinstance(size, int) else int(size, 16)
                steptrace = groups_steptrace.get(model_id, None)
                if steptrace is None:
                    if self.DEFAULT_MODEL_ID != model_id:
                        logger.warning(
                            "Could not find model: %s in hccl json, skip.", model_id
                        )
                    continue
                tag = np.searchsorted(
                    steptrace["Iteration End"], te * 1e-3, side="left"
                )
                iteration_id = steptrace[tag]["Iteration ID"]
                target_data.append(
                    tuple(
                        [
                            model_id,
                            iteration_id,
                            name,
                            pid,
                            tid,
                            ts,
                            te,
                            dur,
                            ph,
                            task_type,
                            link_info,
                            transport_type,
                            size,
                            -1,
                        ]
                    )
                )

        hccl_data = np.array(target_data, dtype=self._hccl_data_dtype)

        return hccl_data

    def _communication_operator_cost_analyse(self, hccl_detail_data, iteration_index):
        """analyse communication operator cost"""
        groupby_iteration = hccl_detail_data[
            hccl_detail_data["task_type"] != "Notify Record"
        ]
        tag_groups = np.unique(groupby_iteration["tag"])
        tag_information = dict()
        for tag_index in tag_groups:
            groupby_tag = groupby_iteration[groupby_iteration["tag"] == tag_index]
            link_groups = np.unique(groupby_iteration["link_info"])
            link_info_information = dict()
            for link_info_index in link_groups:
                groupby_link_info = groupby_tag[
                    groupby_tag["link_info"] == link_info_index
                ]
                transport_groups = np.unique(groupby_link_info["transport_type"])
                transport_information = dict()
                for transport_index in transport_groups:
                    groupby_transport = groupby_link_info[
                        groupby_link_info["transport_type"] == transport_index
                    ]
                    if transport_index == "SDMA":
                        groupby_sdma = groupby_transport[
                            np.isin(
                                groupby_transport["task_type"],
                                ["Memcpy", "Reduce Inline"],
                            )
                        ][["dur", "size"]]
                        sdma_communication_time = np.sum(groupby_sdma["dur"]) * 1e-3
                        sdma_communication_size = np.sum(groupby_sdma["size"]) * 1e-3
                        sdma_bandwidth = (
                            sdma_communication_size / sdma_communication_time * 1e-3
                            if sdma_communication_time != 0
                            else 0
                        )
                        transport_information["SDMA"] = [
                            sdma_communication_time,
                            sdma_communication_size,
                            sdma_bandwidth,
                        ]
                    elif transport_index == "RDMA":
                        transport_information["RDMA"] = self._rdma_analyse(
                            groupby_transport
                        )
                    link_info_information[link_info_index] = transport_information
                communication_cost = np.sum(
                    groupby_tag[groupby_tag["name"] != "Notify_Wait"]["dur"]
                )
                wait_cost = np.sum(
                    groupby_tag[groupby_tag["name"] == "Notify_Wait"]["dur"]
                )
                tag_information[tag_index] = [
                    str(iteration_index),
                    communication_cost,
                    wait_cost,
                    link_info_information,
                ]
        return tag_information
