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
import numpy as np

from base_viewer import BaseViewer
from mindspore import log as logger
from mindspore.profiler.common.file_manager import FileManager
from mindspore.profiler.common.profiler_context import ProfilerContext


class AscendFlopsViewer(BaseViewer):
    """
    The viewer for flops data.
    """

    flops_path = "flops_{}.txt"
    flops_summary_path = "flops_summary_{}.json"

    def __init__(self):
        super().__init__()
        self._op_summary = None
        self._launch_ops = None
        self._flops = None
        self._flops_summary = None
        self._full_kernel_name = None

        self._prof_context = ProfilerContext()
        self._output_path = self._prof_context.output_path
        self._rank_id = self._prof_context.rank_id
        self._indent = None if self._prof_context.pretty_json else 1
        self._init_paths()
        self._init_data_dtype()

    def save(self, data):
        try:
            self._check_input_data(data)
            if (
                "vector_fops" not in self._op_summary.dtype.names
                and "cube_fops" not in self._op_summary.dtype.names
            ):
                logger.warning(
                    "AscendFlopsViewer cannot find cube fops and vector fops data in the op summary."
                )
                return

            self._parse_data()
            self._write_data()
        except Exception as e:
            logger.error("Failed to save flops data: %s", e)

    def _check_input_data(self, data):
        self._op_summary = data.get("op_summary", [])
        self._launch_ops = data.get("launch_ops", [])

        if not self._op_summary or not isinstance(self._op_summary, np.ndarray):
            raise ValueError("op_summary is empty or not a numpy array")

    def _init_paths(self):
        self._flops_path = os.path.join(
            self._output_path, self.flops_path.format(dev_id=self._rank_id)
        )
        self._flops_summary_path = os.path.join(
            self._output_path, self.flops_summary_path.format(dev_id=self._rank_id)
        )

    def _init_data_dtype(self):
        self._flops_dt = np.dtype(
            [
                ("full_kernel_name", object),
                ("MFLOPs(10^6 cube)", float),
                ("GFLOPS(10^9 cube)", float),
                ("MFLOPs(10^6 vector)", float),
                ("GFLOPS(10^9 vector)", float),
            ]
        )

    def _set_full_kernel_name(self):
        self._full_kernel_name = self._op_summary["Op Name"]

        if self._launch_ops and len(self._launch_ops) != len(self._op_summary):
            logger.error(
                "launch_ops size[%d] mismatch with op_summary size[%d]",
                len(self._launch_ops),
                len(self._op_summary),
            )
            self._launch_ops = []

        for index, launch_op in enumerate(self._launch_ops):
            if not launch_op:
                continue
            self._full_kernel_name[index] = (
                f"{launch_op}/{self._full_kernel_name[index]}"
            )

    def _parse_data(self):
        self._flops = np.empty((len(self._op_summary)), dtype=self._flops_dt)
        self._set_full_kernel_name()

        nonzero_duration = self._op_summary["Task Duration"] != 0
        self._flops["full_kernel_name"] = self._full_kernel_name
        self._flops["MFLOPs(10^6 cube)"] = self._op_summary["cube_fops"] * 1e-6
        self._flops["GFLOPS(10^9 cube)"] = np.where(
            nonzero_duration,
            self._op_summary["cube_fops"] / self._op_summary["Task Duration"] * 1e-6,
            0,
        )
        self._flops["MFLOPs(10^6 vector)"] = self._op_summary["vector_fops"] * 1e-6
        self._flops["GFLOPS(10^9 vector)"] = (
            self._op_summary["vector_fops"] / self._op_summary["Task Duration"] * 1e-6
        )
        self._flops["GFLOPS(10^9 vector)"] = np.where(
            nonzero_duration,
            self._op_summary["vector_fops"] / self._op_summary["Task Duration"] * 1e-6,
            0,
        )

        cube_flops = 0
        vec_flops = 0
        if np.sum(self._op_summary["Task Duration"]) != 0:
            cube_flops = round(
                np.sum(self._flops["GFLOPS(10^9 cube)"])
                / np.sum(self._op_summary["Task Duration"]),
                4,
            )
            vec_flops = round(
                np.sum(self._flops["GFLOPS(10^9 vector)"])
                / np.sum(self._op_summary["Task Duration"]),
                4,
            )

        self._flops_summary = {
            "cube_FLOPs": round(float(np.sum(self._flops["MFLOPs(10^6 cube)"])), 4),
            "cube_FLOPS": cube_flops,
            "vec_FLOPs": round(float(np.sum(self._flops["MFLOPs(10^6 vector)"])), 4),
            "vec_FLOPS": vec_flops,
        }

    def _write_data(self):
        FileManager.create_csv_file(
            self._flops_path,
            self._flops.tolist(),
            self._flops_dt.names,
        )

        FileManager.create_json_file(
            self._output_path,
            self._flops_summary,
            self.flops_summary_path.format(self._rank_id),
            indent=self._indent,
        )
