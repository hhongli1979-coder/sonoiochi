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
"""flops analyse model"""
import json
import logging
import os
import stat

from mindspore.profiler.common.exceptions.exceptions import ProfilerIOException


class AscendFlopsGenerator:
    """Generate ascend flops data from DataFrame."""

    def __init__(self, df_op_summary):
        self.df_op_summary = df_op_summary
        self.df_flops = None
        self.df_flops_summary = None

    def parse(self):
        """Analyse the op_summary data generate flops data."""
        df_flops = self.df_op_summary.loc[:, ['Op Name', 'Task Duration', 'cube_fops', 'vector_fops']]
        df_flops = df_flops.groupby('Op Name', as_index=False).mean()

        df_flops['cube_fops'] = df_flops['cube_fops'] * 1e-6
        df_flops['vector_fops'] = df_flops['vector_fops'] * 1e-6
        df_flops['Task Duration'] = df_flops['Task Duration'] * 1e-3

        df_flops['GFLOPS(10^9 cube)'] = df_flops['cube_fops'] / df_flops['Task Duration'] * 1e-3
        df_flops['GFLOPS(10^9 vector)'] = df_flops['vector_fops'] / df_flops['Task Duration'] * 1e-3

        self.df_flops_summary = {
            'cube_FLOPs': df_flops['cube_fops'].sum(),
            'cube_FLOPS': df_flops['cube_fops'].sum() / df_flops['Task Duration'].sum() * 1e-3,
            'vector_FLOPs': df_flops['vector_fops'].sum(),
            'vector_FLOPS': df_flops['vector_fops'].sum() / df_flops['Task Duration'].sum() * 1e-3
        }

        df_flops = df_flops.reindex(
            columns=['Op Name', 'cube_fops', 'GFLOPS(10^9 cube)', 'vector_fops', 'GFLOPS(10^9 vector)'])
        df_flops = df_flops.rename(columns={
            'Op Name': 'op_full_name',
            'cube_fops': 'MFLOPs(10^6 cube)',
            'GFLOPS(10^9 cube)': 'GFLOPS(10^9 cube)',
            'vector_fops': 'MFLOPs(10^6 vector)',
            'GFLOPS(10^9 vector)': 'GFLOPS(10^9 vector)'
        })

        self.df_flops = df_flops

    def write(self, flops_path, flops_summary_path):
        """
        Write the flops.csv and flops_summary.json

        Args:
            flops_path(str): flops.csv path.
            flops_summary_path(str): flops_summary.json path.
        """
        self.df_flops.to_csv(flops_path, index=False)
        try:
            with os.fdopen(os.open(flops_summary_path,
                                   os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o660), 'w') as json_file:
                json.dump(self.df_flops_summary, json_file)
        except (IOError, OSError) as err:
            logging.critical('Errot occurred when write step trace point info file: %s', err)
            raise ProfilerIOException()
        if os.path.exists(flops_summary_path):
            os.chmod(flops_summary_path, stat.ST_MODE | stat.S_IWRITE)
