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
"""fp bp and is_training_mode_flag analyse model"""
import json
import logging
import os
import stat
from collections import defaultdict

import pandas as pd
from mindspore.profiler.common.exceptions.exceptions import ProfilerIOException


class AscendFPBPGenerator:
    """Generate ascend fp bp data from DataFrame."""

    def __init__(self, df_op_summary, df_steptrace):
        self.df_op_summary = df_op_summary
        self.df_steptrace = df_steptrace
        self.points = None

    def parse(self):
        """Analyse the op_summary and steptrace data generate fpbp data."""
        df_op_name = self.df_op_summary.loc[:, ['Model ID', 'Op Name', 'Task Start Time']]
        df_steptrace = self.df_steptrace.loc[:, ['FP Start', 'BP End', 'Model ID']]

        df_steptrace = df_steptrace.dropna(subset=['FP Start', 'BP End'])
        df_steptrace = df_steptrace.groupby('Model ID', as_index=False).first()
        is_training_mode_flag = not bool(df_steptrace.empty)
        if is_training_mode_flag:
            df_fp_start_op_name = pd.merge(df_steptrace, df_op_name, left_on=['Model ID', 'FP Start'],
                                           right_on=['Model ID', 'Task Start Time'], how='inner')
            df_bp_end_op_name = pd.merge(df_steptrace, df_op_name, left_on=['Model ID', 'BP End'],
                                         right_on=['Model ID', 'Task Start Time'], how='inner')

            df_fp_start_op_name = df_fp_start_op_name.reindex(columns=['Model ID', 'FP Start', 'Op Name'])
            df_bp_end_op_name = df_bp_end_op_name.reindex(columns=['Model ID', 'BP End', 'Op Name'])

            points = defaultdict(dict)
            for _, row in df_fp_start_op_name.iterrows():
                model_id = f"model_{row['Model ID']}"
                points[model_id]['fp_start'] = row.get('Op Name', default='')
            for _, row in df_bp_end_op_name.iterrows():
                model_id = f"model_{row['Model ID']}"
                points[model_id]['fp_end'] = row.get('Op Name', default='')
                self.points = points
            return points, is_training_mode_flag
        return None, is_training_mode_flag

    def write(self, step_trace_point_info_path):
        """
        Write the flops.csv and flops_summary.json

        Args:
            step_trace_point_info_path(str): step_trace_point_info.json path.
        """
        try:
            with os.fdopen(os.open(step_trace_point_info_path,
                                   os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o660), 'w') as json_file:
                json.dump(self.points, json_file)
        except (IOError, OSError) as err:
            logging.critical('Errot occurred when write step trace point info file: %s', err)
            raise ProfilerIOException()
        if os.path.exists(step_trace_point_info_path):
            os.chmod(step_trace_point_info_path, stat.ST_MODE | stat.S_IWRITE)
