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
"""msprof data generate model"""
import fnmatch
import os

import pandas as pd


class AscendMsprofDataGenerator:
    """Generate ascend data from files."""

    def __init__(self, source_path):
        self.source_path = source_path
        self.df_op_summary = None
        self.df_op_statistic = None
        self.df_steptrace = None

    @staticmethod
    def find_files(directory, pattern):
        for root, _, files in os.walk(directory):
            files.sort(key=lambda x: os.path.getctime(os.path.join(directory, x)))
            for basename in files:
                if fnmatch.fnmatch(basename, pattern):
                    filename = os.path.join(root, basename)
                    yield filename

    def parse(self):
        """read msprof data generate DataFrame data"""

        op_summary = []
        for op_summary_file in self.find_files(self.source_path, 'op_summary*.csv'):
            op_summary.append(pd.read_csv(op_summary_file))

        self.df_op_summary = pd.concat(op_summary, ignore_index=True)
        self.df_op_summary['Model ID'] = pd.to_numeric(self.df_op_summary['Model ID'], errors='coerce').astype('Int64')
        self.df_op_summary['Task ID'] = pd.to_numeric(self.df_op_summary['Task ID'], errors='coerce').astype('Int64')
        self.df_op_summary['Stream ID'] = pd.to_numeric(self.df_op_summary['Stream ID'], errors='coerce').astype(
            'Int64')
        self.df_op_summary['Infer ID'] = pd.to_numeric(self.df_op_summary['Infer ID'], errors='coerce').astype('Int64')
        self.df_op_summary['Task Start Time'] = self.df_op_summary['Task Start Time'] * 1e-6
        self.df_op_summary['Task Duration(us)'] = self.df_op_summary['Task Duration(us)'] * 1e-3
        self.df_op_summary['Task Wait Time(us)'] = self.df_op_summary['Task Wait Time(us)'] * 1e-3
        self.df_op_summary['aicore_time(us)'] = self.df_op_summary['aicore_time(us)'] * 1e-3
        self.df_op_summary = self.df_op_summary.rename(columns={
            'Task Duration(us)': 'Task Duration',
            'Task Wait Time(us)': 'Task Wait Time',
            'aicore_time(us)': 'aicore_time'
        })

        op_statistic = []
        for op_statistic_file in self.find_files(self.source_path, 'op_statistic*.csv'):
            op_statistic.append(pd.read_csv(op_statistic_file))
        self.df_op_statistic = pd.concat(op_statistic, ignore_index=True)
        self.df_op_statistic['Total Time(us)'] = self.df_op_statistic['Total Time(us)'] * 1e-3
        self.df_op_statistic['Min Time(us)'] = self.df_op_statistic['Min Time(us)'] * 1e-3
        self.df_op_statistic['Avg Time(us)'] = self.df_op_statistic['Avg Time(us)'] * 1e-3
        self.df_op_statistic['Max Time(us)'] = self.df_op_statistic['Max Time(us)'] * 1e-3
        self.df_op_statistic = self.df_op_statistic.rename(columns={
            'Total Time(us)': 'Total Time',
            'Min Time(us)': 'Min Time',
            'Avg Time(us)': 'Avg Time',
            'Max Time(us)': 'Max Time'
        })

        self.df_steptrace = pd.DataFrame()
        for op_steptrace_file in self.find_files(self.source_path, "step_trace*.csv"):
            self.df_steptrace = pd.read_csv(op_steptrace_file)
            self.df_steptrace['Iteration ID'] = pd.to_numeric(self.df_steptrace['Iteration ID'],
                                                              errors='coerce').astype('Int64')
            self.df_steptrace['FP Start'] = self.df_steptrace['FP Start'] * 1e-3
            self.df_steptrace['BP End'] = self.df_steptrace['BP End'] * 1e-3
            self.df_steptrace['Iteration End'] = self.df_steptrace['Iteration End'] * 1e-3
            self.df_steptrace['Iteration Time(us)'] = self.df_steptrace['Iteration Time(us)'] * 1e-3
            self.df_steptrace['FP to BP Time(us)'] = self.df_steptrace['FP to BP Time(us)'] * 1e-3
            self.df_steptrace['Iteration Refresh(us)'] = self.df_steptrace['Iteration Refresh(us)'] * 1e-3
            self.df_steptrace['Data Aug Bound(us)'] = self.df_steptrace['Data Aug Bound(us)'] * 1e-3
            self.df_steptrace['Model ID'] = pd.to_numeric(self.df_steptrace['Model ID'], errors='coerce').astype(
                'Int64')
            self.df_steptrace = self.df_steptrace.rename(columns={
                'Iteration Time(us)': 'Iteration Time',
                'FP to BP Time(us)': 'FP to BP Time',
                'Iteration Refresh(us)': 'Iteration Refresh',
                'Data Aug Bound(us)': 'Data Aug Bound'
            })
            break

        return self.df_op_summary, self.df_op_statistic, self.df_steptrace
