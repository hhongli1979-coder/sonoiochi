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
""""step analyse model"""


class AscendStepTraceGenerator:
    """Generate ascend steptrace data from DataFrame."""

    def __init__(self, df_steptrace):
        self.df_steptrace = df_steptrace
        self.df_steptrace_detail = None

    def parse(self):
        """Analyse the original steptrace data generate steptrace data."""
        df_steptrace_detail = self.df_steptrace.loc[:,
                                                    ['Iteration ID', 'Iteration End', 'Iteration Time', 'FP Start',
                                                     'BP End', 'Data Aug Bound', 'FP to BP Time', 'Iteration Refresh']]
        df_steptrace_detail['Iteration Start'] = df_steptrace_detail['Iteration End'] - df_steptrace_detail[
            'Iteration Time']

        df_steptrace_detail = df_steptrace_detail.reindex(
            columns=['Iteration ID', 'Iteration Start', 'Iteration End', 'Iteration Time', 'FP Start', 'BP End',
                     'Data Aug Bound', 'FP to BP Time', 'Iteration Refresh'])
        df_steptrace_detail = df_steptrace_detail.rename(
            columns={
                'Iteration ID': 'step_num',
                'Iteration Start': 'start_point',
                'Iteration End': 'end_point',
                'Iteration Time': 'total',
                'FP Start': 'fp_point',
                'BP End': 'bp_point',
                'Data Aug Bound': 'iteration_interval',
                'FP to BP Time': 'fp_and_bp',
                'Iteration Refresh': 'tail'
            }
        )
        self.df_steptrace_detail = df_steptrace_detail

    def write(self, step_trace_intermediate_file_path):
        """
        Write the flops.csv and flops_summary.json

        Args:
            step_trace_intermediate_file_path(str): step_trace_raw.csv path.

        """
        self.df_steptrace_detail.to_csv(step_trace_intermediate_file_path, index=False)
