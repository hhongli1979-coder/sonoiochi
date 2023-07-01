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
"""op analyse model"""


class AscendOPGenerator:
    """Generate ascend op data from DataFrame."""

    def __init__(self, df_op_summary, df_op_statistic):
        self.df_op_summary = df_op_summary
        self.df_op_statistic = df_op_statistic
        self.df_op_detail = None
        self.df_op_type = None
        self.df_aicpu_detail = None
        self.df_framework_raw = None

    @staticmethod
    def _parse_op_detail(df_op_summary):
        """
        Analyse op summary generate op detail data.

        Args:
            df_op_summary(DataFrame): op summary data.
        """

        df_task_duration = df_op_summary.loc[:, ['Op Name', 'Task Type', 'Task Duration']]
        df_op_detail = df_task_duration.groupby('Op Name').agg({'Task Duration': 'mean'})
        df_op_detail['execution_frequency'] = df_task_duration.groupby('Op Name').size()

        df_op_detail = df_op_detail.reset_index(drop=False)
        df_op_detail = df_op_detail.reindex(
            columns=['Op Name', 'Task Type', 'Task Duration', 'execution_frequency'])
        df_op_detail = df_op_detail.rename(columns={
            'Op Name': 'full_op_name',
            'Task Type': 'Task Type',
            'Task Duration': 'execution_time',
            'execution_frequency': 'execution_frequency'
        })
        return df_op_detail

    @staticmethod
    def _parse_op_type(df_op_statistic):
        """
        Analyse op statistic generate op type data.

        Args:
            df_op_statistic(DataFrame): op statistic data.
        """

        df_op_type = df_op_statistic.loc[
            df_op_statistic['Core Type'] == 'AI_CORE', ['OP Type', 'Total Time', 'Count']]
        df_op_type = df_op_type.groupby('OP Type', as_index=False).agg(
            {'Total Time': 'sum', 'Count': 'sum'})

        total = df_op_type['Total Time'].sum()
        df_op_type['percent'] = df_op_type['Total Time'].apply(lambda x: x / total * 100)
        df_op_type.sort_values(by=['percent'], ascending=False, inplace=True)

        df_op_type = df_op_type.reindex(columns=['OP Type', 'Total Time', 'Count', 'percent'])
        df_op_type = df_op_type.rename(columns={
            'OP Type': 'op_type',
            'Total Time': 'total_time',
            'Count': 'execution_frequency',
            'percent': 'percent'
        })
        return df_op_type

    @staticmethod
    def _parse_aicpu_detail(df_op_summary):
        """
        Analyse op summary generate aicpu detail data.

        Args:
            df_op_summary(DataFrame): op summary data.
        """
        df_aicpu_detail = df_op_summary.loc[
            df_op_summary['Task Type'] == 'AI_CPU', ['OP Type', 'Task Start Time', 'Task Duration',
                                                     'Task Wait Time']]
        df_aicpu_detail['serial_number'] = [i for i in range(1, len(df_aicpu_detail) + 1)]
        df_aicpu_detail['total_time'] = df_aicpu_detail['Task Duration'] + df_aicpu_detail['Task Wait Time']
        df_aicpu_detail['run_end'] = df_aicpu_detail['Task Start Time'] + df_aicpu_detail['total_time']

        df_aicpu_detail = df_aicpu_detail.reindex(
            columns=['serial_number', 'OP Type', 'total_time', 'Task Wait Time', 'Task Duration',
                     'Task Start Time', 'run_end']
        )
        df_aicpu_detail = df_aicpu_detail.rename(columns={
            'serial_number': 'serial_number',
            'OP Type': 'op_type',
            'total_time': 'total_time',
            'Task Wait Time': 'dispatch_time',
            'Task Duration': 'execution_time',
            'Task Start Time': 'run_start',
            'run_end': 'run_end'
        })
        return df_aicpu_detail

    @staticmethod
    def _parse_framework_raw(df_op_summary):
        """
        Analyse op summary generate op framework data.

        Args:
            df_op_summary(DataFrame): op summary data.
        """

        def op_info_analyse(row):
            op_info = {}
            if isinstance(row['Input Shapes'], list) and len(row['Input Shapes']) != 1 and row['Input Shapes'][0] != '':
                for i in range(len(row['Input Shapes'])):
                    op_info['Input_{}'.format(i)] = {
                        'format': row['Input Formats'][i],
                        'data_type': row['Input Data Types'][i],
                        'input Shapes': row['Input Shapes'][i]

                    }
            if isinstance(row['Output Shapes'], list) and len(row['Output Shapes']) != 1 and \
                    row['Output Shapes'][0] != '':
                for i in range(len(row['Output Shapes'])):
                    op_info['Output_{}'.format(i)] = {
                        'format': row['Output Formats'][i],
                        'data_type': row['Output Data Types'][i],
                        'output Shapes': row['Output Shapes'][i]
                    }
            return op_info

        df_framwork_raw = df_op_summary.loc[:,
                                            ['Model ID', 'Task ID', 'Stream ID', 'Op Name', 'OP Type', 'Task Type',
                                             'Block Dim', 'Input Shapes', 'Input Data Types', 'Input Formats',
                                             'Output Shapes', 'Output Data Types', 'Output Formats']]
        df_framwork_raw.drop_duplicates(subset=['Op Name'], keep='first', inplace=True, ignore_index=True)

        df_framwork_raw['op_name'] = df_framwork_raw['Op Name'].str.split('/').str[-1]
        df_framwork_raw['subgraph'] = df_framwork_raw['Op Name'].str.split('/').str[0]
        df_framwork_raw['Input Shapes'] = df_framwork_raw['Input Shapes'].str.replace('"', '').str.split(';')
        df_framwork_raw['Input Data Types'] = df_framwork_raw['Input Data Types'].str.replace('_', '').str.split(';')
        df_framwork_raw['Input Formats'] = df_framwork_raw['Input Formats'].str.replace('_', '').str.split(';')
        df_framwork_raw['Output Shapes'] = df_framwork_raw['Output Shapes'].str.replace('"', '').str.split(';')
        df_framwork_raw['Output Data Types'] = df_framwork_raw['Output Data Types'].str.replace('_', '').str.split(';')
        df_framwork_raw['Output Formats'] = df_framwork_raw['Output Formats'].str.replace('_', '').str.split(';')

        df_framwork_raw['op_info'] = df_framwork_raw.apply(op_info_analyse, axis=1)

        df_framwork_raw = df_framwork_raw.reindex(columns=[
            'Task ID', 'Stream ID', 'Block Dim', 'Op Name', 'op_name', 'OP Type', 'subgraph', 'op_info', 'Model ID',
            'Task Type'])
        df_framwork_raw = df_framwork_raw.rename(columns={
            'Task ID': 'task_id',
            'Stream ID': 'stream_id',
            'Block Dim': 'block_dim',
            'Op Name': 'full_op_name',
            'op name': 'op_name',
            'OP Type': 'op_type',
            'subgraph': 'subgraph',
            'op_info': 'op_info',
            'Model ID': 'model_id',
            'Task Type': 'kernel_type'
        })
        return df_framwork_raw

    def parse(self):
        """
        Analyse op summary op statistic generate op data.
        """

        # aicore intermediation detail
        self.df_op_detail = self._parse_op_detail(self.df_op_summary)

        # aicore intermediation type
        self.df_op_type = self._parse_op_type(self.df_op_statistic)

        # aicpu_intermediation
        self.df_aicpu_detail = self._parse_aicpu_detail(self.df_op_summary)

        # framwork_raw
        self.df_framework_raw = self._parse_framework_raw(self.df_op_summary)

    def write(self, aicore_intermediate_detail_path, aicore_intermediate_type_path, aicpu_intermediate_detail_path,
              framework_raw_path):
        """
        Write the op_intermediate_detail.csv op_intermediate_type.csv aicpu_intermediate.csv and framework_raw.csv.

        Args:
            aicore_intermediate_detail_path(str): op_intermediate_detail.csv path.
            aicore_intermediate_type_path(str): op_intermediate_type.csv path.
            aicpu_intermediate_detail_path(str): aicpu_intermediate.csv path.
            framework_raw_path: framework_raw.csv path
        """
        # aicore intermediation detail
        self.df_op_detail.to_csv(aicore_intermediate_detail_path, index=False)

        # aicore intermediation type
        self.df_op_type.to_csv(aicore_intermediate_type_path, index=False)

        # aicpu_intermediation
        self.df_aicpu_detail.to_csv(aicpu_intermediate_detail_path, index=False)

        # framwork_raw
        self.df_framework_raw.to_csv(framework_raw_path, index=False)
