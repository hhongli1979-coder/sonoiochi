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
"""hccl analyse model"""
import fnmatch
import os

import pandas as pd


def find_files(directory, pattern):
    for root, _, files in os.walk(directory):
        files.sort(key=lambda x: os.path.getmtime(os.path.join(directory, x)))
        for basename in files:
            if fnmatch.fnmatch(basename, pattern):
                filename = os.path.join(root, basename)
                yield filename


class AscendHCCLGenerator:
    """Generate ascend hccl data from files."""

    def __init__(self, source_path):
        self.df_hccl_row = None
        hccl_data = []
        for hccl_file in find_files(source_path, "hccl_*.json"):
            df = pd.read_json(hccl_file)
            df['Iteration ID'] = int(hccl_file.split('_')[-1].split('.')[0])
            hccl_data.append(df)

        self.df_hccl_data = pd.concat(hccl_data)

    def parse(self):
        """Analyse the original hccl data generator hccl data."""
        df_hccl_data = self.df_hccl_data.loc[self.df_hccl_data['ph'] == 'X', :].reset_index(drop=True)
        df_args = pd.json_normalize(df_hccl_data['args'])
        df_hccl_data = pd.concat([df_hccl_data.drop('args', axis=1), df_args], axis=1)

        df_hccl_data.loc[df_hccl_data['src rank'] == int('0xffffffff', 16), 'src rank'] = df_hccl_data.loc[
            df_hccl_data['src rank'] == int('0xffffffff', 16), 'dst rank']
        df_hccl_data.loc[df_hccl_data['dst rank'] == int('0xffffffff', 16), 'dst rank'] = df_hccl_data.loc[
            df_hccl_data['dst rank'] == int('0xffffffff', 16), 'src rank']

        df_hccl_data['src rank'] = df_hccl_data['src rank'].astype(str)
        df_hccl_data['dst rnak'] = df_hccl_data['dst rank'].astype(str)

        df_hccl_data['link info'] = df_hccl_data['src rank'] + '-' + df_hccl_data['dst rank']

        df_hccl_abstract_data = df_hccl_data.loc[df_hccl_data['tid'] >= 100, :].reset_index(drop=True)
        df_hccl_detail_data = df_hccl_data.loc[df_hccl_data['tid'] < 100, :].reset_index(drop=True)

        df_hccl_abstract_data['te'] = df_hccl_abstract_data['ts'] + df_hccl_abstract_data['dur']

        merged_df = pd.merge(df_hccl_detail_data, df_hccl_abstract_data.loc[:, ['name', 'ts', 'te', 'Iteration ID']],
                             on='Iteration ID')
        result_df = merged_df.loc[(merged_df['ts_x'] >= merged_df['ts_y']) & (merged_df['ts_x'] <= merged_df['te'])]
        result_df = result_df.drop(['ts_y', 'te'], axis=1)
        df_hccl_detail_data = result_df.rename(columns={'namx_x': 'name', 'name_y': 'tag'})

        def cost_time(group):
            communication_cost = group.loc[group['name'] != 'Notify_Wait']
            wait_cost = group.loc[group['name'] == 'Notify_Wait', 'dur'].sum()
            return pd.Series({'communication_cost': communication_cost, 'wait_cost': wait_cost})

        df_hccl_row = df_hccl_data.groupby('Iteration ID', as_index=False).apply(cost_time)
        df_hccl_row = df_hccl_row.reset_index(drop=True)
        df_hccl_row.index += 1

        se_link_info = dict()
        for iteration in df_hccl_detail_data.groupby('Iteration ID'):
            iteration_index, df_groupby_iteration = iteration
            link_info_information = dict()
            for link_info in df_groupby_iteration.groupby('link info'):
                link_info_index, df_groupby_link_info = link_info
                transport_information = dict()
                for transport in df_groupby_link_info.groupby('transport types'):
                    transport_index, df_groupby_transport = transport
                    df_groupby_transport.drop(
                        df_groupby_transport[df_groupby_transport['task type'] == 'Notify Record'].index)
                    if transport_index == 'SDMA':
                        sdma_communication_time, sdma_communication_size = df_groupby_transport.loc[
                            (df_groupby_transport['task type'] == 'Memcpy') | (
                                df_groupby_transport['task typ'] == 'Reduce Inline'), ['dur', 'size(Byte)']].sum()
                        sdma_communication_time = sdma_communication_time * 1e-3
                        sdma_communication_size = sdma_communication_size * 1e-3
                        if sdma_communication_size:
                            sdma_bandwidth = sdma_communication_size / sdma_communication_time * 1e-3
                        else:
                            sdma_bandwidth = 0
                        transport_information['SDMA'] = [sdma_communication_time, sdma_communication_size,
                                                         sdma_bandwidth]
                    elif transport_index == 'RDMA':
                        transport_information['RDMA'] = ''
                link_info_information[link_info_index] = transport_information
            se_link_info[iteration_index] = link_info_information

        se_link_info = pd.Series(se_link_info)
        df_hccl_row['link_info'] = se_link_info

        se_communication_operatior_cost = dict()
        for iteration in df_hccl_detail_data.groupby('Iteration ID'):
            iteration_index, df_groupby_iteration = iteration
            tag_information = dict()
            for tag in df_hccl_detail_data.groupby('tag'):
                tag_index, df_groupby_tag = tag
                link_info_information = dict()
                for link_info in df_groupby_tag.groupby('link info'):
                    link_info_index, df_groupby_link_info = link_info
                    transport_information = dict()
                    for transport in df_groupby_link_info.groupby('transport type'):
                        transport_index, df_groupby_transport = transport
                        df_groupby_transport.drop(
                            df_groupby_transport[df_groupby_transport['task type'] == 'Notify Record'].index)
                        if transport_index == 'SDMA':
                            sdma_communication_time, sdma_communication_size = df_groupby_transport.loc[
                                (df_groupby_transport['task type'] == 'Memcpy') | (
                                    df_groupby_transport['task typ'] == 'Reduce Inline'), ['dur', 'size(Byte)']].sum()
                            sdma_communication_size = sdma_communication_size * 1e-3
                            sdma_bandwidth = sdma_communication_size / sdma_communication_time * 1e-3 if \
                                sdma_communication_time != 0 else 0
                            transport_information['SDMA'] = [sdma_communication_time, sdma_communication_size,
                                                             sdma_bandwidth]
                        elif transport_index == 'RDMA':
                            transport_information['RDMA'] = ''
                        link_info_information[link_info_index] = transport_information
                    communication_cost = df_groupby_tag.loc[df_groupby_tag['name'] != 'Notify_Wait', 'dur'].sum()
                    wait_cost = df_groupby_tag.loc[df_groupby_tag['name'] == 'Notify_Wait', 'dur'].sum()
                    tag_information[tag_index.split('/')[-1]] = [str(iteration_index), communication_cost, wait_cost,
                                                                 link_info_information]
                se_communication_operatior_cost[iteration_index] = tag_information

        se_communication_operatior_cost = pd.Series(se_communication_operatior_cost)
        df_hccl_row['communication_operator_cost'] = se_communication_operatior_cost
        self.df_hccl_row = df_hccl_row

    def write(self, hccl_raw_path):
        """
        Write the flops.csv and flops_summary.json

        Args:
            hccl_raw_path(str): hccl_raw.csv path.
        """
        self.df_hccl_row.to_csv(hccl_raw_path)
