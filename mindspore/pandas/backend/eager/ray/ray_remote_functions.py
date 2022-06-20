# Copyright 2021-2022 Huawei Technologies Co., Ltd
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
import numpy
import pandas
import ray
import mindspore.pandas.backend.eager.ds_partition as partition

#-------------------------------
# Single data remote functions
#-------------------------------
@ray.remote(num_returns=2)
def _remote_apply_func(data, func, *args, **kwargs):
    output = func(data, *args, **kwargs)
    if output is None:
        meta_data = partition.RemoteMetaData.create_meta_data(data)
    else:
        meta_data = partition.RemoteMetaData.create_meta_data(output)
    return output, meta_data


@ray.remote(num_returns=2)
def _remote_apply_queue(data, func_id_list, **kwargs):
    func_queue = ray.get([*func_id_list])
    output = data
    for func in func_queue:
        output = func(output, **kwargs)
    if output is None:
        meta_data = partition.RemoteMetaData.create_meta_data(data)
    else:
        meta_data = partition.RemoteMetaData.create_meta_data(output)
    return output, meta_data


@ray.remote(num_returns=2)
def _remote_groupby_apply_func(data, func, keys_data, *args, **kwargs):
    output = func(data, keys_data)
    meta_data = partition.RemoteMetaData.create_meta_data(output)
    return output, meta_data


@ray.remote(num_returns=2)
def _remote_mask(data, row_indices, column_indices, is_series=False):
    if isinstance(data, pandas.Series) or column_indices is None:
        output = data.iloc[row_indices]
    elif row_indices is None:
        output = data.iloc[:, column_indices]
    elif isinstance(data, list):
        output = data[row_indices]
    else:
        output = data.iloc[row_indices, column_indices]
    output_shape = output.shape
    if is_series and len(output_shape) > 1 and output_shape[1] == 1:
        output = output.squeeze("columns")
    meta_data = partition.RemoteMetaData.create_meta_data(output)
    return output, meta_data


@ray.remote(num_returns=2)
def _remote_set_index(data, labels):
    data.index = labels
    meta_data = partition.RemoteMetaData.create_meta_data(data)
    return data, meta_data


@ray.remote(num_returns=2)
def _remote_squeeze(data, axis):
    if axis == None or axis == 1 and len(data.columns) == 1:
        output = data.squeeze(axis=1)
    elif axis == None or axis == 0 and len(data.index) == 1:
        output = data.squeeze(axis=0)
    else:
        output = data
    meta_data = partition.RemoteMetaData.create_meta_data(output)
    return output, meta_data


#-------------------------------
# Multiple data remote functions
#-------------------------------
@ray.remote(num_returns=2)
def _remote_map_axis(data_id_list, func, axis, concat_axis):
    data_list = ray.get([*data_id_list])
    if len(data_list) > 0 and isinstance(data_list[0], (pandas.Series, pandas.DataFrame)):
        if concat_axis == 0:
            axis_df = pandas.concat([part for part in data_list], axis=axis)
        else:
            axis_df = pandas.concat([part.T for part in data_list], axis=axis)
    else:
        axis_df = [d for d in data_list]
    output = func(axis_df)
    if numpy.isscalar(output):
        meta_data = None
    else:
        meta_data = partition.RemoteMetaData.create_meta_data(output)
    return output, meta_data


@ray.remote(num_returns=2)
def _remote_concat_axis(data_id_list, axis):
    data_list = ray.get([*data_id_list])
    if len(data_list) > 0 and type(data_list[0]) == list:
        output = []
        [output.extend(d) for d in data_list]
    else:
        output = pandas.concat(data_list, axis=axis)
    meta_data = partition.RemoteMetaData.create_meta_data(output)
    return output, meta_data


@ray.remote(num_returns=2)
def _remote_concat_segments(data_id_list, axis, range_dict):
    data_list = ray.get([*data_id_list])
    segments = []
    start_idx = list(range_dict.items())[0][0]
    is_list = isinstance(data_list[0], list)
    for idx, data_slice in range_dict.items():
        if axis == 0:
            if is_list:
                segments.append(data_list[idx - start_idx][data_slice])
            else:
                segments.append(data_list[idx - start_idx].iloc[data_slice])
        else:
            segments.append(data_list[idx - start_idx].iloc[:, data_slice])
    if is_list:
        output = segments
    else:
        output = pandas.concat(segments, axis=axis)
    meta_data = partition.RemoteMetaData.create_meta_data(output)
    return output, meta_data
