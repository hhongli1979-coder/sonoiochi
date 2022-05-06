# Copyright 2022 Huawei Technologies Co., Ltd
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
import yr
import mindspore.pandas.backend.eager.ds_partition as partition

def check_args(args):
    mod_args = []
    for arg in args:
        if isinstance(arg, tuple) and arg[0] == 'mpd_data':
            arg = arg[1]
        mod_args.append(arg)
    return mod_args


def check_kwargs(kwargs):
    mod_kwargs = {}
    for key in kwargs.keys():
        value = kwargs[key]
        if isinstance(value, tuple) and value[0] == 'mpd_data':
            value = value[1]
        mod_args[key] = value
    return mod_kwargs


#-------------------------------
# Single data remote functions
#-------------------------------
@yr.invoke
def _remote_apply_func(data, func, *args, **kwargs):
    if isinstance(data, tuple) and data[0] == 'mpd_data':
        data = data[1]
    args = check_args(args)
    kwargs = check_kwargs(kwargs)
    output = func(data, *args, **kwargs)
    if output is None:
        meta_data = partition.RemoteMetaData.create_meta_data(data)
    else:
        meta_data = partition.RemoteMetaData.create_meta_data(output)
    return "mpd_data", output, meta_data


@yr.invoke
def _remote_apply_queue(data, func_id_list):
    if isinstance(data, tuple) and data[0] == 'mpd_data':
        data = data[1]
    func_queue = yr.get([*func_id_list])
    if not isinstance(func_queue, list):
        func_queue = [func_queue]
    output = data
    for func in func_queue:
        output = func(output)
    if output is None:
        meta_data = partition.RemoteMetaData.create_meta_data(data)
    else:
        meta_data = partition.RemoteMetaData.create_meta_data(output)
    return "mpd_data", output, meta_data


@yr.invoke
def _remote_groupby_apply_func(data, func, keys_data, *args, **kwargs):
    if isinstance(data, tuple) and data[0] == 'mpd_data':
        data = data[1]
    if isinstance(keys_data, tuple) and keys_data[0] == 'mpd_data':
        keys_data = keys_data[1]
    args = check_args(args)
    kwargs = check_kwargs(kwargs)
    output = func(data, keys_data)
    meta_data = partition.RemoteMetaData.create_meta_data(output)
    return "mpd_data", output, meta_data


@yr.invoke
def _remote_mask(data, row_indices, column_indices, is_series=False):
    if isinstance(data, tuple) and data[0] == 'mpd_data':
        data = data[1]
    if isinstance(data, pandas.Series) or column_indices is None:
        output = data.iloc[row_indices]
    elif row_indices is None:
        output = data.iloc[:, column_indices]
    elif isinstance(data, list):
        output = data[row_indices]
    else:
        output = data.iloc[row_indices, column_indices]
    if is_series and len(output.shape) > 1 and output.shape[1] == 1:
        output = output.squeeze()
    meta_data = partition.RemoteMetaData.create_meta_data(output)
    return "mpd_data", output, meta_data


@yr.invoke
def _remote_set_index(data, labels):
    if isinstance(data, tuple) and data[0] == 'mpd_data':
        data = data[1]
    data.index = labels
    meta_data = partition.RemoteMetaData.create_meta_data(data)
    return "mpd_data", data, meta_data


@yr.invoke
def _remote_squeeze(data, axis):
    if isinstance(data, tuple) and data[0] == 'mpd_data':
        data = data[1]
    if axis == None or axis == 1 and len(data.columns) == 1:
        output = data.squeeze(axis=1)
    elif axis == None or axis == 0 and len(data.index) == 1:
        output = data.squeeze(axis=0)
    else:
        output = data
    meta_data = partition.RemoteMetaData.create_meta_data(output)
    return "mpd_data", output, meta_data


#-------------------------------
# Multiple data remote functions
#-------------------------------
@yr.invoke
def _remote_map_axis(data_id_list, func, axis):
    value_list = yr.get([*data_id_list])
    data_list = []
    for v in value_list:
        if isinstance(v, tuple) and v[0] == 'mpd_data':
            data_list.append(v[1])
        elif isinstance(v, pandas.Series) or isinstance(v, pandas.DataFrame):
            data_list.append(v)
    if len(data_list) > 0 and type(data_list[0]) == list:
        axis_df = [d for d in data_list]
    else:
        axis_df = pandas.concat(data_list, axis=axis)
    output = func(axis_df)
    meta_data = partition.RemoteMetaData.create_meta_data(output)
    return "mpd_data", output, meta_data


@yr.invoke
def _remote_concat_axis(data_id_list, axis):
    value_list = yr.get([*data_id_list])
    data_list = []
    for v in value_list:
        if isinstance(v, tuple) and v[0] == 'mpd_data':
            data_list.append(v[1])
        elif isinstance(v, pandas.Series) or isinstance(v, pandas.DataFrame):
            data_list.append(v)
    if len(data_list) > 0 and type(data_list[0]) == list:
        output = []
        [output.extend(d) for d in data_list]
    else:
        output = pandas.concat(data_list, axis=axis)
    meta_data = partition.RemoteMetaData.create_meta_data(output)
    return "mpd_data", output, meta_data


@yr.invoke
def _remote_concat_segments(data_id_list, axis, range_dict):
    value_list = yr.get([*data_id_list])
    data_list = []
    for v in value_list:
        if isinstance(v, tuple) and v[0] == 'mpd_data':
            data_list.append(v[1])
        elif isinstance(v, pandas.Series) or isinstance(v, pandas.DataFrame):
            data_list.append(v)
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
    return "mpd_data", output, meta_data
