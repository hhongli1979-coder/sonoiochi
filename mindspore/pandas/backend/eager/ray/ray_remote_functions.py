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
    if isinstance(output, pandas.Series):
        meta_data = partition.RemoteMetaData(len(output.index), 1, type(output))
    elif isinstance(output, list):
        meta_data = partition.RemoteMetaData(len(output), 1, type(output))
    elif output is None and isinstance(data, pandas.Series):
        meta_data = partition.RemoteMetaData(len(data.index), 1, type(data))
    elif output is None and isinstance(data, pandas.DataFrame):
        meta_data = partition.RemoteMetaData(len(data.index), len(data.columns), type(data))
    else:
        meta_data = partition.RemoteMetaData(len(output.index), len(output.columns), type(output))
    return output, meta_data


@ray.remote(num_returns=2)
def _remote_apply_queue(data, func_id_list):
    func_queue = ray.get([*func_id_list])
    output = data
    for func in func_queue:
        output = func(output)
    if isinstance(output, numpy.ndarray):
        meta_data = partition.RemoteMetaData(output.shape[0], output.shape[1] if output.ndim > 1 else 1, type(output))
    elif isinstance(output, pandas.Series):
        meta_data = partition.RemoteMetaData(len(output.index), 1, type(output))
    elif isinstance(output, list):
        meta_data = partition.RemoteMetaData(len(output), 1, type(output))
    elif output is None and isinstance(data, pandas.Series):
        meta_data = partition.RemoteMetaData(len(data.index), 1, type(data))
    elif output is None and isinstance(data, pandas.DataFrame):
        meta_data = partition.RemoteMetaData(len(data.index), len(data.columns), type(data))
    else:
        meta_data = partition.RemoteMetaData(len(output.index), len(output.columns), type(output))
    return output, meta_data


@ray.remote(num_returns=2)
def _remote_groupby_apply_func(data, func, keys_data, *args, **kwargs):
    output = func(data, keys_data)
    if isinstance(output, pandas.Series):
        meta_data = partition.RemoteMetaData(len(output.index), 1, type(output))
    elif isinstance(output, list):
        meta_data = partition.RemoteMetaData(len(output), 1, type(output))
    else:
        meta_data = partition.RemoteMetaData(len(output.index), len(output.columns), type(output))
    return output, meta_data


@ray.remote(num_returns=2)
def _remote_mask(data, row_indices, column_indices):
    if isinstance(data, pandas.Series) or column_indices is None:
        output = data.iloc[row_indices]
    elif row_indices is None:
        output = data.iloc[:, column_indices]
    elif isinstance(data, list):
        output = data[row_indices]
    else:
        output = data.iloc[row_indices, column_indices]
    if isinstance(output, pandas.Series):
        meta_data = partition.RemoteMetaData(len(output.index), 1, type(output))
    elif isinstance(output, list):
        meta_data = partition.RemoteMetaData(len(output), 1, type(output))
    else:
        meta_data = partition.RemoteMetaData(len(output.index), len(output.columns), type(output))
    return output, meta_data


@ray.remote(num_returns=2)
def _remote_set_index(data, labels):
    data.index = labels
    if isinstance(data, pandas.Series):
        meta_data = partition.RemoteMetaData(len(data.index), 1, type(data))
    elif isinstance(data, list):
        meta_data = partition.RemoteMetaData(len(data), 1, type(data))
    else:
        meta_data = partition.RemoteMetaData(len(data.index), len(data.columns), type(data))
    return data, meta_data


@ray.remote(num_returns=2)
def _remote_squeeze(data, axis):
    if axis == None or axis == 1 and len(data.columns) == 1:
        output = data.squeeze(axis=1)
    elif axis == None or axis == 0 and len(data.index) == 1:
        output = data.squeeze(axis=0)
    else:
        output = data
    if isinstance(output, pandas.Series):
        meta_data = partition.RemoteMetaData(len(output.index), 1, type(output))
    elif isinstance(output, list):
        meta_data = partition.RemoteMetaData(len(output), 1, type(output))
    else:
        meta_data = partition.RemoteMetaData(len(output.index), len(output.columns), type(output))
    return output, meta_data


#-------------------------------
# Multiple data remote functions
#-------------------------------
@ray.remote(num_returns=2)
def _remote_map_axis(data_id_list, func, axis):
    data_list = ray.get([*data_id_list])
    if len(data_list) > 0 and type(data_list[0]) == list:
        axis_df = [d for d in data_list]
    else:
        axis_df = pandas.concat(data_list, axis=axis)
    output = func(axis_df)
    if isinstance(output, pandas.Series):
        meta_data = partition.RemoteMetaData(len(output.index), 1, type(output))
    elif isinstance(output, list):
        meta_data = partition.RemoteMetaData(len(output), 1, type(output))
    else:
        meta_data = partition.RemoteMetaData(len(output.index), len(output.columns), type(output))
    return output, meta_data


@ray.remote(num_returns=2)
def _remote_concat_axis(data_id_list, axis):
    data_list = ray.get([*data_id_list])
    if len(data_list) > 0 and type(data_list[0]) == list:
        output = []
        [output.extend(d) for d in data_list]
    else:
        output = pandas.concat(data_list, axis=axis)
    if isinstance(output, pandas.Series):
        meta_data = partition.RemoteMetaData(len(output.index), 1, type(output))
    elif isinstance(output, list):
        meta_data = partition.RemoteMetaData(len(output), 1, type(output))
    else:
        meta_data = partition.RemoteMetaData(len(output.index), len(output.columns), type(output))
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
    if isinstance(output, pandas.Series):
        meta_data = partition.RemoteMetaData(len(output.index), 1, type(output))
    elif isinstance(output, list):
        meta_data = partition.RemoteMetaData(len(output), 1, type(output))
    else:
        meta_data = partition.RemoteMetaData(len(output.index), len(output.columns), type(output))
    return output, meta_data
