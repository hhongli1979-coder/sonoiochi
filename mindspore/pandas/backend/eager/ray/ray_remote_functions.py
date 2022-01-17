import pandas
import ray
import mindspore.pandas.backend.eager.ds_partition as partition

#-------------------------------
# Single data remote functions
#-------------------------------
@ray.remote(num_returns=2)
def _remote_apply_func(data, func, *args, **kwargs):
    output = func(data)
    if isinstance(output, pandas.Series):
        meta_data = partition.RemoteMetaData(len(output.index), 1, type(output))
    else:
        meta_data = partition.RemoteMetaData(len(output.index), len(output.columns), type(output))
    return output, meta_data


@ray.remote(num_returns=2)
def _remote_groupby_apply_func(data, func, keys_data, *args, **kwargs):
    output = func(data, keys_data)
    if isinstance(output, pandas.Series):
        meta_data = partition.RemoteMetaData(len(output.index), 1, type(output))
    else:
        meta_data = partition.RemoteMetaData(len(output.index), len(output.columns), type(output))
    return output, meta_data


@ray.remote(num_returns=2)
def _remote_mask(data, row_indices, column_indices):
    output = data.iloc[row_indices, column_indices]
    if isinstance(output, pandas.Series):
        meta_data = partition.RemoteMetaData(len(output.index), 1, type(output))
    else:
        meta_data = partition.RemoteMetaData(len(output.index), len(output.columns), type(output))
    return output, meta_data


@ray.remote(num_returns=2)
def _remote_set_index(data, labels):
    data.index = labels
    if isinstance(data, pandas.Series):
        meta_data = partition.RemoteMetaData(len(data.index), 1, type(data))
    else:
        meta_data = partition.RemoteMetaData(len(data.index), len(data.columns), type(data))
    return data, meta_data

#-------------------------------
# Multiple data remote functions
#-------------------------------
@ray.remote(num_returns=2)
def _remote_map_axis(data_id_list, func, axis):
    data_list = ray.get([*data_id_list])
    axis_df = pandas.concat(data_list, axis=axis)
    output = func(axis_df)
    if isinstance(output, pandas.Series):
        meta_data = partition.RemoteMetaData(len(output.index), 1, type(output))
    else:
        meta_data = partition.RemoteMetaData(len(output.index), len(output.columns), type(output))
    return output, meta_data


@ray.remote(num_returns=2)
def _remote_concat_axis(data_id_list, axis):
    data_list = ray.get([*data_id_list])
    output = pandas.concat(data_list, axis=axis)
    if isinstance(output, pandas.Series):
        meta_data = partition.RemoteMetaData(len(output.index), 1, type(output))
    else:
        meta_data = partition.RemoteMetaData(len(output.index), len(output.columns), type(output))
    return output, meta_data
