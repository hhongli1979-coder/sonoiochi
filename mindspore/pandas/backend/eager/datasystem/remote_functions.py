import cloudpickle as pickle
import numpy
import pandas
import mindspore.pandas.backend.eager.ds_partition as partition

#-------------------------------
# Single data remote functions
#-------------------------------
def _remote_apply_func(client, data_id, func_id, *args, **kwargs):
    status, values = client.get([data_id, func_id], 1)
    data = pickle.loads(values[0])
    func = pickle.loads(values[1])
    output = func(data)
    if isinstance(output, pandas.Series):
        meta_data = partition.RemoteMetaData(len(output.index), 1, type(output))
    else:
        meta_data = partition.RemoteMetaData(len(output.index), len(output.columns), type(output))
    return output, meta_data


def _remote_apply_queue(client, data_id, func_id_list):
    status, values_serial = client.get([data_id, *func_id_list], 1)
    values = []
    for v in values_serial:
        values.append(pickle.loads(v))
    output = values[0]
    func_queue = values[1:]
    for func in func_queue:
        output = func(output)
    if isinstance(output, numpy.ndarray):
        meta_data = partition.RemoteMetaData(output.shape[0], output.shape[1] if output.ndim > 1 else 1, type(output))
    elif isinstance(output, pandas.Series):
        meta_data = partition.RemoteMetaData(len(output.index), 1, type(output))
    else:
        meta_data = partition.RemoteMetaData(len(output.index), len(output.columns), type(output))
    return output, meta_data


#TODO: combine _remote_groupby_apply_func and _remote_apply_func by passing key_data_id as args
def _remote_groupby_apply_func(client, data_id, func_id, keys_data_id, *args, **kwargs):
    status, values = client.get([data_id, func_id, keys_data_id], 1)
    data = pickle.loads(values[0])
    func = pickle.loads(values[1])
    key_data = pickle.loads(values[2])
    output = None
    # TODO: Find out why sometime data or key_data is str('')
    if isinstance(data, pandas.DataFrame) and isinstance(key_data, pandas.DataFrame):
        output = func(data, key_data)
    if isinstance(output, pandas.Series):
        meta_data = partition.RemoteMetaData(len(output.index), 1, type(output))
    else:
        meta_data = partition.RemoteMetaData(len(output.index), len(output.columns), type(output))
    return output, meta_data


def _remote_mask(client, data_id, row_indices, column_indices, is_series=False):
    status, values = client.get([data_id], 1)
    data = pickle.loads(values[0])
    if isinstance(data, pandas.Series) or column_indices is None:
        output = data.iloc[row_indices]
    elif row_indices is None:
        output = data.iloc[:, column_indices]
    else:
        output = data.iloc[row_indices, column_indices]
    if is_series and len(output.shape) > 1 and output.shape[1] == 1:
        output = output.squeeze()
    if isinstance(output, pandas.Series):
        meta_data = partition.RemoteMetaData(len(output.index), 1, type(output))
    else:
        meta_data = partition.RemoteMetaData(len(output.index), len(output.columns), type(output))
    return output, meta_data


def _remote_set_index(client, data_id, labels):
    values = client.get([data_id], 1)
    data = pickle.loads(values[0])
    data.index = labels
    if isinstance(data, pandas.Series):
        meta_data = partition.RemoteMetaData(len(data.index), 1, type(data))
    else:
        meta_data = partition.RemoteMetaData(len(data.index), len(data.columns), type(data))
    return data, meta_data


def _remote_squeeze(client, data_id, axis):
    values = client.get([data_id], 1)
    data = pickle.loads(values[0])
    if axis == None or axis == 1 and len(data.columns) == 1:
        output = data.squeeze(axis=1)
    elif axis == None or axis == 0 and len(data.index) == 1:
        output = data.squeeze(axis=0)
    else:
        output = data
    if isinstance(output, pandas.Series):
        meta_data = partition.RemoteMetaData(len(output.index), 1, type(output))
    else:
        meta_data = partition.RemoteMetaData(len(output.index), len(output.columns), type(output))
    return output, meta_data


#-------------------------------
# Multiple data remote functions
#-------------------------------
def _remote_concat_axis(client, data_id_list, axis):
    num_data = len(data_id_list)
    status, values_serial = client.get([*data_id_list], 1)

    # sometimes has error when getting dataframe from object store.
    # TODO: Need to return errored id back to pending list.
    # The return value for error id is an empty string. 
    # Loop through all values to remove bad values.
    data_list = []
    for v_serial in values_serial:
        v = pickle.loads(v_serial)
        if isinstance(v, pandas.DataFrame) or isinstance(v, pandas.Series):
            data_list.append(v)

    output = pandas.concat(data_list, axis=axis)
    if isinstance(output, pandas.Series):
        meta_data = partition.RemoteMetaData(len(output.index), 1, type(output))
    else:
        meta_data = partition.RemoteMetaData(len(output.index), len(output.columns), type(output))
    return output, meta_data


def _remote_map_axis(client, data_id_list, func_id, axis):
    num_data = len(data_id_list)
    status, values_serial = client.get([*data_id_list, func_id], 1)
    values = []
    for v in values_serial:
        if v is not None:
            values.append(pickle.loads(v))

    data_list = []
    for v in values:
        if isinstance(v, pandas.DataFrame) or isinstance(v, pandas.Series):
            data_list.append(v)

    axis_df = pandas.concat(data_list, axis=axis)
    func = values[-1]
    output = func(axis_df)
    if isinstance(output, pandas.Series):
        meta_data = partition.RemoteMetaData(len(output.index), 1, type(output))
    else:
        meta_data = partition.RemoteMetaData(len(output.index), len(output.columns), type(output))
    return output, meta_data


def _remote_concat_segments(client, data_id_list, axis, range_dict):
    status, values_serial = client.get([*data_id_list], 1)
    data_list = []
    for v_serial in values_serial:
        v = pickle.loads(v_serial)
        if isinstance(v, pandas.DataFrame) or isinstance(v, pandas.Series):
            data_list.append(v)

    segments = []
    start_idx = list(range_dict.items())[0][0]
    for idx, data_slice in range_dict.items():
        if axis == 0:
            segments.append(data_list[idx - start_idx].iloc[data_slice])
        else:
            segments.append(data_list[idx - start_idx].iloc[:, data_slice])
    output = pandas.concat(segments, axis=axis)
    if isinstance(output, pandas.Series):
        meta_data = partition.RemoteMetaData(len(output.index), 1, type(output))
    else:
        meta_data = partition.RemoteMetaData(len(output.index), len(output.columns), type(output))
    return output, meta_data
