import pandas

def _remote_apply_func(client, data_id, func_id, *args, **kwargs):
    status, values = client.get([data_id, func_id], 1)
    data = values[0]
    func = values[1]
    output = func(data)
    return output


#TODO: combine _remote_groupby_apply_func and _remote_apply_func by passing key_data_id as args
def _remote_groupby_apply_func(client, data_id, func_id, keys_data_id, *args, **kwargs):
    status, values = client.get([data_id, func_id, keys_data_id], 1)
    data = values[0]
    func = values[1]
    key_data = values[2]
    output = None
    # TODO: Find out why sometime data or key_data is str('')
    if isinstance(data, pandas.DataFrame) and isinstance(key_data, pandas.DataFrame):
        output = func(data, key_data)
    return output


def _remote_mask(client, data_id, row_indices, column_indices):
    status, values = client.get([data_id], 1)
    data = values[0]
    new_data = data.iloc[row_indices, column_indices]
    return new_data


def _remote_concat_axis(client, data_id_list, axis):
    num_data = len(data_id_list)
    status, values = client.get([*data_id_list], 1)

    # sometimes has error when getting dataframe from object store.
    # TODO: Need to return errored id back to pending list.
    # The return value for error id is an empty string. 
    # Loop through all values to remove bad values.
    data_list = []
    for v in values:
        if isinstance(v, pandas.DataFrame):
            data_list.append(v)

    output = pandas.concat(data_list, axis=axis)
    return output


def _remote_map_axis(client, data_id_list, func_id, axis):
    num_data = len(data_id_list)
    status, values = client.get([*data_id_list, func_id], 1)

    # sometimes has error when getting dataframe from object store.
    # TODO: Need to return errored id back to pending list.
    # The return value for error id is an empty string. 
    # Loop through all values to remove bad values.
    data_list = []
    for v in values:
        if isinstance(v, pandas.DataFrame):
            data_list.append(v)

    axis_df = pandas.concat(data_list, axis=axis)
    func = values[-1]
    output = func(axis_df)
    return output
