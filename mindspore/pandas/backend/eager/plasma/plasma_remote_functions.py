import pandas
import pickle

def _remote_apply_func(client, data_id, func_id, *args, **kwargs):
    values = client.get([data_id, func_id])
    data = pickle.loads(values[0])
    func = pickle.loads(values[1])
    output = func(data)
    return output


#TODO: combine _remote_groupby_apply_func and _remote_apply_func by passing key_data_id as args
def _remote_groupby_apply_func(client, data_id, func_id, keys_data_id, *args, **kwargs):
    values = client.get([data_id, func_id, keys_data_id])
    data = pickle.loads(values[0])
    func = pickle.loads(values[1])
    key_data = pickle.loads(values[2])
    output = func(data, key_data)
    return output


def _remote_mask(client, data_id, row_indices, column_indices):
    values = client.get([data_id])
    data = pickle.loads(values[0])
    new_data = data.iloc[row_indices, column_indices]
    return new_data


def _remote_concat_axis(client, data_id_list, axis):
    num_data = len(data_id_list)
    values = client.get([*data_id_list])

    data_list = []
    for v in values:
        data_list.append(pickle.loads(v))

    output = pandas.concat(data_list, axis=axis)
    return output


def _remote_map_axis(client, data_id_list, func_id, axis):
    num_data = len(data_id_list)
    values_serial = client.get([*data_id_list, func_id])

    values = []
    for v in values_serial:
        values.append(pickle.loads(v))

    axis_df = pandas.concat(values[:-1], axis=axis)
    func = values[-1]
    output = func(axis_df)
    return output
