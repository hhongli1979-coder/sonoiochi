import pandas
import ray

@ray.remote
def _remote_apply_func(data, func, *args, **kwargs):
    output = func(data)
    return output


@ray.remote
def _remote_groupby_apply_func(data, func, keys_data, *args, **kwargs):
    output = func(data, keys_data)
    return output


@ray.remote
def _remote_mask(data, row_indices, column_indices):
    new_data = data.iloc[row_indices, column_indices]
    return new_data


@ray.remote
def _remote_map_axis(data_id_list, func, axis):
    data_list = ray.get([*data_id_list])
    axis_df = pandas.concat(data_list, axis=axis)
    output = func(axis_df)
    return output
    

@ray.remote
def _remote_concat_axis(data_id_list, axis):
    data_list = ray.get([*data_id_list])
    output = pandas.concat(data_list, axis=axis)
    return output