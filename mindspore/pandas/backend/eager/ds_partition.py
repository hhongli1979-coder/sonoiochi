import pandas
import numpy

import mindspore.pandas as mpd

if mpd.config.concurrency == "multiprocess":
    import mindspore.pandas.backend.eager.datasystem.remote_functions as rf
    from .datasystem.scheduler import Scheduler
elif mpd.config.concurrency == "plasma":
    import mindspore.pandas.backend.eager.plasma.plasma_remote_functions as rf
    from .plasma.plasma_scheduler import PlasmaScheduler as Scheduler
elif mpd.config.concurrency == "ray":
    import mindspore.pandas.backend.eager.ray.ray_remote_functions as rf
    from .ray.ray_scheduler import RayScheduler as Scheduler
elif mpd.config.concurrency == "yr":
    import mindspore.pandas.backend.eager.yuanrong.yr_remote_functions as rf
    from .yuanrong.yr_scheduler import YrScheduler as Scheduler


class DSPartition(object):
    def __init__(self, data_id, meta_data_id, coord=None, num_rows=None, num_cols=None,
                 container_type=None, series_name=None):
        # object store ids
        self.data_id = data_id
        self.meta_data_id = meta_data_id

        # cached data
        self._num_rows = num_rows
        self._num_cols = num_cols
        self._container_type = container_type
        self._series_name = series_name

        self.coord = coord
        self.func_queue = []
        if self._container_type == pandas.DataFrame or self._container_type == pandas.Series:
            self.valid = True
        else:
            self.valid = False

    def append_func(self, func_id):
        output_partition = DSPartition(self.data_id, self.meta_data_id, coord=self.coord)
        output_partition.func_queue = self.func_queue + [func_id]
        return output_partition

    def apply_queue(self, pass_coord=False, **kwargs):
        if self.func_queue:
            if pass_coord:
                kwargs["coord"] = self.coord
            future_id, meta_data_id = Scheduler.remote(rf._remote_apply_queue, self.data_id, self.func_queue, **kwargs)
            output_partition = DSPartition(future_id, meta_data_id, coord=self.coord)
            return output_partition
        else:
            return DSPartition(self.data_id, self.meta_data_id, self.coord)

    def _check_apply_queue_internal(self):
        if self.func_queue:
            self.data_id, self.meta_data_id = Scheduler.remote(rf._remote_apply_queue, self.data_id, self.func_queue)
            self.func_queue.clear()

    def apply(self, apply_func_id, *args, **kwargs):
        self._check_apply_queue_internal()
        future_id, meta_data_id = Scheduler.remote(rf._remote_apply_func, self.data_id, apply_func_id, *args, **kwargs)
        output_partition = DSPartition(future_id, meta_data_id, coord=self.coord)
        return output_partition

    def get(self):
        self._check_apply_queue_internal()
        values = Scheduler.get(self.data_id)
        data = values[0]
        return data

    @classmethod
    def put(cls, data, coord=None, num_rows=None, num_cols=None, container_type=None, series_name=None):
        if isinstance(data, pandas.DataFrame):
            if '__unsqueeze_series__' in data.index:
                data = data.T
            if '__unsqueeze_series__' in data.columns:
                container_type = pandas.Series

        if isinstance(data, pandas.Series):
            container_type = pandas.Series
            if data.name is None:
                data = data.to_frame('__unsqueeze_series__')
            else:
                data = data.to_frame()

        if num_rows is None and not numpy.isscalar(data):
            num_rows = len(data)

        if num_cols is None:
            if hasattr(data, "columns"):
                num_cols = len(data.columns)
            else:
                num_cols = 0

        data_id = Scheduler.put(data)
        return DSPartition(data_id, None, coord=coord, num_rows=num_rows, num_cols=num_cols,
                           container_type=container_type)

    def group_apply(self, apply_func_id, keys_data_id):
        self._check_apply_queue_internal()
        future_id, meta_data_id = Scheduler.remote(rf._remote_groupby_apply_func, self.data_id, apply_func_id,
                                                   keys_data_id)
        output_partition = DSPartition(future_id, meta_data_id, coord=self.coord)
        return output_partition

    @property
    def index(self):
        return self.get().index

    @property
    def columns(self):
        d = self.get()
        if type(d) == list:
            return 1
        elif self.container_type is pandas.Series:
            return None
        else:
            return self.get().columns

    def mask(self, row_indices, column_indices, is_series=False):
        self._check_apply_queue_internal()
        num_rows, num_cols = self.num_rows, self.num_cols
        if not isinstance(row_indices, slice):
            num_rows = len(row_indices)
        if not isinstance(column_indices, slice):
            num_cols = len(column_indices)
        future_id, meta_data_id = Scheduler.remote(rf._remote_mask, self.data_id, row_indices, column_indices,
                                                   is_series)
        output_partition = DSPartition(future_id, meta_data_id, self.coord, num_rows, num_cols)
        return output_partition

    def set_index(self, labels):
        self._check_apply_queue_internal()
        self.data_id, self.meta_data_id = Scheduler.remote(rf._remote_set_index, self.data_id, labels)

    def _get_meta_data(self):
        self._check_apply_queue_internal()
        try:
            if mpd.config.concurrency == "yr":
                meta_data = Scheduler.get(self.meta_data_id, meta=True)[0]
            else:
                meta_data = Scheduler.get(self.meta_data_id)[0]
            self._num_rows = meta_data.num_rows
            self._num_cols = meta_data.num_cols
            self._container_type = meta_data.container_type
            self._series_name = meta_data.series_name
        except:
            if mpd.config.concurrency == "yr":
                data = Scheduler.get(self.data_id, meta=True)[0]
            else:
                data = Scheduler.get(self.data_id)[0]
            self._num_rows = len(data.index) if not isinstance(data, list) else len(data)
            self._num_cols = len(data.columns) if not isinstance(data, pandas.Series) else 1
            self._container_type = type(data)
            self._series_name = None
            if self._container_type is pandas.Series:
                self._series_name = data.name

    @property
    def num_rows(self):
        if self._num_rows is None:
            self._get_meta_data()
        return self._num_rows

    @property
    def num_cols(self):
        if self._num_cols is None:
            self._get_meta_data()
        return self._num_cols

    @property
    def container_type(self):
        if self._container_type is None:
            self._get_meta_data()
        return self._container_type

    @property
    def name(self):
        if self._container_type is None:
            self._get_meta_data()
        if self._container_type is pandas.Series:
            return self._series_name
        else:
            return None

    def squeeze(self, axis):
        self._check_apply_queue_internal()
        future_id, meta_data_id = Scheduler.remote(rf._remote_squeeze, self.data_id, axis)
        output_partition = DSPartition(future_id, meta_data_id, coord=self.coord)
        return output_partition

    def update(self, new_part):
        self.data_id = new_part.data_id
        self.meta_data_id = new_part.meta_data_id
        self.coord = new_part.coord
        self._num_cols = None
        self._num_rows = None
        self._container_type = None


class RemoteMetaData(object):
    def __init__(self, num_rows, num_cols, container_type, series_name=None):
        self.num_rows = num_rows
        self.num_cols = num_cols
        self.container_type = container_type
        self.series_name = series_name

    @classmethod
    def create_meta_data(cls, data):
        if isinstance(data, numpy.ndarray):
            meta_data = RemoteMetaData(data.shape[0], data.shape[1] if data.ndim > 1 else 1, type(data))
        elif isinstance(data, pandas.Series):
            meta_data = RemoteMetaData(len(data.index), 1, type(data), data.name)
        elif isinstance(data, list):
            meta_data = RemoteMetaData(len(data), 1, type(data))
        elif numpy.isscalar(data):
            meta_data = RemoteMetaData(1, 1, type(data))
        else:
            meta_data = RemoteMetaData(len(data.index), len(data.columns), type(data))
        return meta_data
