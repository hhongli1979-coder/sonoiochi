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
import copy
import pandas
from pandas._libs.lib import no_default

import mindspore.pandas as mpd
from mindspore.pandas.backend.base_frame import BaseFrame
from mindspore.pandas.backend.eager.eager_frame import EagerFrame
from . import config
from .compiler.query_plan import PlanOpMixin
import mindspore.pandas.compiler.list_factory as ff


class Parallel():
    def __init__(self, data=None, index=None, dtype=None, copy=None):
        backend_frame = data
        if type(backend_frame) in [BaseFrame, EagerFrame]:
            self.backend_frame = backend_frame
        else:
            from .compiler.query_compiler import QueryCompiler as qc
            self.backend_frame = qc.create_backend_frame(backend_frame, index=index, columns=None, dtype=dtype, copy=copy, container_type=mpd.Parallel)

        if config.mode == 'lazy':
            from .compiler.logicalplan_builder import LogicalPlanBuilder as qc
            self._qc = qc

            if backend_frame is not None:
                # Build a leaf node for this DataFrame object
                self = self._qc.leaf_series(self, self._index)
        else:
            from .compiler.query_compiler import QueryCompiler as qc
            self._qc = qc
            #if backend_frame is None:
            #    self.backend_frame = BaseFrame.create()
    @property
    def node_id(self):
        return self._node_id

    @node_id.setter
    def node_id(self, node_id):
        self._node_id = node_id

    def __repr__(self):
        #print partitions for debugging
        '''
        for row_parts in self.backend_frame.partitions:
            for part in row_parts:
                print('coord = ', part.coord)
                print(part.data)
                print('frame type = ', type(part.data))
        '''
        return self.backend_frame.values().__repr__()


    @property
    def _index(self):
        return range(20)
        #return self.backend_frame.index

    @property
    def index(self):
        if config.mode == 'lazy':
            self = mpd.run(self)
        return self._index

    @property
    def shape(self):
        return len(self.index),

    @property
    def empty(self):
        return len(self.index) == 0

    @property
    def values(self):
        if config.mode == 'lazy':
            self = mpd.run(self)
        return self.backend_frame.values()

    def map(self, fn, *kwargs):
        return self._qc.map(self, ff.map_fn(fn))

    def flat_map(self, fn, *kwargs):
        return self._qc.map(self, ff.flat_map_fn(fn))

    def filter(self, fn, *kwargs):
        return self._qc.map(self, ff.filter_fn(fn))

    def reduce(self, fn, *kwargs):
        if config.mode == 'lazy':
            return self._qc.reduce(self,ff.reduce_fn(fn))
        bf = self.backend_frame.map(ff.reduce_fn(fn))
        bf = bf.reduce(ff.reduce_fn(fn))
        return mpd.Parallel(bf)

    def reduceByKey(self, merge_fn, *kwargs):
        if config.mode == 'lazy':
            keyby_fn = ff.groupby_reduce_fn(merge_fn)
            reduce_fn = ff.keyed_reduce_fn(merge_fn)
            #bf = self.backend_frame.reduceByKey(keyby_fn, reduce_fn)
            return self._qc.reduceByKey(self, keyby_fn, reduce_fn)
        if config.concurrency in ['singlethread', 'multithread'] or config.use_shuffle_actor == False:
            # first reduce every partition into a dictionary of keys and reduced values
            key_fn = ff.groupby_reduce_fn(merge_fn)
            bf = self.backend_frame.map(key_fn)

            # second reduce the dictonaries of different partitions
            parallelism = bf.partition_shape
            if parallelism[0] > 100:
                parallelism = (10,1)
                bf = bf.repartition(parallelism)
                bf = bf.map(ff.reduce_fn(ff.merge_dict_fn(merge_fn)))

            bf = bf.reduce(ff.reduce_map_fn(ff.merge_dict_fn(merge_fn), ff.dictionary_to_list_fn()))
            #bf = bf.reduce(ff.reduce_fn(ff.merge_dict_fn(merge_fn)))
            #bf = bf.map(ff.dictionary_to_list_fn())
        else:
            keyby_fn = ff.groupby_reduce_fn(merge_fn)
            reduce_fn = ff.keyed_reduce_fn(merge_fn)
            bf = self.backend_frame.reduceByKey(keyby_fn, reduce_fn)
        ''' 
        key_ff = ff.first_row()
        bf will have 3 output dimensions--- r,c,key
        bf  = self.qc.split_by_key(key_fn)
        key_fn = ff.groupby_reduce_fn(merge_fn)
        bf = self.backend_frame.reduce_key(key_fn)  ##can be changed to reduce with axis 2 later
        df = self.gc.reduce(red_fn)
        '''
        return mpd.Parallel(bf)

    def count(self):
        counts = self.backend_frame.get_row_lengths_of_partitions()
        s = 0
        for i in counts:
            s += i
        return s

    def groupby(
            self,
            by=None,
            axis=0,
            level=None,
            as_index=True,
            sort=True,
            group_keys=True,
            squeeze: bool = no_default,
            observed=False,
            dropna=True,
    ):
        raise NotImplementedError("Series groupby is not supported yet.")

    def saveAsTextFile(self, dir):
        ff.create_dir(dir)
        write_one_chunk_fn = ff.saveAsTextFile(dir)
        self.backend_frame.map(write_one_chunk_fn, fuse=False, pass_coord=True).flush()
    def run(self, debug=False):
        if config.mode == 'lazy':
            return mpd.run(self, debug=debug)
