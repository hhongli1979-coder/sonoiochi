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
import hashlib
import ray
import mindspore.pandas.backend.eager.ds_partition as partition

@ray.remote
class RayOperatorActor(object):
    def __init__(self, actor_id, num_actors):
        self.actor_id = actor_id
        self.num_actors = num_actors
        self.keyed_buckets = {}
        self.keyed_consumers = {}

    def register_peer(self, actor_id, consumer):
        self.keyed_consumers[actor_id] = consumer

    def key_to_actorid(self, key):
        if isinstance(key, str):
            hashed_key = int.from_bytes(hashlib.new("md5", key.encode()).digest(), 'big') % self.num_actors
        elif isinstance(key, int):
            hashed_key = key % self.num_actors
        else:
            print('hashing key type', type(key), 'not supported')
            hashed_key = 1
        return hashed_key

    def shuffle(self, data, keyby_func):
        keyed_data_dict = keyby_func(data)[0]
        for key, data in keyed_data_dict.items():
            actor_id = self.key_to_actorid(key)
            if actor_id in self.keyed_consumers:
                self.keyed_consumers[actor_id].keyed_put.remote(key, data)
            elif actor_id == self.actor_id:
                self.keyed_put(key, data)
            else:
                print('[RayOperatorActor] warning: unknown key', key)
        return self.actor_id

    def keyed_put(self, key, data):
        if key not in self.keyed_buckets:
            self.keyed_buckets[key] = []
        self.keyed_buckets[key].append(data)

    @ray.method(num_returns=2)
    def keyed_apply(self, apply_func):
        keyed_items = list(self.keyed_buckets.items())
        output = apply_func(keyed_items)
        meta_data = partition.RemoteMetaData.create_meta_data(output)
        self.keyed_buckets.clear()
        return output, meta_data
