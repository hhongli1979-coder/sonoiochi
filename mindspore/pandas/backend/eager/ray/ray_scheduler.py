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
import multiprocessing
import ray
import mindspore.pandas as mpd

def ray_worker_init_func(*args):
    import pandas


class RayScheduler():
    num_cpus = multiprocessing.cpu_count()
    op_actors = None

    @classmethod
    def init(cls):
        if not ray.is_initialized():
            # ray.init(num_cpus=1, log_to_driver=True, local_mode=True) # for debug
            ray.init(num_cpus=cls.num_cpus)

            #get workers ready to measure performance more accurately
            ray.worker.global_worker.run_function_on_all_workers(ray_worker_init_func)


    @classmethod
    def put(cls, value):
        obj_id = ray.put(value)
        return obj_id


    @classmethod
    def get(cls, obj_ids):
        if isinstance(obj_ids, tuple):
            obj_ids = list(obj_ids)
        if not isinstance(obj_ids, list):
            obj_ids = [obj_ids]
        result = ray.get(obj_ids)
        return result


    @classmethod
    def wait(cls, obj_ids):
        if not isinstance(obj_ids, list):
            obj_ids = [obj_ids]
        ready_id, pending_id = ray.wait(obj_ids)
        return ready_id, pending_id


    @classmethod
    def remote(cls, apply_func, *args, **kwargs):
        future_id, meta_data_id = apply_func.remote(*args, **kwargs)
        return future_id, meta_data_id


    @classmethod
    def shutdown(cls):
        ray.shutdown()


    @classmethod
    def init_op_actors(cls):
        import mindspore.pandas.backend.eager.ray.ray_actor as ray_actor
        num_op_actors = mpd.config.num_op_actors
        cls.op_actors = [ ray_actor.RayOperatorActor.remote(i, num_op_actors) for i in range(num_op_actors) ]
        for i in range(num_op_actors):
            for j in range(num_op_actors):
                if i != j:
                    cls.op_actors[i].register_peer.remote(j, cls.op_actors[j])


    @classmethod
    def get_op_actors(cls):
        if cls.op_actors is None:
            cls.init_op_actors()
        return cls.op_actors
