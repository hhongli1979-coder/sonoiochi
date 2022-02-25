import multiprocessing
import ray
import mindspore.pandas.backend.eager.ray.ray_actor as ray_actor

class RayScheduler():
    num_cpus = multiprocessing.cpu_count()
    op_actors = None

    @classmethod
    def init(cls):
        if not ray.is_initialized():
            #ray.init(num_cpus=1, log_to_driver=True, local_mode=True) # for debug
            ray.init(num_cpus=cls.num_cpus)
            cls.op_actors = [ ray_actor.RayOperatorActor.remote(i, cls.num_cpus) for i in range(cls.num_cpus) ]
            for i in range(cls.num_cpus):
                for j in range(cls.num_cpus):
                    if i != j:
                        cls.op_actors[i].register_peer.remote(j, cls.op_actors[j])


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
    def get_op_actors(cls):
        return cls.op_actors
