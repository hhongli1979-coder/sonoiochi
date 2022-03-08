import multiprocessing
import ray

class RayScheduler():
    num_cpus = multiprocessing.cpu_count()

    @classmethod
    def init(cls):
        if not ray.is_initialized():
            ray.init(num_cpus=cls.num_cpus)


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
