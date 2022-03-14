import yr

class YrScheduler():
    @classmethod
    def init(cls):
        #conf = yr.Config(function_id="sn:cn:yrk:12345678901234561234567890123456:function:0-mspandas-mindspore:$latest", log_level="DEBUG")
        conf = yr.Config(function_id="sn:cn:yrk:12345678901234561234567890123456:function:0-mspandas-mindspore:$latest")
        yr.init(conf)
        #yr.init()


    @classmethod
    def put(cls, value):
        obj_id = yr.put(value)
        return obj_id


    @classmethod
    def get(cls, obj_ids, meta=False):
        # In yuanrong, when invoke functions that return mutliple outputs,
        # a single obj_id is return referencing a tuple containing the outputs.
        # Workaround: adds a special string and returns tuple('mpd_data', data, meta_data)
        # so can distiguish between actual tuple objects vs. remote function returns
        result = []
        if not isinstance(obj_ids, list) or len(obj_ids) == 1:
            value = yr.get(obj_ids)
            if isinstance(value, tuple) and value[0] == 'mpd_data':
                if meta:
                    result.append(value[2])
                else:
                    result.append(value[1])
            else:
                result.append(value)
        else:
            values = yr.get(obj_ids)

            v0 = values[0]
            if isinstance(v0, tuple) and v0[0] == 'mpd_data':
                for v in values:
                    if meta:
                        result.append(v[2])
                    else:
                        result.append(v[1])
            else:
                result = values
        return result


    @classmethod
    def wait(cls, obj_ids):
        if not isinstance(obj_ids, list):
            obj_ids = [obj_ids]
        # Yuanrong wait api is different than Ray.
        # Without time-out arg, it is synchronous and will block untill all data is ready, and returns [ready_ids], [].
        # To be asynchronous like Ray, add time-out, which will return ready_ids and pending_ids list.
        ready_id, pending_id = yr.wait(obj_ids, len(obj_ids), 1) #asynch mode
        #ready_id, pending_id = yr.wait(obj_ids, len(obj_ids)) #synch mode
        return ready_id, pending_id


    @classmethod
    def remote(cls, apply_func, *args, **kwargs):
        #yuanrong invoke return mutliple outputs as single tuple object
        future_id = apply_func.invoke(*args, **kwargs)
        return future_id, future_id


    @classmethod
    def shutdown(cls):
        yr.finalize()
