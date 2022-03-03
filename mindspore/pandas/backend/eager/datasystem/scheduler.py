import cloudpickle as pickle
import multiprocessing
from multiprocessing import Process, Queue
import os
import random
import subprocess
import sys

from datasystem.oc_client import ObjCacheClient

import mindspore.pandas as mpd


class Worker(Process):
    def __init__(self, idx, input_queue, status_queue):
        super(Worker, self).__init__()
        self.idx = idx
        self.input_queue = input_queue
        self.status_queue = status_queue
        self.client = None


    def run(self):
        # create one object store client inside each worker process
        self.client = ObjCacheClient()
        self.client.init("127.0.0.1:18482")

        print("Worker idx={0} start process loop".format(self.idx))
        for task in iter(self.input_queue.get, 'STOP'):
            if isinstance(task, tuple):
                future_id = task[0]
                meta_data_id = task[1]
                remote_func = task[2]
                args = task[3]

                # execute the function and put int object store with the future_id
                output, meta_data = remote_func(self.client, *args)

                try:
                    output_serial = pickle.dumps(output)
                    self.client.put(future_id, output_serial)
                    self.status_queue.put((future_id, "OK"))
                    meta_data_serial = pickle.dumps(meta_data)
                    self.client.put(meta_data_id, meta_data_serial)
                    self.status_queue.put((meta_data_id, "OK"))
                except RuntimeError as err:
                    print("Worker idx={0}, error={1}".format(self.idx, err))
                    self.status_queue.put((future_id, "ERROR"))
                    self.status_queue.put((meta_data_id, "ERROR"))


class Scheduler():
    num_cpus = multiprocessing.cpu_count()
    master_client = None
    next_worker_idx = 0
    worker_list = []
    input_queue_list = []
    status_queue_list = []
    pending_future = {}
    failed_future = []


    @classmethod
    def init(cls):
        if mpd.config.deploy_datasystem:
            ds_path = os.environ['DATASYSTEM_PATH']
            print("init datasystem server")
            subprocess.call(ds_path + "/bin/deploy-datasystem.sh")
            print("datasystem server initialized")

        cls.master_client = ObjCacheClient()
        cls.master_client.init("127.0.0.1:18482")

        for i in range(cls.num_cpus):
            input_queue = Queue()
            status_queue = Queue()
            cls.input_queue_list.append(input_queue)
            cls.status_queue_list.append(status_queue)
            worker = Worker(i, input_queue, status_queue)
            worker.start()
            cls.worker_list.append(worker)


    @classmethod
    def load_balance(cls):
        idx = cls.next_worker_idx
        cls.next_worker_idx += 1
        if cls.next_worker_idx >= len(cls.worker_list):
            cls.next_worker_idx = 0
        return idx


    @classmethod
    def put(cls, value):
        obj_id = 'O' + str(random.randint(0, sys.maxsize))
        value_serial = pickle.dumps(value)
        cls.master_client.put(obj_id, value_serial)
        return obj_id


    # get is a blocking call that blocks untill all obj is retrieved from object store.
    @classmethod
    def get(cls, obj_ids):
        if isinstance(obj_ids, tuple):
            obj_ids = list(obj_ids)
        if not isinstance(obj_ids, list):
            obj_ids = [obj_ids]

        result = []
        for oid in obj_ids:
            value_serial = None
            # handle Future_id differently
            if oid[0] == 'F':
                if oid in cls.pending_future:
                    worker_id = cls.pending_future[oid]
                    status_queue = cls.status_queue_list[worker_id]
                    while True:
                        status = status_queue.get()
                        if status[1] != 'OK':
                            print('Get: error status, somthing went wrong')
                            break
                        if status[0] == oid:
                            _, value_serial = cls.master_client.get([oid], 1)
                            del cls.pending_future[oid]
                            break
                        elif status[0] in cls.pending_future:
                            del cls.pending_future[status[0]]
                else:
                    _, value_serial = cls.master_client.get([oid], 1)
            else:
                _, value_serial = cls.master_client.get([oid], 1)
            if value_serial is not None:
                value = pickle.loads(value_serial[0])
                result.append(value)
        return result


    @classmethod
    def wait(cls, obj_ids):
        if not isinstance(obj_ids, list):
            obj_ids = [obj_ids]

        ready_id = []
        pending_id = []
        for oid in obj_ids:
            # handle Future_id differently
            if oid[0] == 'F':
                if oid in cls.pending_future:
                    worker_id = cls.pending_future[oid]
                    status_queue = cls.status_queue_list[worker_id]
                    status = None
                    while not status_queue.empty():
                        status = status_queue.get() # should not block if not empty
                        if status[0] != oid:
                            if status[1] != 'OK':
                                cls.failed_future.append(status[0])
                            if status[0] in cls.pending_future:
                                del cls.pending_future[status[0]]
                        else:
                            break
                    if status is None:
                        pending_id.append(oid)
                    else:
                        if status[1] == 'OK':
                            ready_id.append(oid)
                        else:
                            cls.failed_future.append(oid)
                        del cls.pending_future[oid]
                else:
                    ready_id.append(oid)
            else:
                ready_id.append(oid)
        return ready_id, pending_id


    # remote is a async call that returns as soon job is submitted
    @classmethod
    def remote(cls, apply_func, *args):
        future_id = 'F' + str(random.randint(0, sys.maxsize))
        meta_data_id = 'F' + str(random.randint(0, sys.maxsize))
        task = (future_id, meta_data_id, apply_func, args)

        worker_id  = cls.load_balance()
        input_queue = cls.input_queue_list[worker_id]
        input_queue.put(task)

        cls.pending_future[future_id] = worker_id
        cls.pending_future[meta_data_id] = worker_id
        return future_id, meta_data_id


    @classmethod
    def shutdown(cls):
        print('Shutdown scheduler')
        for i in range(len(cls.worker_list)):
            input_queue = cls.input_queue_list[i]
            input_queue.put('STOP')
            cls.worker_list[i].join()
