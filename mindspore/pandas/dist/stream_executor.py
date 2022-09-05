import ray
import queue
import numpy
from mindspore.pandas.compiler.query_plan import Function, Operator, fn_op_map
from mindspore.pandas.compiler.function_factory import FunctionFactory as ff
import mindspore.pandas.dist.stream_operator as ops
import mindspore.pandas.dist.local_executor as local_ex
import mindspore.pandas as mpd

@ray.remote
class StreamExecutor:
    def __init__(self, exid, plan, op_name):
        self.exid = exid
        self.op_chain = []
        self.dest_list = []
        self.dest_list2 = []
        self.input_queue = queue.Queue()
        self.input_queue2 = queue.Queue()
        self.is_source = False
        self.is_source_rep = False # if the source node should repartition
        self.is_setitem = False # if the node is a setitem node
        self.is_project = False # if the node is a project
        self.is_aux = False # if the node is an Aux
        self.container_type = list
        ##flag to say whether we are passing KV ids instead of data itself, ponly used for source op for now, but could be used in Q
        self.need_get = False 
        self.sink_outputs = []
        #self.build_chain(plan)
        self.exec_plan = plan
        self.name = op_name

    def build_source(self, node_id, **kwargs):
        fn = kwargs.pop('fn')
        op = ops.SourceOp(fn, **kwargs)
        self.op_chain.append(op)
        self.is_source = True
    
    def build_source_rep(self, node_id, **kwargs):
        fn = kwargs.pop('fn')
        colocation = kwargs.pop('colocation')
        op = ops.SourceRepOp(fn, colocation)
        self.op_chain.append(op)
        self.is_source_rep = True
        
    def build_map(self, node_id, fn):
        op = ops.MapOp(fn)
        self.op_chain.append(op)

    def build_aux(self):
        op = ops.AuxOp()
        self.op_chain.append(op)
        self.is_aux = True
    
    def build_setitem(self, node_id, fn):
        op = ops.SetItemOp(fn)
        self.op_chain.append(op)
        self.is_setitem = True

    def build_reduce(self, node_id, fn):
        op = ops.ReduceOp(fn)
        self.op_chain.append(op)

    def build_reduce_math_op(self, node_id, fn):
        op = ops.ReduceMathOp(fn)
        self.op_chain.append(op)

    def build_source_ref(self, node_id, plan):
        self.is_source = True
        result = plan.result(node_id)
        iterator = numpy.nditer(result.backend_frame.partitions, flags=['refs_ok'])
        op = iterator
        self.op_chain.append(op)
        self.need_get=True

    def build_keyby(self, node_id, fn):
        op = ops.KeyByOp(fn, self.dest_list)
        self.op_chain.append(op)

    def build_key_reduce(self, node_id, fn):
        op = ops.KeyReduceOp(fn)
        self.op_chain.append(op)

    def build_map2(self, node_id, fn, **kwargs):
        op = ops.MapOp(fn)
        self.op_chain.append(op)

    def build_chain(self):
        graph = self.exec_plan.graph
        root = self.exec_plan.root
        order_of_exec = self.exec_plan.postorder_nodes(root)
        for node_id in order_of_exec:
            func = graph.nodes[node_id]['func']
            name = graph.nodes[node_id]['name']
            args = graph.nodes[node_id]['args']
            if name == Operator.MAP1 and func != Function.SETITEM:
                if func == Function.SUM:
                    fn = ff.basic_sum(**args)
                elif func == Function.UDF:
                    fn = args.pop('fn')
                else:
                    fn = getattr(ff, str(func))
                    fn = fn(**args)
                self.build_map(node_id, fn)
                
            elif name == Operator.REDUCEPARTITIONS:
                if func == Function.SUM:
                    fill_value = None
                    if mpd.config.stream_repartition:
                        fill_value = 0
                    fn = ff.math_op('add', fill_value=fill_value)
                    self.build_reduce_math_op(node_id, fn)
                elif func == Function.UDF:
                    fn = args.pop('fn')
                    self.build_reduce(node_id, fn)
                else:
                    fn = getattr(ff, str(func))
                    fn = fn(**args)
                    self.build_reduce(node_id, fn)
                
            elif name == Operator.GROUPBY:
                if func == Function.GROUPBY:
                    fn = ff.keyby(args.pop('by'))
                self.build_keyby(node_id, fn)
                
            elif name == Operator.REDUCEBYKEY:
                if func == Function.SUM:
                    fn = ff.math_op('add')
                self.build_key_reduce(node_id, fn)
            
            elif name == Operator.SINK:
                if func == Function.TO_CSV:
                    fn = ff.to_csv(args.get('filepath'), args.get('chunksize'), mode='a')
                self.build_map(node_id, fn)
                
            elif name == Operator.SOURCE and func == Function.UDF:
                self.build_source(node_id, **args)
  
            elif name == Operator.SOURCE and func != Function.NODE:
                ##the frame is included in the graph as a cached result
                self.build_source_ref(node_id, self.exec_plan)

            elif name == Operator.SOURCEREP and func == Function.UDF:
                self.build_source_rep(node_id, **args)
            
            elif name == Operator.PROJECT:
                fn = ff.get_item(**args)
                self.is_project = True
                self.build_map(node_id, fn)

            elif name == Operator.MAP1 and func == Function.SETITEM:
                fn = ff.set_item(args.pop('columns'))
                self.build_setitem(node_id, fn)

            elif name == Operator.AUX:
                self.build_aux()
                self.is_aux = True

            elif name == Operator.MAP2:
                fn = getattr(ff, str(func))
                self.build_map2(node_id, fn, **args)
            else: 
                # add for consistency
                self.op_chain.append(None)
                pass
                #print("ignoring as simple refernece... ", node_id, func, name)
        return 0

    def add_destinations(self, dest_dict):
        keys = list(dest_dict.keys())
        self.dest_list = dest_dict[keys[0]]
        return 0
    def add_destinations2(self, dest_dict):
        keys = list(dest_dict.keys())
        self.dest_list2 = dest_dict[keys[0]]
        return 0

    def set_num_children(self, num_children):
        self.num_children = num_children
        return 0

    def put(self, chain_id, data):
        #hack: wrap data with list. pandas dataframe has a bug with queue.get
        if type(data) == str and data == 'STOP':
            self.input_queue.put(data)
        else:
            self.input_queue.put([data])
    def put2(self, chain_id, data):
        #hack: wrap data with list. pandas dataframe has a bug with queue.get
        if type(data) == str and data == 'STOP':
            self.input_queue2.put(data)
        else:
            self.input_queue2.put([data])

    def get(self):
        return self.sink_outputs

    def run(self, chain_id):
        try:
            print('start executor', self.exid, 'is_source', self.is_source, ' dest=', self.dest_list, self.dest_list2)
            output=None
            if self.is_source or self.is_source_rep:
                num_dest = len(self.dest_list)
                cur_dest_idx = 0
                source_op = self.op_chain[0]
                for data in source_op:
                    if self.need_get:
                        data = data.item().get()

                    if self.dest_list:
                        if self.is_source:
                            if self.dest_list2:
                                dest = self.dest_list2[cur_dest_idx]
                                ray.get(dest.executor_handle.put2.remote(dest.chain_id, data))
                            if self.dest_list:
                                dest = self.dest_list[cur_dest_idx]
                                ray.get(dest.executor_handle.put.remote(dest.chain_id, data))
                            cur_dest_idx += 1
                            if cur_dest_idx >= num_dest:
                                cur_dest_idx = 0
                        elif self.is_source_rep:
                            for j in range(mpd.config.partition_shape[1]):
                                #dest = self.dest_list[cur_dest_idx]
                                if self.dest_list2:
                                    dest = self.dest_list2[cur_dest_idx]
                                    ray.get(dest.executor_handle.put2.remote(dest.chain_id, data[j]))
                                if self.dest_list:
                                    dest = self.dest_list[cur_dest_idx]
                                    ray.get(dest.executor_handle.put.remote(dest.chain_id, data[j]))
                                cur_dest_idx += 1
                                if cur_dest_idx >= num_dest:
                                    cur_dest_idx = 0
                        
                    else:
                        self.sink_outputs.append(data)
                        output = data
            else:
                root = self.exec_plan.root
                order_of_exec = self.exec_plan.postorder_nodes(root)
                assert len(order_of_exec) == len(self.op_chain)
                # STOP message may come in wrong order. After received STOP, check if queue is empty.
                stops = self.num_children
                if stops <= 1 or self.name == Operator.MAP2:
                    stops = 1
                if self.name == Operator.REDUCEPARTITIONS:
                    red_op = ops.ReduceOp((lambda x: x))
                ##TODO fix hack.. need to change num_children if we are join op
                for i in range(stops):
                    for data in iter(self.input_queue.get, 'STOP'):
                      try:
                        if self.name == Operator.MAP2:
                            fn = ff.task_chain(self.exec_plan, multi_input=True)
                        else:
                            fn = ff.task_chain(self.exec_plan)
                        data = data[0]
                        output = data

                        if self.name == Operator.REDUCEPARTITIONS:
                            output = red_op(output)

                        if self.name == Operator.MAP2:
                            try:
                                data2 = self.input_queue2.get()
                                output = fn(output,data2[0]) 
                            except Exception as e:
                                print("Exception in two inputs", self.exid,e)
                        else:
                            try:
                                output = fn(output) 
                            except Exception as e:
                                print("Exception in calling local_executor chain", self.exid,e)

                        if output is not None:
                            if self.dest_list:
                                for dest in self.dest_list:
                                    ray.get(dest.executor_handle.put.remote(dest.chain_id, output))
                            if self.dest_list2:
                                for dest in self.dest_list2:
                                    ray.get(dest.executor_handle.put2.remote(dest.chain_id, output))
                            else:
                                self.sink_outputs.append(output)
                      except Exception as e:
                          print("Exception in stream for task chain", self.name, e)
                          raise()


            #process loop has stopped
            if self.dest_list or self.dest_list2:
                for dest in self.dest_list:
                    ray.get(dest.executor_handle.put.remote(dest.chain_id, 'STOP'))
                for dest in self.dest_list2:
                    ray.get(dest.executor_handle.put2.remote(dest.chain_id, 'STOP'))
            ## Output final output values ONLYL
            ##if we want to output a reduce for every partition then remove this code
            elif output is not None and self.name == Operator.REDUCEPARTITIONS:
                self.sink_outputs=[output]
            #if self.exid == 1:
            #    raise ("error")
        except Exception as e:
            print("Caught execption in StreamExecutor:", e)

        print('executor ', self.exid, ' stopped')
        return self.exid
