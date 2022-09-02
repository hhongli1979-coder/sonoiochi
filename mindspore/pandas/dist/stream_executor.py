import ray
import queue
import numpy
from mindspore.pandas.compiler.query_plan import Function, Operator, fn_op_map
from mindspore.pandas.compiler.function_factory import FunctionFactory as ff
import mindspore.pandas.dist.stream_operator as ops
import mindspore.pandas as mpd

@ray.remote
class StreamExecutor:
    def __init__(self, exid, plan):
        self.exid = exid
        self.op_chain = []
        self.dest_list = []
        self.input_queue = queue.Queue()
        self.value_queue = queue.Queue() # only used for setitem values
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
                    fn = ff.to_csv(args.pop('filepath'), args.pop('chunksize'), mode='a')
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

    def set_num_children(self, num_children):
        self.num_children = num_children
        return 0

    def put(self, chain_id, data):
        #hack: wrap data with list. pandas dataframe has a bug with queue.get
        if type(data) == str and data == 'STOP':
            self.input_queue.put(data)
        else:
            self.input_queue.put([data])

    def get(self):
        return self.sink_outputs

    def run(self, chain_id):
        try:
            print('start executor', self.exid, 'is_source', self.is_source, ' dest=', self.dest_list)
            output=None
            if self.is_source or self.is_source_rep:
                num_dest = len(self.dest_list)
                cur_dest_idx = 0
                source_op = self.op_chain[0]
                for data in source_op:
                    #print('source data', type(data))
                    if self.need_get:
                        data = data.item().get()

                    if self.dest_list:
                        if self.is_source:
                            dest = self.dest_list[cur_dest_idx]
                            ray.get(dest.executor_handle.put.remote(dest.chain_id, data))
                            cur_dest_idx += 1
                            if cur_dest_idx >= num_dest:
                                cur_dest_idx = 0
                        elif self.is_source_rep:
                            for j in range(mpd.config.partition_shape[1]):
                                dest = self.dest_list[cur_dest_idx]
                                ray.get(dest.executor_handle.put.remote(dest.chain_id, data[j]))
                                cur_dest_idx += 1
                                if cur_dest_idx >= num_dest:
                                    cur_dest_idx = 0
                        
                    else:
                        self.sink_outputs.append(data)
                        output = data
            # elif self.is_setitem:
            #     print('dd')
            #     # import time
            #     # time.sleep(5)
            #     try:
            #         print('This is a set item node:')
            #         for data in iter(self.input_queue.get, 'STOP'):
            #             print('self.input queue:', data)
            #         #add code here
            #     except:
            #         print('Erong'*10)

            # elif self.is_aux:
                # import time
                # time.sleep(5)
                # print('This is an aux  node:'*100)

                # try:
                    # print('Tgn aux  node:')
                    # for data in iter(self.input_queue.get, 'STOP'):
                        # print('self.input auxqueue:', data)
                    #add code here
                # except: 
                    # print('gg'*10)
            else:
                root = self.exec_plan.root
                order_of_exec = self.exec_plan.postorder_nodes(root)
                assert len(order_of_exec) == len(self.op_chain)
                # STOP message may come in wrong order. After received STOP, check if queue is empty.
                stops = self.num_children
                if stops <= 1:
                    stops = 1
                for i in range(stops):
                    for data in iter(self.input_queue.get, 'STOP'):
                        data = data[0]
                        output = data
                        index = 0
                        for op in self.op_chain:
                               
                            if op is not None:
                                node_id = order_of_exec[index]
                                children = self.exec_plan.children(node_id)
                                if children:
                                    if len(children) == 1:
                                            node_input = self.exec_plan.result(children[0])
                                    else:    
                                        node_input = []
                                        for child_id in children:
                                            node_input.append(self.exec_plan.result(child_id))
                                    try:
                                        node_output = op(node_input)
                                        self.exec_plan.cache(node_id, node_output)
                                    except Exception as e:
                                        print("Caught execption in StreamExecutor, operator ", op, " :", e)
                                else:
                                    try:
                                        node_output = op(output)
                                        self.exec_plan.cache(node_id, node_output)
                                    except Exception as e:
                                        print("Caught execption in StreamExecutor, operator ", op, " :", e)
                            else:
                                node_id = order_of_exec[index]
                                self.exec_plan.cache(node_id, output)
                            index += 1
                        output = node_output
                            
                        if output is not None:
                            if self.dest_list:
                                for dest in self.dest_list:
                                    try:
                                        ray.get(dest.executor_handle.put.remote(dest.chain_id, output))
                                    except Exception as e:
                                        print("Caught execption in StreamExecutor, operator ", op, " :", e)

                            else:
                                self.sink_outputs.append(output)

            #process loop has stopped
            if self.dest_list:
                for dest in self.dest_list:
                    ray.get(dest.executor_handle.put.remote(dest.chain_id, 'STOP'))                    
            ## Output final output values ONLYL
            ##if we want to output a reduce for every partition then remove this code
            
            elif output is not None and isinstance(self.op_chain[0], ops.ReduceOp):
                self.sink_outputs=[output]
        except Exception as e:
            print("Caught execption in StreamExecutor:", e)

        print('executor ', self.exid, ' stopped')
        return self.exid
