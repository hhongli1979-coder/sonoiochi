import ray
import queue
from mindspore.pandas.compiler.query_plan import Function, Operator, fn_op_map
from mindspore.pandas.compiler.function_factory import FunctionFactory as ff
import mindspore.pandas.dist.stream_operator as ops
import numpy

class OpChain:
    def __init__(self, chain_id, chain_graph):
        self.chain_id = chain_id
        self.chain_graph = chain_graph
        self.input_queue = queue.Queue()
        self.ops = []
        self.dest_map = {}
        self.dest_list = []
        self.is_source = False
        self.need_get = False

    def put(self, data):
        #hack: wrap data with list. pandas dataframe has a bug with queue.get
        if type(data) == str and data == 'STOP':
            self.input_queue.put(data)
        else:
            self.input_queue.put([data])


@ray.remote
class MultichainStreamExecutor:
    def __init__(self, exid, chain_group):
        self.exid = exid
        self.sink_outputs = []
        self.num_chains = len(chain_group)
        self.op_chains = {}
        self.chain_id_list = []
        for chain_id, chain_graph in chain_group:
            self.chain_id_list.append(chain_id)
            self.op_chains[chain_id] = OpChain(chain_id, chain_graph)

    def build_source(self, op_chain, node_id, **kwargs):
        fn = kwargs.pop('fn')
        op = ops.SourceOp(fn)
        op_chain.ops.append(op)
        op_chain.is_source = True

    def build_map(self, op_chain, node_id, fn):
        op = ops.MapOp(fn)
        op_chain.ops.append(op)

    def build_reduce(self, op_chain, node_id, fn):
        op = ops.ReduceOp(fn)
        op_chain.ops.append(op)

    def build_source_ref(self, op_chain, node_id, plan):
        op_chain.is_source = True
        result = plan.result(node_id)
        iterator = numpy.nditer(result.backend_frame.partitions, flags=['refs_ok'])
        op = iterator
        op_chain.ops.append(op)
        op_chain.need_get=True

    def build_keyby(self, op_chain, node_id, fn):
        op = ops.KeyByOp(fn, op_chain.dest_list, local_executor=self)
        op_chain.ops.append(op)

    def build_key_reduce(self, op_chain, node_id, fn):
        op = ops.KeyReduceOp(fn)
        op_chain.ops.append(op)

    def build_chain(self):
        for chain_id, op_chain in self.op_chains.items():
            graph = op_chain.chain_graph.graph
            root = op_chain.chain_graph.root
            order_of_exec = op_chain.chain_graph.postorder_nodes(root)

            for node_id in order_of_exec:
                func = graph.nodes[node_id]['func']
                name = graph.nodes[node_id]['name']
                args = graph.nodes[node_id]['args']

                if name == Operator.MAP1:
                    if func == Function.SUM:
                        fn = ff.basic_sum(**args)
                    elif func == Function.UDF:
                        fn = args.pop('fn')
                    else:
                        fn = getattr(ff,str(func))
                    self.build_map(op_chain, node_id, fn)
                    
                elif name == Operator.REDUCE:
                    if func == Function.SUM:
                        fn = ff.math_op('add')
                    elif func == Function.UDF:
                        fn = args.pop('fn')
                    self.build_reduce(op_chain, node_id, fn)
                    
                elif name == Operator.GROUPBY:
                    if func == Function.GROUPBY:
                        fn = ff.keyby(args.pop('by'))
                    self.build_keyby(op_chain, node_id, fn)
                    
                elif name == Operator.REDUCEBYKEY:
                    if func == Function.SUM:
                        fn = ff.math_op('add')
                    self.build_key_reduce(op_chain, node_id, fn)
                
                elif name == Operator.SINK:
                    if func == Function.TO_CSV:
                        fn = ff.to_csv(args.pop('filepath'), args.pop('chunksize'), mode='a')
                    self.build_map(op_chain, node_id, fn)
                    
                elif name == Operator.SOURCE and func == Function.UDF:
                    self.build_source(op_chain, node_id, **args)
                    
                elif name == Operator.SOURCE and func != Function.NODE:
                    ##the frame is included in the graph as a cached result
                    self.build_source_ref(op_chain, node_id, self.exec_plan)
                    
                else: 
                    pass
                    #print("ignoring as simple refernece... ", node_id, func, name)
        return 0

    def add_destinations(self, dest_dict):
        for chain_id, dest_list in dest_dict.items():
            self.op_chains[chain_id].dest_list = dest_list
        return 0

    def put(self, chain_id, data):
        self.op_chains[chain_id].put(data)

    def get(self):
        return self.sink_outputs

    def run(self, chain_id):
        op_chain = self.op_chains[chain_id]
        print('start excutor', self.exid, ' opchain ', op_chain.chain_id, 'is_source', op_chain.is_source, ' dest=', op_chain.dest_list)
        output=None
        if op_chain.is_source:
            num_dest = len(op_chain.dest_list)
            cur_dest_idx = 0
            source_op = op_chain.ops[0]
            for data in source_op:
                #print('source data', data)
                if op_chain.need_get:
                   data = data.item().get()
                if op_chain.dest_list:
                    dest = op_chain.dest_list[cur_dest_idx]
                    if dest.executor_id == self.exid:
                        self.op_chains[dest.chain_id].put(data) #local send
                    else:
                        dest.executor_handle.put.remote(dest.chain_id, data) #remote send
                    cur_dest_idx += 1
                    if cur_dest_idx >= num_dest:
                        cur_dest_idx = 0
                else:
                    self.sink_outputs.append(data)
        else:
            # STOP message may come in wrong order. After received STOP, check if queue is empty.
            received_stop = False
            while (not op_chain.input_queue.empty()) or (not received_stop):
                data = op_chain.input_queue.get()
                if data == 'STOP':
                    received_stop = True
                    continue

                data = data[0]
                output = data
                for op in op_chain.ops:
                    output = op(output)
                if output is not None:
                    if op_chain.dest_list:
                        for dest in op_chain.dest_list:
                            if dest.executor_id == self.exid:
                                dest_chain = self.op_chains[dest.chain_id]
                                self.op_chains[dest.chain_id].put(output)
                            else:
                                dest.executor_handle.put.remote(dest.chain_id, output)
                    else:
                        self.sink_outputs.append(output)

        #process loop has stopped
        if op_chain.dest_list:
            for dest in op_chain.dest_list:
                if dest.executor_id == self.exid:
                    self.op_chains[dest.chain_id].input_queue.put('STOP')
                else:
                    dest.executor_handle.put.remote(dest.chain_id, 'STOP')
        ## Output final output values ONLYL
        ##if we want to output a reduce for every partition then remove this code
        elif output is not None and isinstance(op_chain.ops[0], ops.ReduceOp):
            self.sink_outputs=[]
            self.sink_outputs.append(output)

        print('opchain ', op_chain.chain_id, ' stopped')
        return op_chain.chain_id

