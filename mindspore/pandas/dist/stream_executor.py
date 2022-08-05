import ray
import queue
from mindspore.pandas.compiler.query_plan import Function, Operator, fn_op_map
from mindspore.pandas.compiler.function_factory import FunctionFactory as ff
import mindspore.pandas.dist.stream_operator as ops

@ray.remote
class StreamExecutor:
    def __init__(self, exid, plan):
        print('init executor exid', exid)
        self.exid = exid
        self.op_chain = []
        self.dest_executors = []
        self.input_queue = queue.Queue()
        self.is_source = False
        self.container_type = list
        self.sink_outputs = []
        self.build_chain(plan)

    def build_source(self, node_id, **kwargs):
        fn = kwargs.pop('fn')
        op = ops.SourceOp(fn)
        self.op_chain.append(op)
        self.is_source = True

    def build_map(self, node_id, fn):
        op = ops.MapOp(fn)
        self.op_chain.append(op)

    def build_reduce(self, node_id, fn):
        op = ops.ReduceOp(fn)
        self.op_chain.append(op)

    def build_chain(self, plan):
        graph = plan.graph
        root = plan.root
        order_of_exec = plan.postorder_nodes(root)

        for node_id in order_of_exec:
            func = graph.nodes[node_id]['func']
            name = graph.nodes[node_id]['name']
            args = graph.nodes[node_id]['args']
            print('chain graph node id', node_id, ' func', func, ' name', name, ' args', args)

            if name == Operator.MAP1:
                if func == Function.SUM:
                    fn = ff.basic_sum(**args)
                elif func == Function.UDF:
                    fn = args.pop('fn')
                self.build_map(node_id, fn)
            elif name == Operator.REDUCE:
                if func == Function.SUM:
                    fn = ff.math_op('add')
                elif func == Function.UDF:
                    fn = args.pop('fn')
                self.build_reduce(node_id, fn)
            elif name == Operator.SOURCE and func == Function.UDF:
                self.build_source(node_id, **args)

    def add_dest_executor(self, executor):
        self.dest_executors.append(executor)
        return 0

    def put(self, data):
        #hack: wrap data with list. pandas dataframe has a bug with queue.get
        if type(data) == str and data == 'STOP':
            self.input_queue.put(data)
        else:
            self.input_queue.put([data])

    def get(self):
        return self.sink_outputs

    def run(self):
        print('start executor', self.exid, 'is_source', self.is_source, ' dest=', self.dest_executors)
        if self.is_source:
            num_dest = len(self.dest_executors)
            cur_dest_idx = 0
            source_op = self.op_chain[0]
            for data in source_op:
                #print('source data', data)
                if self.dest_executors:
                    dest = self.dest_executors[cur_dest_idx]
                    dest.put.remote(data)
                    cur_dest_idx += 1
                    if cur_dest_idx >= num_dest:
                        cur_dest_idx = 0
                else:
                    self.sink_outputs.append(data)
        else:
            for data in iter(self.input_queue.get, 'STOP'):
                data = data[0]
                #print('op data', data)
                #print('op data type', type(data))
                output = data
                for op in self.op_chain:
                    output = op(output)
                if output is not None:
                    if self.dest_executors:
                        for dest in self.dest_executors:
                            dest.put.remote(output)
                    else:
                        #output_id = ray.put(output)
                        #self.sink_outputs.append(output_id)
                        #print('sink output', output)
                        self.sink_outputs.append(output)
                        #print('sink output list', self.sink_outputs)
        
        #process loop has stopped
        if self.dest_executors:
            for dest in self.dest_executors:
                dest.put.remote('STOP')
        print('executor ', self.exid, ' stopped')
        return self.exid

