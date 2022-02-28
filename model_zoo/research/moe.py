import mindspore as ms

class Dispatch(ms.nn.Cell):
    def __init__(self, expert_number):
        super().__init__()
        self.expert_number = expert_number
        self.reshape = ms.ops.Reshape()
        self.concat = ms.ops.Concat()
        self.zeros = ms.ops.Zeros()
        self.add = ms.ops.AddN()

    def set_indices_in(self, indices_in):
        self.indices_in = indices_in

    def get_indices_out(self):
        return self.indices_out

    def construct(self, data):  #forward, rearrange data for top-k experts and corresponding indices
        dispatch = []
        indices_out = []
        for _ in range(self.expert_number):
            dispatch.append([])
            indices_out.append([])
        for uid,(idx,dat) in enumerate(zip(self.indices_in, data)):
            dat = self.reshape(dat, (1, dat.shape[0]))
            if len(dispatch[idx]) == 0:
                dispatch[idx] = dat
                indices_out[idx] = [uid]
            else:
                dispatch[idx] = self.concat((dispatch[idx], dat))
                indices_out[idx] = indices_out[idx]+[uid]
        self.indices_out = [y for x in indices_out for y in x]
        return dispatch

    def bprop(self, data, out, dout):  #backward, back-propagation, rearrange gradients by original indices
        dall = None
        for one in dout:
            if dall == None:
                dall = one
            else:
                dall = self.concat((dall, one))
        do = self.zeros(dall.shape, ms.float32)
        for idx_target, idx_source in enumerate(self.indices_out):
            do[idx_target] = self.add((do[idx_target], dall[int(idx_source)]))    
        return do

class Combine(ms.nn.Cell):
    def __init__(self):
        super().__init__()
        self.zeros = ms.ops.Zeros()
        self.add = ms.ops.AddN()

    def set_indices(self, indices):
        self.indices = indices

    def construct(self, data):  #forward, rearrange expert's outputs by according to indices
        O = self.zeros(data.shape, ms.float32)
        for idx_target, idx_source in enumerate(self.indices):
            O[idx_target] = self.add((O[idx_target], data[int(idx_source)]))
        return O

    def bprop(self, data, out, dout):  #backward, back-propagation, rearrange gradients by corresponding indices
        do = self.zeros(dout.shape, ms.float32) 
        for idx_target, idx_source in enumerate(self.indices):
            do[idx_target] = self.add((do[idx_target], dout[int(idx_source)])) 
        return do

class Route(ms.nn.Cell):
    def __init__(self, experts, topn=1, multiply_by_gates=0):
        super().__init__()
        self.experts = experts
        self.topn = topn
        self.multiply_by_gates = multiply_by_gates
        self.gate_weights =  ms.Parameter(ms.Tensor([
               [0.1,0.5,0.9],
               [0.9,0.5,0.1],
            ], ms.float32), requires_grad=True)  #fixed gate-weights just for demo

        self.matmul = ms.ops.MatMul()
        self.topk = ms.ops.TopK(sorted=False)
        self.softmax = ms.nn.Softmax(1)
        self.concat = ms.ops.Concat(0)
        self.zeros = ms.ops.Zeros()
        self.gather = ms.ops.Gather()
        self.mul = ms.ops.Mul()    
        self.reducesumkeepdimnot = ms.ops.ReduceSum(keep_dims=False)    
        self.scatter = ms.ops.ScatterNd()  #ScatterNd():>=version-1.1;  ScatterNdAdd
        self.flatten = ms.ops.Flatten()
        self.reducemeankeepdimyes = ms.ops.ReduceMean(keep_dims=True)
        self.squaredifference = ms.ops.SquaredDifference()
        self.pow = ms.ops.Pow()

        self.dispatch = Dispatch(len(self.experts))
        self.combine = Combine()

    def construct(self, data_inputs):
        gates_weighted = self.matmul(data_inputs, self.gate_weights)
        gates_weighted = self.softmax(gates_weighted)  #softmax-location-#1: among all experts
        gates_top_value, gates_top_index = self.topk(gates_weighted, self.topn)
        gates_topk_index = gates_top_index[:, :self.topn]
        gates_topk_value = gates_top_value[:, :self.topn]
        #gates_topk_value = self.softmax(gates_topk_value)  #softmax-location-#2: among top-k experts
        
        indices = gates_topk_index.asnumpy().flatten()
        expert_count = [0] * len(self.experts)
        for idx in indices:
           expert_count[idx] += 1   

        self.dispatch.set_indices_in(indices)  #can be set as argument in dispatch funtion
        experts_dispatched = self.dispatch(data_inputs)

        expert_max = max(expert_count)  #pad for fixed shape tensor
        for i in range(len(self.experts)):
            less = expert_max - expert_count[i]
            if less > 0 and less < expert_max:
                shape = [less] + list(data_inputs.shape[1:])
                pad = self.zeros(tuple(shape), ms.float32)
                experts_dispatched[i] = self.concat((experts_dispatched[i], pad))

        experts_stitched = None
        for i in range(len(self.experts)):  #parallel-execution
            if len(experts_dispatched[i]) > 0:
                experts_computed = self.experts[i](experts_dispatched[i])
                experts_computed = self.gather(experts_computed, ms.Tensor([i for i in range(expert_count[i])], ms.int32) ,0)  #un-pad
                if experts_stitched == None:
                    experts_stitched = experts_computed
                else:
                    experts_stitched = self.concat((experts_stitched, experts_computed))

        self.combine.set_indices(self.dispatch.get_indices_out())
        experts_combined = self.combine(experts_stitched)

        if self.multiply_by_gates:
            experts_gathered = self.gather(gates_weighted, ms.Tensor([i for i in range(gates_weighted.shape[0])], ms.int32), 0)
            experts_combined = self.mul(experts_combined, experts_gathered) 

        #gates_scattered = self.scatter(ms.Parameter(self.zeros(gates_weighted.shape, ms.float32)), gates_topk_index, gates_topk_value)  #NEED-NOT: ScatterNdAdd not Parameter
        gates_scattered = self.scatter(ms.Tensor([[i,j[0]] for i,j in enumerate(gates_topk_index.asnumpy())],ms.int32), self.flatten(gates_topk_value), gates_weighted.shape)  #NEED: ScatterNd by axis
        importance = self.reducesumkeepdimnot(gates_scattered, 0)
        load = self.reducesumkeepdimnot(ms.Tensor((gates_scattered>0).asnumpy(), ms.float32), 0)
        auxiliary_loss = self._coefficient_of_variation_squared(importance) + self._coefficient_of_variation_squared(load)

        return experts_combined, auxiliary_loss

    def _coefficient_of_variation_squared(self, x, eps=1e-10):
        if x.shape[0] == 1:
            return ms.Tensor([0])
        mean = self.reducemeankeepdimyes(x, 0)
        var = self.reducemeankeepdimyes(self.squaredifference(x, mean), 0)
        return var / (self.pow(mean, 2) + eps)

    def weight(self):
        return 'Route.gate_weights:'+str(self.gate_weights.asnumpy()).replace('\n',',')

class Expert(ms.nn.Cell):
    def __init__(self, input_size, hidden_size, output_size):
        super(self.__class__, self).__init__()
        self.fc01 = ms.nn.Dense(input_size, hidden_size)
        self.relu = ms.nn.ReLU()
        self.fc02 = ms.nn.Dense(hidden_size, output_size)
        self.soft = ms.nn.LogSoftmax(1)

    def construct(self, x):
        o = self.fc01(x)
        o = self.relu(o)
        o = self.fc02(o)
        o = self.soft(o)
        return o

class Network(ms.nn.Cell):
    def __init__(self, input_size, hidden_size, output_size, experts_number):
        super().__init__()
        self.route = Route(experts=ms.nn.CellList([Expert(input_size=input_size, hidden_size=hidden_size, output_size=output_size) for _ in range(experts_number)]))

    def construct(self, x):
        o, auxiliary_loss = self.route(x)
        return o, auxiliary_loss

class MSELoss(ms.nn.Cell):
    def __init__(self):
        super().__init__()
        self.square = ms.ops.Square()
        self.reduce_mean = ms.ops.ReduceMean()

    def construct(self, outputs, target):
        output = outputs[0]
        auxiliary_loss = outputs[1]
        distance = self.square(output - target)
        dominant_loss = self.reduce_mean(distance) 
        loss = dominant_loss + auxiliary_loss
        return loss, dominant_loss, auxiliary_loss

class OutputLossGraph(ms.nn.Cell):
    def __init__(self, backbone_network, loss_function):
        super().__init__()
        self.backbone_network = backbone_network
        self.loss_function = loss_function

    def construct(self, inputs, target):
        outputs = self.backbone_network(inputs)
        output = outputs[0]
        auxiliary_loss = outputs[1]
        loss, dominant_loss, auxiliary_loss = self.loss_function(outputs, target)
        return output, loss, dominant_loss, auxiliary_loss

class Dataset:
    def __init__(self, classes_number):
        self.X = ms.Tensor([
                        [0.1,0.9],
                        [0.8,0.8],
                        [0.9,0.1],
                        [0.8,0.8],
                        [0.9,0.1],
                        [0.9,0.1],
                      ], ms.float32)
        self.Y = ms.Tensor([[1 if d==i else 0 for d in range(classes_number)] for i in [
                        0,
                        1,
                        2,
                        1,
                        2,
                        2,
                      ]], ms.float32)
    def batch(self):
        return self.X, self.Y

def train(data_size=2, hidden_size=7, classes_number=3, experts_number=3):
    import os; os.environ['GLOG_v'] = '3'
    ms.common.set_seed(122333)  
    ms.context.set_context(mode=ms.context.PYNATIVE_MODE, device_target="GPU", save_graphs=False, save_graphs_path="./graphs/")
    criterion = MSELoss()
    dataset = Dataset(classes_number=classes_number)
    network = Network(input_size=data_size, hidden_size=hidden_size, output_size=classes_number, experts_number=experts_number)
    network.set_train(mode=True)
    top = OutputLossGraph(network, criterion)
    optimizer = ms.nn.SGD(network.get_parameters(), learning_rate=0.01)  #Adam
    gradienter = ms.ops.composite.GradOperation(get_by_list=True)

    for i in range(10):
        X,Y = dataset.batch()
        arguments = X, Y
        if ms.context.get_context("mode") == ms.context.PYNATIVE_MODE:
            if ms.common.api._pynative_exec.check_graph(top, *arguments): print('graph checked')
            if not ms.common.api._pynative_exec.check_run(top, *arguments):
                top.set_grad()            
                output, loss, dominant_loss, auxiliary_loss = top(*arguments)  #output=network(X); loss=criterion(output, Y) the two-steps must be in one-Cell
                if i%1==0: print('i=',i,'output=',ms.ops.Argmax()(output),' ','loss=',loss, 'dominant_loss=', dominant_loss, 'auxiliary_loss=', auxiliary_loss)
            ms.common.api._pynative_exec.grad(gradienter, top, optimizer.parameters, *arguments)
            gradient = ms.common.api._pynative_exec(top, *arguments)
            ms.common.api._pynative_exec.clear_grad(top, *arguments)
            success = optimizer(gradient)
        else:
            raise('not support graph mode.')
        print()
    print('output=',ms.ops.Argmax()(output),' ','loss=',loss)
    print('weight=',network.route.weight())

if __name__ == '__main__':
    train()
