import mindspore.nn as nn
import numpy as np
from mindspore.common.tensor import Tensor
import time
from mindspore.ops import operations as P
import mindspore.context as context
from mindspore import jit
import os
from mindspore import ops
from mindspore.ops import time_record
np.random.seed(10001)
mode = context.PYNATIVE_MODE if os.environ.get("MODE", "P") == "P" else context.GRAPH_MODE
# context.set_context(mode=context.PYNATIVE_MODE, device_target="CPU")
context.set_context(mode=mode, device_target="GPU")

SKIP_TEST_NUM = 5

repeat = 0
use_cell = False
start_time = []
end_time = []


    
if mode == context.PYNATIVE_MODE:
    class CellDense(nn.Cell):
        def __init__(self, activation):
            super(CellDense, self).__init__()
            weight = Tensor(np.random.randn(2048, 2048).astype(np.float32))
            bias = Tensor(np.random.randn(2048, ).astype(np.float32))
            self.dense = nn.Dense(2048, 2048, weight_init=weight, bias_init=bias, activation=activation)
            
        def construct(self, x):
            start_time.append(time.time())
            res = self.dense(x)
            end_time.append(time.time())
            return res
        
    class CompDense(nn.Cell):
        def __init__(self, activation="", has_bias=True):
            super(CompDense, self).__init__()
            activation_flag = activation != ""
            self.dense = P.Dense(has_bias, activation, activation_flag)
            self.weight = Tensor(np.random.randn(2048, 2048).astype(np.float32))
            self.bias = Tensor(np.random.randn(2048, ).astype(np.float32))

        def construct(self, x, weight=None, bias=None):
            start_time.append(time.time())
            res = self.dense(x, self.weight, self.bias)
            end_time.append(time.time())
            return res
else:
    class CellDense(nn.Cell):
        def __init__(self, activation):
            super(CellDense, self).__init__()
            weight = Tensor(np.random.randn(2048, 2048).astype(np.float32))
            bias = Tensor(np.random.randn(2048, ).astype(np.float32))
            self.dense = nn.Dense(2048, 2048, weight_init=weight, bias_init=bias, activation=activation)
            
        def construct(self, x):
            res = self.dense(x)
            return res
        
    class CompDense(nn.Cell):
        def __init__(self, activation="", has_bias=True):
            super(CompDense, self).__init__()
            activation_flag = activation != ""
            self.dense = P.Dense(has_bias, activation, activation_flag)
            self.weight = Tensor(np.random.randn(2048, 2048).astype(np.float32))
            self.bias = Tensor(np.random.randn(2048, ).astype(np.float32))

        def construct(self, x, weight=None, bias=None):
            res = self.dense(x, self.weight, self.bias)
            return res


class CellReduce(nn.Cell):
    def __init__(self, axis, keep_dims=False):
        """Initialize ReduceLogSumExp."""
        super().__init__()
        self.axis = axis
        self.exp = P.Exp()
        self.sum = P.ReduceSum(keep_dims)
        self.log = P.Log()
        self.max = P.ReduceMax()

    def construct1(self, x):
        x_max = self.max(x)
        return x_max

    def construct2(self, x):
        x_max = self.max(x)
        fp32 = Tensor(np.random.randn(8).astype(np.float32))
        sub = fp32 - x_max
        # sub = x - x_max
        return sub

    def construct3(self, x):
        x_max = self.max(x)
        exp = self.exp(x - x_max)
        return exp


    def construct4(self, x):
        x_max = self.max(x)
        exp = self.exp(x - x_max)
        sumexp = self.sum(exp, self.axis)
        return sumexp

    def construct5(self, x):
        x_max = self.max(x)
        exp = self.exp(x - x_max)
        sumexp = self.sum(exp, self.axis)
        logsumexp = self.log(sumexp)
        return logsumexp

    def construct6(self, x):
        x_max = self.max(x)
        fp32 = Tensor(np.random.randn(8).astype(np.float32))
        sub = fp32 - x_max
        exp = self.exp(sub)
        sumexp = self.sum(exp, self.axis)
        logsumexp = self.log(sumexp)
        res = logsumexp + x_max
        return res

    def construct(self, x):
        expand_num = int(os.getenv("EXPAND_NUM", "6"))
        if expand_num == 1:
            func = self.construct1
        elif expand_num == 2:
            func = self.construct2
        elif expand_num == 3:
            func = self.construct3
        elif expand_num == 4:
            func = self.construct4
        elif expand_num == 5:
            func = self.construct5
        else:
            func = self.construct6

        start_time.append(time.time())
        res = func(x)
        end_time.append(time.time())
        return res

class CompReduce(nn.Cell):

    def __init__(self, axis, keep_dims=False):
        """Initialize ReduceLogSumExp."""
        super().__init__()
        self.axis = axis
        self.composite_op = P.ReduceLogSumExp(axis)

    def construct(self, x):
        expand_num = int(os.getenv("EXPAND_NUM", "6"))
        if expand_num == 0:
            args = (x, self.axis, 0)  # forward inline
        else:
            args = (x, 0)  # composite kernel mod
            
        start_time.append(time.time())
        res = self.composite_op(*args) 
        end_time.append(time.time())
        return res
            

def test():
    if use_cell:
        reducelogsumexp = CellReduce(axis=0, keep_dims=True)
    else:
        reducelogsumexp = CompReduce(axis=0, keep_dims=True)

    reducelogsumexp.add_flags_recursive(fp16=True, fp32=True)  # this will enable mix precision cast to fp16
    # reducelogsumexp.add_flags_recursive(fp32=True)  # this will enable mix precision cast to fp32
    
    def forward(input_x):
        reduce = reducelogsumexp(input_x)
        return reduce

    np.random.seed(10001)
    # inputx = Tensor(np.random.randn(8).astype(np.float16))
    inputx = Tensor(np.random.randn(8).astype(np.float64))
    net_out = forward(inputx)

    if not repeat:
        exit()
    
    def _get_output():
        nonlocal net_out
        
        if isinstance(net_out, tuple):
            return net_out[0]  # index of Composite(ReduceLogSumExp) real output
        else:
            return net_out  # NN cell output is not a tuple

    out = _get_output()

    avg_time = []
    for i in range(repeat + SKIP_TEST_NUM):
        net_out = forward(out)
        out = _get_output()
    for start, end in zip(start_time, end_time):
        ms = (end - start) * 1000
        avg_time.append(ms)

    for i, ms in enumerate(avg_time):
        print("[Round {}]: {}".format(i, ms))
    print("Total Avg ms = ", sum(avg_time[SKIP_TEST_NUM:]) / (len(avg_time) - SKIP_TEST_NUM))

def test_setitem(test_case):
    avg_time = []
    print("repeat = ", repeat)
    if test_case == 0: # tensor_setitem_by_number
        for _ in range(repeat + SKIP_TEST_NUM):
            inputx = Tensor(np.random.randn(8, 8).astype(np.float64))
            # inputx = Tensor(np.random.randn(3, 3, 3, 3, 5).astype(np.float64))
            start_time.append(time.time())
            # _ = inputx[:]
            inputx[2] = 2
            end_time.append(time.time())
    elif test_case == 1: # tensor_setitem_by_bool
        for _ in range(repeat + SKIP_TEST_NUM):
            inputx = Tensor(np.random.randn(8, 8).astype(np.float64))
            start_time.append(time.time())
            inputx[True] = 2
            end_time.append(time.time())
            # print(inputx)
    elif test_case == 2: # tensor_setitem_by_slice
        # context.set_context(save_graphs=True, save_graphs_path= "py_tensor_setitem_by_slice")
        for _ in range(repeat + SKIP_TEST_NUM):
            inputx = Tensor(np.random.randn(5, 5, 5, 5, 5).astype(np.float64))
            start_time.append(time.time())
            inputx[1:3] = 2
            end_time.append(time.time())
    elif test_case == 2.1: # mid-dim tensor_setitem_by_slice
        for _ in range(repeat + SKIP_TEST_NUM):
            inputx = Tensor(np.random.randn(5, 5, 5, 5, 5).astype(np.float64))
            start_time.append(time.time())
            inputx[1][1:3] = 2
            end_time.append(time.time())
    elif test_case == 2.2: # last-dim tensor_setitem_by_slice
        for _ in range(repeat + SKIP_TEST_NUM):
            inputx = Tensor(np.random.randn(5, 5, 5, 5, 5).astype(np.float64))
            start_time.append(time.time())
            inputx[-1][1:3] = 2
            end_time.append(time.time())

    elif test_case == 3: # tensor_setitem_by_slice + number
        # context.set_context(save_graphs=True, save_graphs_path= "py_tensor_setitem_by_slice")
        for _ in range(repeat + SKIP_TEST_NUM):
            inputx = Tensor(np.random.randn(5, 5, 5).astype(np.float64))
            start_time.append(time.time())
            inputx[1][1:3] = 2
            end_time.append(time.time())
    
    elif test_case == 4: # tensor_setitem_by_number_with_tensor
        for _ in range(repeat + SKIP_TEST_NUM):
            inputx = Tensor(np.random.randn(8, 8, 8).astype(np.float64))
            inputy = Tensor(np.random.randn(8,).astype(np.float64))
            start_time.append(time.time())
            inputx[1] = inputy
            end_time.append(time.time())
    elif test_case == 5: # tensor_setitem_by_tensor
        for _ in range(repeat + SKIP_TEST_NUM):
            inputx = Tensor(np.random.randn(8, 8, 8).astype(np.float64))
            index = Tensor(1)
            start_time.append(time.time())
            inputx[index] = 2
            end_time.append(time.time())
    elif test_case == 6: # tensor_setitem_by_tuple
        for _ in range(repeat + SKIP_TEST_NUM):
            inputx = Tensor(np.random.randn(5, 5, 5).astype(np.float64))
            start_time.append(time.time())
            inputx[(1, 2)] = 2
            end_time.append(time.time())
    elif test_case == 7: # tensor_setitem_by_ellipsis_number
        for _ in range(repeat + SKIP_TEST_NUM):
            inputx = Tensor(np.random.randn(5, 5).astype(np.float64))
            start_time.append(time.time())
            inputx[...] = 2
            end_time.append(time.time())
    elif test_case == 8: # tensor_setitem_by_ellipsis_tensor
        for _ in range(repeat + SKIP_TEST_NUM):
            inputx = Tensor(np.random.randn(5, 5).astype(np.int64))
            value = Tensor(2)
            start_time.append(time.time())
            inputx[...] = value
            end_time.append(time.time())
    elif test_case == 9: # comp tensor_setitem
        for _ in range(repeat + SKIP_TEST_NUM):
            inputx = Tensor(np.random.randn(5, 5).astype(np.int64))
            inputy = Tensor(np.random.randn(5, 5).astype(np.int64))
            start_time.append(time.time())
            inputx[True] = 2
            inputy[(1, 2)] = 2
            end_time.append(time.time())
    elif test_case == 10: # yolo1
        for _ in range(repeat + SKIP_TEST_NUM):
            inputx = Tensor(np.zeros((9, 105)).astype(np.float32))
            value = Tensor(np.random.randn(105,).astype(np.float32))
            start_time.append(time.time())
            inputx[0] = value
            end_time.append(time.time())
    elif test_case == 11: # yolo2
        for _ in range(repeat + SKIP_TEST_NUM):
            inputx = Tensor(np.ones((7,)).astype(np.int32))
            value = Tensor(np.random.randn(4,).astype(np.float32))
            start_time.append(time.time())
            inputx[2:6] = value
            end_time.append(time.time())        
        # print(inputx)
        # print(inputy)
        
    elif test_case == 12: # getitem tuple
        for _ in range(repeat + SKIP_TEST_NUM):
            inputx = Tensor(np.ones((5,5,5)).astype(np.int32))
            start_time.append(time.time())
            _ = inputx [:,1, 2]
            end_time.append(time.time())        
        print(inputx)
    elif test_case == 13: # getitem tuple
        for _ in range(repeat + SKIP_TEST_NUM):
            inputx = Tensor(np.ones((41, 9)).astype(np.int32))
            start_time.append(time.time())
            _ = inputx [:, 2]
            end_time.append(time.time())        
        print(inputx)
    for start, end in zip(start_time, end_time):
        ms = (end - start) * 1000
        avg_time.append(ms)
    # print(avg_time)
    # for i, ms in enumerate(avg_time):
    #     print("[Round {}]: {}".format(i, ms))
    total_avg = sum(avg_time[SKIP_TEST_NUM:]) / (len(avg_time) - SKIP_TEST_NUM)
    # op_per = 0
    op_total_time = 0
    for k, v in time_record.items():
        if len(v) < SKIP_TEST_NUM+1:
            continue
        v = v[SKIP_TEST_NUM:]
        summ = round(sum(v), 3)
        op_total_time += summ
        avg = round(sum(v) / len(v), 3)
        per = round(avg / total_avg * 100, 3)
        # op_per += per
        print(k, " [", per,  "%] : ", avg, " (*", len(v), ") = ", summ)
    op_avg_time = op_total_time /  (len(avg_time) - SKIP_TEST_NUM)
    print("Total Avg ms = ", total_avg)
    print("Avg op ms = {} ({}%)".format(op_avg_time, round(op_avg_time / total_avg * 100, 3)))
    print("Python overhead ms = {}".format(round(total_avg - op_avg_time, 3)))


def test_getitem():
    inputx = Tensor(np.random.randn(8).astype(np.float64))
    # 1. tensor_index_by_integer
    # context.set_context(save_graphs=True, save_graphs_path= "tensor_index_by_integer")
    # print(inputx[-2])
    # print(inputx[0])
    
    # 2. tensor_index_by_slice  # StridedSlice
    # context.set_context(save_graphs=True, save_graphs_path= "tensor_index_by_slice")
    # print(inputx[0:2])  
    
    # 3. tensor_index_by_tensor  # Gather
    # context.set_context(save_graphs=True, save_graphs_path= "tensor_index_by_tensor")
    # t_index = Tensor(2)
    # print(inputx[t_index])
    
    # 4. tensor_index_by_list  # Gather
    # context.set_context(save_graphs=True, save_graphs_path= "tensor_index_by_list")
    print(inputx[[1,2]])


    # context.set_context(save_graphs=True, save_graphs_path= "tensor_index_by_tensor_list")
    # t1_index = Tensor(1)
    # t2_index = Tensor(2)
    # print(inputx[[t1_index, t2_index]])
    
    
def ana():
    func_time_map = {}
    with open("set_item2.log", "r") as f:
        for line in f:
            if "_time" not in line:
                continue
            func, time = line.split("=")
            print(func)
            print(time)
            func_time_map[func] = float(time.replace(" ", "").replace("\n", ""))
    
    print(func_time_map)
    total_time = max(func_time_map.values())
    print("Total time : {}".format(total_time))
    for func, time in func_time_map.items():
        print("Func {} time cost : {} ({}%)".format(func, round(time, 6), round(time / total_time, 4)*100))
    
    
def test_range():
    t1 = Tensor(1)
    t8 = Tensor(8)
    range = P.Range()
    range(t1, t8, t1)

def test_dense():
    if test_case == 0:
        x = Tensor(np.random.randn(32, 2048).astype(np.float32))
    elif test_case == 1:
        x = Tensor(np.random.randn(2, 32, 2048).astype(np.float32))
    elif test_case == 2:
        x = Tensor(np.random.randn(2, 32, 2048).astype(np.float32))

    if use_cell:
        if test_case == 2:
            activation = "softmax"
        else:
            activation = None
            
        dense_net = CellDense(activation=activation)
    else:
        if test_case == 2:
            activation = "Softmax"
        else:
            activation = ""
        dense_net = CompDense(activation=activation)
    net_out = dense_net(x)
    if not repeat:
        exit()
    
    def _get_output():
        nonlocal net_out
        
        if isinstance(net_out, tuple):
            return net_out[0]  # index of Composite(ReduceLogSumExp) real output
        else:
            return net_out  # NN cell output is not a tuple

    out = _get_output()
    net_out = dense_net(out)

    avg_time = []
    if mode == context.GRAPH_MODE:
        for i in range(repeat + SKIP_TEST_NUM):
            start_time.append(time.time())
            net_out = dense_net(out)
            end_time.append(time.time())
            out = _get_output()
    else:
        for i in range(repeat + SKIP_TEST_NUM):
            net_out = dense_net(out)
            out = _get_output()
            
    for start, end in zip(start_time, end_time):
        ms = (end - start) * 1000
        avg_time.append(ms)

    for i, ms in enumerate(avg_time):
        print("[Round {}]: {}".format(i, ms))
    print("Total Avg ms = ", sum(avg_time[SKIP_TEST_NUM:]) / (len(avg_time) - SKIP_TEST_NUM))
    # print(out)

if __name__ == "__main__":
    import sys
    if len(sys.argv) < 3:
        print("Usage: python test_custom_net.py <comp, cell> 10")
        exit()
        
    if sys.argv[1] == "cell":
       use_cell = True
    repeat = int(sys.argv[2])
    if not use_cell:
        import os
        # os.environ["USE_COMP"] = "1"
        os.environ["USE_COMP_ALL"] = "1"

    test_case = 0 # default
    if len(sys.argv) == 4:
        if "dense" in sys.argv[3]:
            test_case = sys.argv[3].replace("dense", "")
            if len(test_case) > 0:
                test_case = float(test_case)
            test_dense()
            exit()
        test_case = float(sys.argv[3])
    # test_getitem()
    test_setitem(test_case)
    # ana()
    # test_range()
    # test()
    