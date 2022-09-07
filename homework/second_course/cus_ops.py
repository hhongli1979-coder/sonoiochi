import numpy as np
import mindspore as ms
from mindspore import ops
from mindspore.ops import ms_kernel
from mindspore.nn import Cell

########################################
# 这里选用你使用的平台类型：CPU或者GPU #
########################################

ms.set_context(mode=ms.GRAPH_MODE, device_target="CPU")

## 作业一：基于pyfunc模式定义sin算子

# 首先，我们写一个基于numpy的计算正弦函数的python原生函数。

def sin_by_numpy(x):
    
    # 在这里书写你的计算逻辑
    # 提示：使用np.sin函数
    print('enter sin by numpy')
    print(x)
    print(type(x))
    # return [np.sin(i) for i in x]
    return np.sin(x)

def infer_shape(x):
    print('enter infer shape')
    print(x)
    print(type(x))
    # 在这里书写你的计算逻辑
    # 提示：
    #    1. 这里的输入x是算子输入张量的形状
    #    2. sin函数是逐元素计算，输入的形状和输出的一样
    return x

# 然后我们要定义两个函数，一个是张量形状的推导函数（infer_shape）,另一个是张量数据类型的推导函数（infer_dtype）。这里我们要注意：

# - 张量形状的推导函数是输入张量的形状；
# - 张量数据类型的推导函数是输入张量的数据类型。

def infer_dtype(x):
    print('enter infer dtype')
    print(x)
    print(type(x))
    # 在这里书写你的计算逻辑
    # 提示：
    #    1. 这里的输入x是算子输入张量的数据类型
    #    2. sin函数输入的数据类型和输出的一样
    return x

# 下面我们用上面的函数自定义一个算子，其输入包括

# - func：自定义算子的函数表达，这里我们用`sin_by_numpy`函数;
# - out_shape: 输出形状的推导函数，这里我们用`infer_shape`函数;
# - out_dtype: 输出数据类型的推导函数，这里我们用`infer_dtype`函数;
# - func_type: 自定义算子类型，这里我们用`"pyfunc"`。


sin_by_numpy_op = ops.Custom(func = sin_by_numpy,     # 这里填入自定义算子的函数表达
                             out_shape = infer_shape, # 这里填入输出形状的推导函数
                             out_dtype = infer_dtype, # 这里填入输出数据类型的推导函数
                             func_type = "pyfunc"     # 这里填入自定义算子类型
                            )

# 然后我们调用算子计算结果，直接运行下面的代码块获取结果，验证上面定义的正确性。

input_tensor = ms.Tensor([0,1, 0.2, 0.3, 0.4], dtype=ms.float32)
result_cus = sin_by_numpy_op(input_tensor)
print("====================================================")
print("sin_by_numpy_op", result_cus)

# 作为比较，我们用MindSpore自带的Sin算子作为比较。运行下面的代码块，并且比较输出结果和上面的结果，验证上面计算的正确性。

sin_ms = ops.Sin()
result = sin_ms(input_tensor)
print("====================================================")
print("sin", result)

# ## 作业二：利用hybrid类型的自定义算子实现三维张量的加法函数

# # 首先，我们写一个基于MindSpore Hybrid DSL书写一个计算三维张量相加的函数。

# # 注意：

# # - 对于输出张量使用 `output_tensor`，用法为：`output_tensor(shape, dtype)`；
# # - 所有的计算需要基于标量计算，如果是Tensor对象那么写清楚所有index；
# # - 基本循环的写法和Python一样，循环维度的表达可以使用 `range`。

# @ms_kernel
# def tensor_add_3d(x, y):
#     result = output_tensor(x.shape, x.dtype)

#     # 在这里书写你的计算逻辑
#     # 提示：
#     #    1. 你需要一个三层循环
#     #    2. 第i层循环的上界可以用x.shape[i]获得
#     #    3. 你需要基于每个元素表达计算，例如加法为 x[i, j, k] + y[i, j, k]
    
#     return result

# # 下面我们用上面的函数自定义一个算子。

# # 注意到基于`ms_kernel`的`hybrid`函数时，我们可以使用自动的形状和数据类型推导。

# # 因此我们只用给一个`func`输入（`func_type`的默认值为`"hybrid"`）。

# tensor_add_3d_op = ops.Custom(func = tensor_add_3d)

# # 然后我们调用算子计算结果，直接运行下面的代码块获取结果，验证上面定义的正确性。

# input_tensor_x = ms.Tensor(np.random.normal(0, 1, [2, 3, 4]).astype(np.float32))
# input_tensor_y = ms.Tensor(np.random.normal(0, 1, [2, 3, 4]).astype(np.float32))
# result_cus = tensor_add_3d_op(input_tensor_x, input_tensor_y)
# print("====================================================")
# print("hubrid, tensor_add_3d_op", result_cus)

# # 同时我们可以使用`pyfunc`模式验证上面定义的正确性。

# # 这里我们不需要重新定义算子计算函数`tensor_add_3d`，直接将`func_type`改为`"pyfunc"`即可。

# # 注意`pyfunc`模式时我们需要手写类型推导函数。

# def infer_shape_py(x, y):
#     return x

# def infer_dtype_py(x, y):
#     return x

# tensor_add_3d_py_func = ops.Custom(func = tensor_add_3d,
#                                    out_shape = infer_shape_py,
#                                    out_dtype = infer_dtype_py,
#                                    func_type = "pyfunc")

# result_pyfunc = tensor_add_3d_py_func(input_tensor_x, input_tensor_y)
# print("====================================================")
# print("pyfunc, tensor_add_3d_py", result_pyfunc)