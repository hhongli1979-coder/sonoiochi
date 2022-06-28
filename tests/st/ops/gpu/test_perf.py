import numpy as np
import time
from mindspore import Tensor, Parameter
from mindspore.ops.functional import vmap
from mindspore.ops import functional as F
from mindspore.ops import operations as P
from mindspore.common.api import ms_function, _pynative_executor

import mindspore.context as context
context.set_context(device_target="CPU")

def test_vmap():
    """
    Feature: gatherd kernel.
    Description: test the rightness of gatherd vmap feature.
    Expectation: Success.
    """

    #def cal_gatherd(x, dim, index):
    #    return P.GatherD()(x, dim, index)
    def cal_apply_adagrad_a_d(var, gradient_accumulator, gradient_squared_accumulator, grad, lr, l1, l2, global_step):
        return P.ApplyAdagradDA(use_locking=False)(var, gradient_accumulator, gradient_squared_accumulator,
                                                   grad, lr, l1, l2, global_step)

    var = Parameter(Tensor(np.array([[[[0.6, 0.6, 0.6, 0.6], [0.6, 0.6, 0.6, 0.6], [0.6, 0.6, 0.6, 0.6]],
                            [[0.4, 0.4, 0.4, 0.4], [0.4, 0.4, 0.4, 0.4], [0.4, 0.4, 0.4, 0.4]]],
                            [[[0.1, 0.1, 0.1, 0.1], [0.1, 0.1, 0.1, 0.1], [0.1, 0.1, 0.1, 0.1]],
                             [[0.5, 0.5, 0.5, 0.5], [0.5, 0.5, 0.5, 0.5], [0.5, 0.5, 0.5, 0.5]]]], dtype=np.float16)), name="var")
    grad_accum = Parameter(Tensor(np.array([[[[0.1, 0.1, 0.1, 0.1], [0.1, 0.1, 0.1, 0.1], [0.1, 0.1, 0.1, 0.1]],
                            [[0.3, 0.3, 0.3, 0.3], [0.3, 0.3, 0.3, 0.3], [0.3, 0.3, 0.3, 0.3]]],
                            [[[0.1, 0.1, 0.1, 0.1], [0.1, 0.1, 0.1, 0.1], [0.1, 0.1, 0.1, 0.1]],
                             [[0.5, 0.5, 0.5, 0.5], [0.5, 0.5, 0.5, 0.5], [0.5, 0.5, 0.5, 0.5]]]], dtype=np.float16)), name="gradient_accumulator")
    grad_squared_accum = Parameter(Tensor(np.array([[[[0.2, 0.2, 0.2, 0.2], [0.2, 0.2, 0.2, 0.2], [0.2, 0.2, 0.2, 0.2]],
                            [[0.1, 0.1, 0.1, 0.1], [0.1, 0.1, 0.1, 0.1], [0.1, 0.1, 0.1, 0.1]]],
                            [[[0.1, 0.1, 0.1, 0.1], [0.1, 0.1, 0.1, 0.1], [0.1, 0.1, 0.1, 0.1]],
                             [[0.2, 0.2, 0.2, 0.2], [0.2, 0.2, 0.2, 0.2], [0.2, 0.2, 0.2, 0.2]]]], dtype=np.float16))
    grad = Tensor(np.array([[[[0.3, 0.3, 0.3, 0.3], [0.3, 0.3, 0.3, 0.3], [0.3, 0.3, 0.3, 0.3]],
                            [[0.4, 0.4, 0.4, 0.4], [0.4, 0.4, 0.4, 0.4], [0.4, 0.4, 0.4, 0.4]]],
                            [[[0.1, 0.1, 0.1, 0.1], [0.1, 0.1, 0.1, 0.1], [0.1, 0.1, 0.1, 0.1]],
                             [[0.2, 0.2, 0.2, 0.2], [0.2, 0.2, 0.2, 0.2], [0.2, 0.2, 0.2, 0.2]]]], dtype=np.float16)), name="gradient_squared_accumulator")
    lr = Tensor(np.array([[0.001, 0.001, 0.001, 0.001], [0.001, 0.001, 0.001, 0.001], [0.001, 0.001, 0.001, 0.001]], dtype=np.float16))
    l1 = Tensor(np.array([[0.001, 0.001, 0.001, 0.001], [0.001, 0.001, 0.001, 0.001], [0.001, 0.001, 0.001, 0.001]], dtype=np.float16))
    l2 = Tensor(np.array([[0.001, 0.001, 0.001, 0.001], [0.001, 0.001, 0.001, 0.001], [0.001, 0.001, 0.001, 0.001]], dtype=np.float16))
    global_step = Tensor(np.array([[2, 2, 2, 2], [2, 2, 2, 2], [2, 2, 2, 2]], dtype=np.int32))


    x = F.sub(x, 0)                     # 【注意】执行一条无关的计算，排除设配初始化时间的影响
    _pynative_executor.sync()
  
    # 调用双层vmap接口，用于验证batch轴为多维的场景是否正确。每调用一次逻辑维度降一维，如x入参维度为[2, 2, 3, 4]，调用外层vmap（轴索引为-1）后，
    # 其逻辑维度变为[2, 2, 3]，调用内层vmap（轴索引为-1）后，其逻辑维度变为[2, 2]。这里x的轴索引都设为-1，用于验证VmapRule中轴传递是否正确，开
    # 发者验证时可设为与自己核函数Batch轴不一致的任意轴即可，如果是以0轴为batch轴则推荐统一设为-1。
    #vmap_gatherd = vmap(vmap(cal_gatherd, in_axes=(-1, None, -1)), in_axes=(-1, None, -1))
    #vmap_adagrad_da = vmap(vmap(cal_apply_adagrad_a_d, in_axes=(
     #       -1, -1, -1, -1, -1, -1, -1, -1), out_axes=(-1, -1, -1)),  in_axes=(
      #      -1, -1, -1, -1, -1, -1, -1, -1), out_axes=(-1, -1, -1))
	vmap_adagrad_da = vmap(vmap(cal_apply_adagrad_a_d, in_axes=(0, 0, 0, 0, 0, 0, 0, 0), out_axes=(0, 0, 0)),
						   in_axes=(0, 0, 0, 0, 0, 0, 0, 0), out_axes=(0, 0, 0))

    # End to end vmap duration.
    start_time = time.perf_counter()
    #_ = vmap_gatherd(x, gather_dim,  y)
    _ = vmap_adagrad_da(var, grad_accum, grad_squared_accum, grad, lr, l1, l2, global_step)
    _pynative_executor.sync()           # 【注意】PyNative保证结果执行完再执行之后的语句
    end_time = time.perf_counter()
    vmap_e2e_dur = end_time - start_time

    # Pure vmap execute duration.
    start_time = time.perf_counter()
    #outputs = vmap_gatherd(x, gather_dim,  y)
    outputs = vmap_adagrad_da(var, grad_accum, grad_squared_accum, grad, lr, l1, l2, global_step)
    _pynative_executor.sync()
    end_time = time.perf_counter()
    vmap_dur = end_time - start_time

    #  # Pure vmap average execute duration of 100 times.
    #  vmap_durs = []
    #  repeat_time = 100
    #  for i in range(repeat_time):
    #      start_time = time.perf_counter()
    #      outputs = vmap_gatherd(x, gather_dim,  y)
    #      _pynative_executor.sync()
    #      if i > 0:
    #          end_time = time.perf_counter()
    #          vmap_durs.append(end_time - start_time)
    #
    #  vmap_dur = sum(vmap_durs)/len(vmap_durs)

    @ms_function                       # 【注意】由于Vmap特性在PyNative模式下基于ms_function实现，统一基准，for循环实现也基于ms_function
    def manually_batched(var, grad_accum, grad_squared_accum, grad, lr, l1, l2, global_step):
        output = []
        for i in range(lr.shape[0]):
            inner_output = []
            # 考虑到ci看护，上库用例可将内层for循环替换为vmap实现。
            for j in range(lr.shape[1]):
                inner_output.append(cal_apply_adagrad_a_d(var[:,:,j,i],  grad_accum[:,:,j,i], grad_squared_accum[:,:,j,i], grad[:,:,j,i], lr[:,:,j,i], l1[:,:,j,i], l2[:,:,j,i], global_step[:,:,j,i]))
            output.append(F.stack(inner_output))
        return F.stack(output)
	
	@ms_function                       # 【注意】由于Vmap特性在PyNative模式下基于ms_function实现，统一基准，for循环实现也基于ms_function
    def manually_batched_list(var_list, grad_accum_list, grad_squared_accum_list, grad_list, lr_list, l1_list, l2_list, global_step_list):
        output = []
        for i in range(len(var_list)):
            inner_output = []
            # 考虑到ci看护，上库用例可将内层for循环替换为vmap实现。
            #for j in range(lr.shape[1]):
            out = cal_apply_adagrad_a_d(var_list[i],  grad_accum[i], grad_squared_accum[i], grad[i], lr[i], l1[i], l2[i], global_step[i])
            output.append(out)
        return F.stack(output)

	input_var_list = []
	input_accum_list = []
	input_squ_accum_list = []
	input_grad_list = []
	input_lr_list = []
	input_l1_list = []
	input_l2_list = []
	input_global_step_list = []
	for i in range(3):
		for j in range(4):
			parameter_name = "var_".join(str(i)).join("_").join(str(j))
			input_var_list.append(Parameter(var[i,j,:,:], name = parameter_name))
			parameter_name = "accum".join(str(i)).join("_").join(str(j))
			input_var_list.append(Parameter(grad_accum[i,j,:,:], name = parameter_name))
			parameter_name = "squ_accum".join(str(i)).join("_").join(str(j))
			input_var_list.append(Parameter(grad_squared_accum[i,j,:,:], name = parameter_name))
			parameter_name = "grad_".join(str(i)).join("_").join(str(j))
			input_var_list.append(Parameter(grad[i,j,:,:], name = parameter_name))
			parameter_name = "lr_".join(str(i)).join("_").join(str(j))
			input_var_list.append(Parameter(lr[i,j], name = parameter_name))
			parameter_name = "l1_".join(str(i)).join("_").join(str(j))
			input_var_list.append(Parameter(l1[i,j], name = parameter_name))
			parameter_name = "l2_".join(str(i)).join("_").join(str(j))
			input_var_list.append(Parameter(l2[i,j], name = parameter_name))
			parameter_name = "global_step_".join(str(i)).join("_").join(str(j))
			input_var_list.append(Parameter(global_step[i,j], name = parameter_name))
	

    # End to end for-loop duration.
    start_time = time.perf_counter()
    #_ = manually_batched(var, grad_accum, grad_squared_accum, grad, lr, l1, l2, global_step)
    _ = manually_batched_list(input_var_list, input_accum_list, input_squ_accum_list, input_grad_list, input_lr_list, input_l1_list, input_l2_list, input_global_step_list)
    _pynative_executor.sync()
    end_time = time.perf_counter()
    manual_e2e_dur = end_time - start_time

    # Pure for-loop execute duration.
    start_time = time.perf_counter()
    #expect = manually_batched(var, grad_accum, grad_squared_accum, grad, lr, l1, l2, global_step)
    expect = manually_batched_list(input_var_list, input_accum_list, input_squ_accum_list, input_grad_list, input_lr_list, input_l1_list, input_l2_list, input_global_step_list)
    _pynative_executor.sync()
    end_time = time.perf_counter()
    manual_dur = end_time - start_time

    #  # Pure for-loop average execute duration of 100 times.
    #  manual_durs = []
    #  for i in range(repeat_time):
    #      start_time = time.perf_counter()
    #      expect = manually_batched(x, gather_dim, y)
    #      _pynative_executor.sync()
    #      if i > 0:
    #          end_time = time.perf_counter()
    #          manual_durs.append(end_time - start_time)
    #
    #  manual_dur = sum(manual_durs)/len(manual_durs)

    print("Manual end to end perf: {} s, execution perf: {} s".format(manual_e2e_dur, manual_dur))
    print("Vmap end to end perf: {} s, execution perf: {} s".format(vmap_e2e_dur, vmap_dur))
    # Manual end to end perf: 3.0077049800020177 s, execution perf: 0.0039058799884514883 s
    # Vmap end to end perf: 0.18506885999522638 s, execution perf: 0.00055647999397479 s

    assert manual_dur >= vmap_dur
    assert np.allclose(outputs.asnumpy(), expect.asnumpy())
