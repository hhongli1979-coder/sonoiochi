from ..share.ops.primitive.test_dynamic_shape_apply_rms_prop_d import ApplyRMSPropFactory
from ..share.ops.primitive.test_dynamic_shape_apply_rms_prop_d import MyApplyRMSProp
from mindspore.common.parameter import Parameter
from mindspore.common.initializer import initializer
from mindspore import Tensor
import numpy as np
import mindspore as ms
import pytest

'''
TEST_SUMMARY: test operator ApplyAdadelta, input_shape=(3, 3)
'''


def test_apply_shape_3x3():
    s = (3,3)
    fact = ApplyRMSPropFactory(var_shape=s, mean_square_shape=s, moment_shape=s,grad_shape=s,use_locking=False,
                                lr=0.001, decay=0.1, momentum=0.1, epsilon=0.1)
    fact.forward_cmp()

def test_apply_shape_16x16():
    s = (16,16)
    fact = ApplyRMSPropFactory(var_shape=s, mean_square_shape=s, moment_shape=s,grad_shape=s,use_locking=False,
                                lr=0.001, decay=0.1, momentum=0.1, epsilon=0.1)
    fact.forward_cmp()


def tesst_apply_shape_32x32():
    s = (32,32)
    fact = ApplyRMSPropFactory(var_shape=s, mean_square_shape=s, moment_shape=s,grad_shape=s,use_locking=False,
                                lr=0.001, decay=0.1, momentum=0.1, epsilon=0.1)
    fact.forward_cmp()
def tesst_apply_shape_3x3_float32():
    s = (16,16)
    fact = ApplyRMSPropFactory(var_shape=s, mean_square_shape=s, moment_shape=s,grad_shape=s,use_locking=False,
                                lr=0.001, decay=0.1, momentum=0.1, epsilon=0.1,dtype1=np.float16,dtype2=np.float16,
                               dtype3=np.float16,dtype4=np.float16)
    fact.forward_cmp()

def tesst_apply_shape_3x3_float64():
    s = (16,16)
    fact = ApplyRMSPropFactory(var_shape=s, mean_square_shape=s, moment_shape=s,grad_shape=s,use_locking=False,
                                lr=0.001, decay=0.1, momentum=0.1, epsilon=0.1,dtype1=np.float64,dtype2=np.float64,
                               dtype3=np.float64,dtype4=np.float64)
    fact.forward_cmp()

'''
TEST_SUMMARY: test operator ApplyAdadelta, input_shape=(16, 1024)
'''

#
# def test_applyadadelta_input_shape_16x1024():
#     fact = ApplyAdadeltaFactory(var_shape=(16, 1024), accum_shape=(16, 1024),
#                                 accum_update_shape=(16, 1024), lr=0.002, rho=0.1, epsilon=0.01,
#                                 grad=(16, 1024), dtype=np.float32)
#     fact.forward_cmp()
#
#
# '''
# TEST_SUMMARY: test operator ApplyAdadelta, input_shape=(8, 16, 8)
# '''
#
#
# def test_applyadadelta_input_shape_8x16x8():
#     fact = ApplyAdadeltaFactory(var_shape=(8, 16, 8), accum_shape=(8, 16, 8),
#                                 accum_update_shape=(8, 16, 8), lr=0.001, rho=0.1, epsilon=0.1,
#                                 grad=(8, 16, 8), dtype=np.float32)
#     fact.forward_cmp()
#
#
# '''
# TEST_SUMMARY: test operator ApplyAdadelta, input_shape=(8, 16, 8, 4)
# '''
#
#
# def test_applyadadelta_input_shape_8x16x8x4():
#     fact = ApplyAdadeltaFactory(var_shape=(8, 16, 8, 4), accum_shape=(8, 16, 8, 4),
#                                 accum_update_shape=(8, 16, 8, 4), lr=0.001, rho=0.1, epsilon=0.1,
#                                 grad=(8, 16, 8, 4), dtype=np.float32)
#     fact.forward_cmp()
#
#
# '''
# TEST_SUMMARY: test operator ApplyAdadelta, input_shape=(3, 3), dtype=fp16
# '''
#
#
# def test_applyadadelta_input_shape_3x3_fp16():
#     fact = ApplyAdadeltaFactory(var_shape=(3, 3), accum_shape=(3, 3), accum_update_shape=(3, 3),
#                                 lr=0.001, rho=0.1, epsilon=0.1, grad=(3, 3), dtype=np.float16)
#     fact.forward_cmp()
#
#
# '''
# TEST_SUMMARY: test operator ApplyAdadelta, m not equle with input_shape
# '''
#
#
# def test_applyadadelta_input_shape_3x3_accum_2x2():
#     fact = ApplyAdadeltaFactory(var_shape=(3, 3), accum_shape=(2, 2), accum_update_shape=(3, 3),
#                                 lr=0.001, rho=0.1, epsilon=0.1, grad=(3, 3), dtype=np.float32)
#     with pytest.raises(ValueError) as err:
#         out = fact.forward_mindspore_impl()
#     assert "For 'ApplyAdadelta', the 'accum_shape' should be = var_shape: [3, 3], " \
#            "but got [2, 2]." in str(err.value)
#
#
# '''
# TEST_SUMMARY: test operator ApplyAdadelta, v not equle with input_shape
# '''
#
#
# def test_applyadadelta_input_shape_3x3_accum_update_shape_2x2():
#     fact = ApplyAdadeltaFactory(var_shape=(3, 3), accum_shape=(3, 3), accum_update_shape=(2, 2),
#                                 lr=0.001, rho=0.1, epsilon=0.1, grad=(3, 3), dtype=np.float32)
#     with pytest.raises(ValueError) as err:
#         out = fact.forward_mindspore_impl()
#     assert "For 'ApplyAdadelta', the 'accum_update_shape' should be = var_shape: [3, 3], " \
#            "but got [2, 2]." in str(err.value)
#
#
# '''
# TEST_SUMMARY: test operator ApplyAdadelta, grad not equle with input_shape
# '''
#
#
# def test_applyadadelta_input_shape_3x3_grad_2x2():
#     fact = ApplyAdadeltaFactory(var_shape=(3, 3), accum_shape=(3, 3), accum_update_shape=(3, 3),
#                                 lr=0.001, rho=0.1, epsilon=0.1, grad=(2, 2), dtype=np.float32)
#     with pytest.raises(ValueError) as err:
#         out = fact.forward_mindspore_impl()
#     assert "For 'ApplyAdadelta', the 'grad_shape' should be = var_shape: [3, 3], " \
#            "but got [2, 2]." in str(err.value)
#
#
# '''
# TEST_SUMMARY: For 'ApplyAdadelta' the type of `var` should be Parameter
# '''
#
#
# # 忽略PyNative模式
# @pytest.mark.parametrize("var", [1, (0.2,), [3], Tensor(0.1)])
# def test_applyadadelta_var_1(var):
#     var = var
#     accum = Parameter(initializer(1, (3, 3), ms.float32), name="accum")
#     accum_update = Parameter(initializer(1, (3, 3), ms.float32), name="accum_update")
#     lr = Tensor([0.001], ms.float32)
#     rho = Tensor([0.1], ms.float32)
#     epsilon = Tensor([0.001], ms.float32)
#     grad = Tensor(np.random.random((3, 3)), ms.float32)
#     with pytest.raises(TypeError) as err:
#         fact = ApplyAdadeltaFactory(var_shape=(3, 3), accum_shape=(3, 3), accum_update_shape=(3, 3),
#                                     lr=0.001, rho=0.1, epsilon=0.1, grad=(3, 3), dtype=np.float32)
#         out = fact.forward_mindspore_impl_1(var=var, accum=accum, accum_update=accum_update, lr=lr,
#                                             rho=rho, epsilon=epsilon, grad=grad)
#     assert "should be a Parameter" in str(err.value)
#
#
# '''
# TEST_SUMMARY: For 'ApplyAdadelta' the type of `accum` should be Parameter
# '''
#
#
# # 忽略PyNative模式
# @pytest.mark.parametrize("accum", [1, (0.2,), [3], Tensor(0.1)])
# def test_applyadadelta_accum_shape_1(accum):
#     var = Parameter(initializer(1, (3, 3), ms.float32), name="var")
#     accum = accum
#     accum_update = Parameter(initializer(1, (3, 3), ms.float32), name="accum_update")
#     lr = Tensor([0.001], ms.float32)
#     rho = Tensor([0.1], ms.float32)
#     epsilon = Tensor([0.001], ms.float32)
#     grad = Tensor(np.random.random((3, 3)), ms.float32)
#     with pytest.raises(TypeError) as err:
#         fact = ApplyAdadeltaFactory(var_shape=(3, 3), accum_shape=(3, 3), accum_update_shape=(3, 3),
#                                     lr=0.001, rho=0.1, epsilon=0.1, grad=(3, 3), dtype=np.float32)
#         out = fact.forward_mindspore_impl_1(var=var, accum=accum, accum_update=accum_update, lr=lr,
#                                             rho=rho, epsilon=epsilon, grad=grad)
#     assert "should be a Parameter" in str(err.value)
#
#
# '''
# TEST_SUMMARY: For 'ApplyAdadelta' the type of `accum_update` should be Parameter
# '''
#
#
# # 忽略PyNative模式
# @pytest.mark.parametrize("accum_update", [1, (0.2,), [3], Tensor(0.1)])
# def test_applyadadelta_accum_update_shape_1(accum_update):
#     var = Parameter(initializer(1, (3, 3), ms.float32), name="var")
#     accum = Parameter(initializer(1, (3, 3), ms.float32), name="accum")
#     accum_update = accum_update
#     lr = Tensor([0.001], ms.float32)
#     rho = Tensor([0.1], ms.float32)
#     epsilon = Tensor([0.001], ms.float32)
#     grad = Tensor(np.random.random((3, 3)), ms.float32)
#     with pytest.raises(TypeError) as err:
#         fact = ApplyAdadeltaFactory(var_shape=(3, 3), accum_shape=(3, 3), accum_update_shape=(3, 3),
#                                     lr=0.001, rho=0.1, epsilon=0.1, grad=(3, 3), dtype=np.float32)
#         out = fact.forward_mindspore_impl_1(var=var, accum=accum, accum_update=accum_update, lr=lr,
#                                             rho=rho, epsilon=epsilon, grad=grad)
#     assert "should be a Parameter" in str(err.value)
#
#
# '''
# TEST_SUMMARY: For 'ApplyAdadelta' the type of `lr` should be tensor in construct
# '''
#
#
# def test_applyadadelta_lr_num():
#     var = Parameter(initializer(1, (3, 3), ms.float32), name="var")
#     accum = Parameter(initializer(1, (3, 3), ms.float32), name="accum")
#     accum_update = Parameter(initializer(1, (3, 3), ms.float32), name="accum_update")
#     grad = Tensor(np.random.random((3, 3)), ms.float32)
#     lr = 1
#     rho = Tensor([0.1], ms.float32)
#     epsilon = Tensor([0.001], ms.float32)
#     with pytest.raises(TypeError):
#         net = ApplyAdadelta(var, accum, accum_update)
#         optimizer = net(lr, rho, epsilon, grad)
#
#
# '''
# TEST_SUMMARY: For 'ApplyAdadelta' the type of `rho` should be tensor in construct
# '''
#
#
# def test_applyadadelta_rho_num():
#     var = Parameter(initializer(1, (3, 3), ms.float32), name="var")
#     accum = Parameter(initializer(1, (3, 3), ms.float32), name="accum")
#     accum_update = Parameter(initializer(1, (3, 3), ms.float32), name="accum_update")
#     grad = Tensor(np.random.random((3, 3)), ms.float32)
#     lr = Tensor([0.001], ms.float32)
#     rho = 1
#     epsilon = Tensor([0.001], ms.float32)
#     with pytest.raises(TypeError):
#         net = ApplyAdadelta(var, accum, accum_update)
#         optimizer = net(lr, rho, epsilon, grad)
#
#
# '''
# TEST_SUMMARY: For 'ApplyAdadelta' the type of `epsilon` should be tensor in construct
# '''
#
#
# def test_applyadadelta_epsilon_num():
#     var = Parameter(initializer(1, (3, 3), ms.float32), name="var")
#     accum = Parameter(initializer(1, (3, 3), ms.float32), name="accum")
#     accum_update = Parameter(initializer(1, (3, 3), ms.float32), name="accum_update")
#     grad = Tensor(np.random.random((3, 3)), ms.float32)
#     lr = Tensor([0.001], ms.float32)
#     rho = Tensor([0.1], ms.float32)
#     epsilon = 1
#     with pytest.raises(TypeError):
#         net = ApplyAdadelta(var, accum, accum_update)
#         optimizer = net(lr, rho, epsilon, grad)
#
#
# '''
# TEST_SUMMARY: For 'ApplyAdadelta' the type of `grad` should be in [Tensor[Float16], Tensor[Float32]],but got int32
# GREPH_MODE-->TypeError, PYNATIVE_MODE-->ValueError
# '''
#
#
# def test_applyadadelta_grad_1():
#     var = Parameter(initializer(1, (3, 3), ms.float32), name="var")
#     accum = Parameter(initializer(1, (3, 3), ms.float32), name="accum")
#     accum_update = Parameter(initializer(1, (3, 3), ms.float32), name="accum_update")
#     grad = 1
#     lr = Tensor([0.001], ms.float32)
#     rho = Tensor([0.1], ms.float32)
#     epsilon = Tensor([0.001], ms.float32)
#     with pytest.raises((TypeError, ValueError)):
#         net = ApplyAdadelta(var, accum, accum_update)
#         optimizer = net(lr, rho, epsilon, grad)
#
#
# '''
# TEST_SUMMARY: For 'ApplyAdadelta' the type of `grad` should be in [Tensor[Float16], Tensor[Float32]]
# '''
#
#
# def test_applyadadelta_grad_list():
#     var = Parameter(initializer(1, (3, 3), ms.float32), name="var")
#     accum = Parameter(initializer(1, (3, 3), ms.float32), name="accum")
#     accum_update = Parameter(initializer(1, (3, 3), ms.float32), name="accum_update")
#     grad = [1, 2]
#     lr = Tensor([0.001], ms.float32)
#     rho = Tensor([0.1], ms.float32)
#     epsilon = Tensor([0.001], ms.float32)
#     with pytest.raises(TypeError):
#         net = ApplyAdadelta(var, accum, accum_update)
#         optimizer = net(lr, rho, epsilon, grad)
