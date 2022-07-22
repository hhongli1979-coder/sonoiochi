import pytest
import numpy as np
from mindspore import Tensor
from ..share.ops.primitive.applyadagradv2_ops import ApplyAdagradV2Factory

'''
TEST_SUMMARY:var_shape=(2,3), accum_shape=(2,3), grad_shape=(2,3),
index_indices=2, lr=0.01,use_locking=False,dtype1=np.float32,
dtype2=np.float32,dtype3=np.float32, dtype4=np.int32
'''


def test_applyadagradv2_input_2d_f32():
    fact = ApplyAdagradV2Factory(var_shape=(2, 3), accum_shape=(2, 3),
                                 grad_shape=(2, 3), epsilon=1e-6, lr=0.01,
                                 update_slots=True, dtype1=np.float32,
                                 dtype2=np.float32, dtype3=np.float32,
                                 dtype4=np.float32)
    fact.loss = 0.005
    fact.forward_cmp()


