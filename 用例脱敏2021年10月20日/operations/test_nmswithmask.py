import pytest
import numpy as np
from mindspore import Tensor
import mindspore.ops.operations as op
from ..share.ops.primitive.nmswithmask_ops import NMSWithMaskFactory
from ..share.meta import AnyNetFactory
from ..share.ops.primitive.nmswithmask_ops import NMSWithMask

'''
TEST_SUMMARY:nms算子正向测试，input:(720, 0.5)
'''


# 忽略 Ascend 环境
def test_nmswithmask_forward_input_720():
    fact = NMSWithMaskFactory(720, 0.5, dtype=np.float16)
    fact.forward_cmp()


'''
TEST_SUMMARY:nms算子测试，input:(20, 0.0)
'''


def test_nms_normal_iou_threshold_input_20x5_float_0_fp32():
    fact = NMSWithMaskFactory(20, 0.0, dtype=np.float32)
    fact.forward_cmp()


'''
TEST_SUMMARY:nms算子测试，input:(120, 0.4)
'''


def test_nms_normal_iou_threshold_input_120x5_less_ioudefault():
    fact = NMSWithMaskFactory(120, 0.4, dtype=np.float16)
    fact.forward_cmp()


'''
TEST_SUMMARY:nms算子测试，默认值测试
'''


def test_nms_normal_input_default():
    input_np = np.random.rand(720, 5).astype(np.float16)
    net = op.NMSWithMask()
    fact = AnyNetFactory(net)
    output_boxes, indices, mask = fact(Tensor(input_np))
    net2 = NMSWithMask(iou_threshold=0.5)
    fact2 = AnyNetFactory(net2)
    output_boxes2, indices2, mask2 = fact2(Tensor(input_np))
    assert output_boxes.shape == output_boxes2.shape
    assert output_boxes.shape == input_np.shape
    assert indices.shape == indices2.shape
    assert indices.shape == (input_np.shape[0],)
    assert mask.shape == mask2.shape
    assert mask.shape == (input_np.shape[0],)


'''
TEST_SUMMARY:nms算子测试，input:(80, 0.5)
'''


def test_nms_normal_iou_threshold_input_80x5_less_default_fp64():
    fact = NMSWithMaskFactory(80, 0.5, dtype=np.float64)
    with pytest.raises(TypeError):
        fact.forward_mindspore_impl()


'''
TEST_SUMMARY:nms算子测试, input shape (0, 5)
'''


def test_nms_abnormal_input_0x5():
    input_np = np.random.rand(0, 5).astype(np.float16)
    net = NMSWithMask(iou_threshold=1.0)
    fact = AnyNetFactory(net)
    with pytest.raises(ValueError):
        fact(Tensor(input_np))


'''
TEST_SUMMARY:nms算子测试, input shape (8, 6),N+1
ValueError: For 'NMSWithMask' the `bboxes.shape[1]`
 should be an int and must equal to 5, but got `6` with type `int`
'''


def test_nms_abnormal_input_8x6_dim_noteq_5():
    input_np = np.random.rand(8, 6).astype(np.float16)
    net = NMSWithMask(iou_threshold=1.0)
    fact = AnyNetFactory(net)
    with pytest.raises(ValueError):
        fact(Tensor(input_np))


'''
TEST_SUMMARY:nms算子测试, input shape (6, 4)，N-1
ValueError: For 'NMSWithMask' the `bboxes.shape[1]`
 should be an int and must equal to 5, but got `4` with type `int`.
'''


def test_nms_abnormal_input_6x4_dim_noteq_5():
    input_np = np.random.rand(6, 4).astype(np.float16)
    net = NMSWithMask(iou_threshold=1.0)
    fact = AnyNetFactory(net)
    with pytest.raises(ValueError):
        fact(Tensor(input_np))


'''
TEST_SUMMARY:nms算子测试，input shape int32(720, 5)
'''


def test_nms_abnormal_input_int32():
    input_np = np.random.rand(720, 5).astype(np.int32)
    net = NMSWithMask(iou_threshold=0.5)
    fact = AnyNetFactory(net)
    with pytest.raises(TypeError):
        fact(Tensor(input_np))


'''
TEST_SUMMARY:nms算子测试，input tuple
'''


def test_nms_abnormal_input_tuple():
    input_np = tuple(np.random.rand(720, 5).astype(np.float16))
    net = NMSWithMask(iou_threshold=0.5)
    fact = AnyNetFactory(net)
    with pytest.raises(TypeError):
        fact(input_np)


'''
TEST_SUMMARY:test operator randomchoicewithmask abnoraml: seed [1,] seed2 2
'''


@pytest.mark.parametrize("iou_threshold", ["1", 1, (0.1,), [0.1], Tensor(2), None])
def test_nms_abnormal_iou_threshold_input_type(iou_threshold):
    with pytest.raises(TypeError):
        NMSWithMask(iou_threshold=iou_threshold)


'''
TEST_SUMMARY:nms算子测试，input list
'''


def test_nms_abnormal_input_list_gpu():
    input_np = list(np.random.rand(720, 5).astype(np.float32))
    net = NMSWithMask(iou_threshold=0.5)
    fact = AnyNetFactory(net)
    with pytest.raises(TypeError):
        fact(input_np)
