from ..share.ops.primitive.roialign_ops import ROIAlignFactory
from ..share.meta import AnyNetFactory
import numpy as np
from mindspore import Tensor
import mindspore
import mindspore.ops.operations as op
import pytest

'''
TEST_SUMMARY:test operator ROIAlign with input_shape:2x256x24x40, 
             output_size:7x7, spatial_scale:0.25, sampling_ratio:2
'''


def test_roialign_2x256x24x40_512x5_7x7_4_0_2():
    fact = ROIAlignFactory([2, 256, 24, 40], (7, 7), 0.25, 2)
    fact.forward_cmp()
    fact.grad_cmp()


'''
TEST_SUMMARY:test operator ROIAlign with input_shape:2x256x48x80,
             output_size:7x7, spatial_scale:0.125, sampling_ratio:2
'''


def test_roialign_2x256x48x80_512x5_7x7_4_0_2():
    fact = ROIAlignFactory([2, 256, 48, 80], (7, 7), 0.125, 2)
    fact.forward_cmp()
    fact.grad_cmp()


'''
TEST_SUMMARY:test operator ROIAlign with input_shape:2x256x96x160, 
             output_size:7x7, spatial_scale:0.0625, sampling_ratio:2
'''


def test_roialign_2x256x96x160_512x5_5x5_4_0_2():
    fact = ROIAlignFactory([2, 256, 96, 160], (7, 7), 0.0625, 2)
    fact.forward_cmp()
    fact.grad_cmp()


'''
TEST_SUMMARY:test operator ROIAlign with input_shape:2x256x192x320, 
             output_size:7x7, spatial_scale:0.03125, sampling_ratio:2
'''


def test_roialign_2x256x192x320_512x5_5x5_4_0_2():
    fact = ROIAlignFactory([2, 256, 192, 320], (7, 7), 0.03125, 2)
    fact.forward_cmp()
    fact.grad_cmp()


'''
TEST_SUMMARY:test operator ROIAlign with input_shape:2x256x192x320, 
             output_size:7x7, spatial_scale:0.03125, sampling_ratio:2, roi_end_mode:0
'''


def test_roialign_2x256x192x320_512x5_5x5_4_0_2_0():
    fact = ROIAlignFactory([2, 256, 192, 320], (7, 7), 0.03125, 2, 0)
    fact.loss = 0.03
    fact.forward_cmp()
    fact.grad_cmp()


'''
TEST_SUMMARY:test operator ROIAlign with input_shape:2x256x24x40, 
             output_size:7x7, spatial_scale:0.03125, sampling_ratio:2, roi_end_mode:0
'''


def test_roialign_2x256x24x40_512x5_7x7_4_0_2_0():
    fact = ROIAlignFactory([2, 256, 24, 40], (7, 7), 0.25, 2, 0)
    fact.forward_cmp()
    fact.grad_cmp()


'''
TEST_SUMMARY:test operator ROIAlign with input_shape:2x256x48x80,
             output_size:7x7, spatial_scale:0.125, sampling_ratio:2, roi_end_mode:0
'''


def test_roialign_2x256x48x80_512x5_7x7_4_0_2_0():
    fact = ROIAlignFactory([2, 256, 48, 80], (7, 7), 0.125, 2, 0)
    fact.loss = 0.03
    fact.forward_cmp()
    fact.grad_cmp()


'''
TEST_SUMMARY:test operator ROIAlign with input_shape:2x256x48x80,
             output_size:7x7, spatial_scale:0.125, sampling_ratio:2, roi_end_mode:2
'''


def test_roialign_2x256x48x80_512x5_7x7_4_0_2_2():
    fact = ROIAlignFactory([2, 256, 48, 80], (7, 7), 0.125, 2, 2)
    with pytest.raises(ValueError):
        fact.forward_mindspore_impl()


'''
TEST_SUMMARY:test operator ROIAlign with input_shape:2x256x48x80,
             output_size:float, spatial_scale:int, sampling_ratio:float, roi_end_mode:float
'''


def test_roialign_2x256x48x80_float_float_int_float_float():
    fact_pooled_height = ROIAlignFactory([2, 256, 48, 80], (7.0, 7), 0.125, 2, 1)
    fact_pooled_width = ROIAlignFactory([2, 256, 48, 80], (7, 7.0), 0.125, 2, 1)
    fact_spatial_scale = ROIAlignFactory([2, 256, 48, 80], (7, 7), 1, 2, 1)
    fact_sample_num = ROIAlignFactory([2, 256, 48, 80], (7, 7), 0.125, 2.0, 1)
    fact_roi_end_mode = ROIAlignFactory([2, 256, 48, 80], (7, 7), 0.125, 2, 1.0)
    with pytest.raises(TypeError):
        fact_pooled_height.forward_mindspore_impl()
    with pytest.raises(TypeError):
        fact_pooled_width.forward_mindspore_impl()
    with pytest.raises(TypeError):
        fact_spatial_scale.forward_mindspore_impl()
    with pytest.raises(TypeError):
        fact_sample_num.forward_mindspore_impl()
    with pytest.raises(TypeError):
        fact_roi_end_mode.forward_mindspore_impl()


'''
TEST_SUMMARY:test operator ROIAlign with features:3D, rois:tensor
             pooled_height:2, pooled_width:2, spatial_scale:0.5, sample_num:2, roi_end_mode:1
'''


def test_roialign_features_3d_rois_tensor():
    input_tensor = Tensor(np.array([[[1., 2.], [3., 4.]]]), mindspore.float32)
    rois = Tensor(np.array([[0, 0.2, 0.3, 0.2, 0.3]]), mindspore.float32)
    roi_align = op.ROIAlign(2, 2, 0.5, 2)
    output_tensor = roi_align(input_tensor, rois)
    assert output_tensor.shape == (1, 2, 2, 2)


'''
TEST_SUMMARY:test operator ROIAlign with features:3D, rois:tensor,env：gpu
             pooled_height:2, pooled_width:2, spatial_scale:0.5, sample_num:2, roi_end_mode:1
'''


def test_roialign_features_3d_rois_tensor_gpu():
    input_tensor = Tensor(np.array([[[1., 2.], [3., 4.]]]), mindspore.float32)
    rois = Tensor(np.array([[0, 0.2, 0.3, 0.2, 0.3]]), mindspore.float32)
    roi_align = op.ROIAlign(2, 2, 0.5, 2)
    with pytest.raises(RuntimeError):
        output_tensor = roi_align(input_tensor, rois)


'''
TEST_SUMMARY:test operator ROIAlign with features:5D, rois:tensor
             pooled_height:2, pooled_width:2, spatial_scale:0.5, sample_num:2, roi_end_mode:1
'''


def test_roialign_features_5d_rois_tensor():
    input_tensor = Tensor(np.array([[[[[1., 2.], [3., 4.]]]]]), mindspore.float32)
    rois = Tensor(np.array([[0, 0.2, 0.3, 0.2, 0.3]]), mindspore.float32)
    roi_align = op.ROIAlign(2, 2, 0.5, 2)
    with pytest.raises(ValueError):
        output_tensor = roi_align(input_tensor, rois)


'''
TEST_SUMMARY:test operator ROIAlign with features:4D, rois:ndarray
             pooled_height:2, pooled_width:2, spatial_scale:0.5, sample_num:2, roi_end_mode:1
'''


def test_roialign_features_4d_rois_ndarray():
    input_tensor = Tensor(np.array([[[[1., 2.], [3., 4.]]]]), mindspore.float32)
    rois = np.array([[0, 0.2, 0.3, 0.2, 0.3]], dtype=np.float32)
    roi_align = op.ROIAlign(2, 2, 0.5, 2)
    net = AnyNetFactory(net=roi_align)
    with pytest.raises(TypeError):
        output_tensor = net(input_tensor, rois)
