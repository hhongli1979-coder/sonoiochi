import numpy as np
import mindspore.ops.operations as op
from mindspore import Tensor
from mindspore.nn import Cell
from ...utils import allclose_nparray
from ...utils import wrap_op
from ...utils import tensor_to_numpy
from ...meta import OpsFactory
from ...grad import GradOfFirstInput


@wrap_op
class ROIAlign(Cell):
    def __init__(self, output_size, spatial_scale, sampling_ratio, roi_end_mode):
        super().__init__()
        self.roi_align = op.ROIAlign(output_size[0], output_size[1], spatial_scale, sampling_ratio,
                                     roi_end_mode)

    def construct(self, input_a, rois):
        return self.roi_align(input_a, rois)


class ROIAlignFactory(OpsFactory):
    def __init__(self, input_a_shape, output_size, spatial_scale, sampling_ratio, roi_end_mode=1):
        super().__init__()
        try:
            self.name = "/root/mindspore/roi_align_data/roi_align_data_" + str(
                input_a_shape[2]) + "_" + str(input_a_shape[3]) + "/"
            self.input_data = np.load(self.name + "feature_fp16.npy")
            self.roi_data = np.load(self.name + "rois_fp16.npy")
            self.output_grad = np.load(self.name + "ydiff_fp16.npy")
        except Exception:
            self.input_data = None
            self.roi_data = None
            self.output_grad = None

        self.output_size = output_size
        self.spatial_scale = spatial_scale
        self.sampling_ratio = sampling_ratio
        self.roi_end_mode = roi_end_mode

    def forward_mindspore_impl(self):
        net = ROIAlign(output_size=self.output_size, spatial_scale=self.spatial_scale,
                       sampling_ratio=self.sampling_ratio, roi_end_mode=self.roi_end_mode)
        out = net(Tensor(self.input_data.astype(np.float32)),
                  Tensor(self.roi_data.astype(np.float32)))
        return out.asnumpy()

    def grad_mindspore_impl(self):
        net = GradOfFirstInput(
            ROIAlign(output_size=self.output_size, spatial_scale=self.spatial_scale,
                     sampling_ratio=self.sampling_ratio, roi_end_mode=self.roi_end_mode))
        net.set_train()
        out = net(Tensor(self.input_data.astype(np.float32)),
                  Tensor(self.roi_data.astype(np.float32)),
                  Tensor(self.output_grad.astype(np.float32)))
        return out.asnumpy().astype(np.float16)

    def forward_cmp(self):
        out_me = self.forward_mindspore_impl()
        out_std = np.load(self.name + "real_out_cast_fp16.npy")
        allclose_nparray(out_std, out_me, self.loss, self.loss)

    def grad_cmp(self):
        out_me_0 = self.grad_mindspore_impl()
        out_stand_0 = np.load(self.name + "feature_grad_cast_fp16.npy")
        allclose_nparray(out_stand_0, out_me_0, 0.001, 0.001)


class ROIAlignMock(ROIAlignFactory):
    def __init__(self, attributes=None, inputs=None, grads=None):
        pooled_height = attributes['pooled_height']
        pooled_width = attributes['pooled_width']
        spatial_scale = attributes['spatial_scale']
        sample_num = attributes.get('sample_num', 2)
        roi_end_mode = attributes.get('roi_end_mode', 1)
        features = tensor_to_numpy(inputs[0])
        rois = tensor_to_numpy(inputs[1])
        ROIAlignFactory.__init__(self, features.shape, (pooled_height, pooled_width),
                                 spatial_scale, sample_num, roi_end_mode)
        self.input_data = features
        self.roi_data = rois
        if grads is not None:
            self.output_grad = grads[0]
