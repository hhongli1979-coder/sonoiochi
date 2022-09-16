# !/usr/bin/env python3
# -*- coding: UTF-8 -*-
import numpy as np
import mindspore as ms
import mindspore.ops as ops
from mindspore.nn import Cell
from mindspore.ops import DataType, CustomRegOp, custom_info_register
from tbe_roi_align_rotated import TbeRoiAlignRotated
from np_roi_align_rotated import NpRoiAlignRotated

ms.set_context(device_target="Ascend")
# 算子实现，注册算子信息


@custom_info_register(CustomRegOp()
                      .input(0, "features")
                      .input(1, "rois")
                      .output(0, "y")
                      .attr("pooled_height", "required", "int")
                      .attr("pooled_width", "required", "int")
                      .attr("spatial_scale", "required", "float")
                      .attr("sample_num", "required", "int")
                      .dtype_format(DataType.F32_5HD, DataType.F32_Default, DataType.F32_5HD)
                      .target("Ascend")
                      .get_op_info())
def roi_align_rotated(features, rois, y, pooled_height, pooled_width, spatial_scale, sample_num, kernel_name="roi_align_rotated"):
    """
    RoiAlignRotated operator
    """
    obj = TbeRoiAlignRotated(
        features, rois, pooled_height, pooled_width, spatial_scale, sample_num, kernel_name)

    return obj.roi_align_rotated_compute()


class RoiAlignRotatedCell(Cell):
    def __init__(self, pooled_height, pooled_width, spatial_scale, sample_num):
        super(RoiAlignRotatedCell, self).__init__()
        # TBE with attr
        self.pooled_height = pooled_height
        self.pooled_width = pooled_width
        self.spatial_scale = spatial_scale
        self.sample_num = sample_num
        self.roi_align_rotated = ops.Custom(roi_align_rotated, out_shape=lambda features, rois, h, w, s, sn: [rois[0], features[1],
                                                                                                          pooled_height, pooled_width],
                                            out_dtype=lambda features, rois, h, w, s, sn: features, func_type="tbe")

    def construct(self, features, rois):
        return self.roi_align_rotated(features, rois, self.pooled_height, self.pooled_width, self.spatial_scale, self.sample_num)


if __name__ == "__main__":
    # 定义tbe类型的自定义算子
    TWO_PI = 2*3.14159265358979
    batch_num = 4
    channels = 32
    in_height = 24
    in_width = 32
    pooled_height, pooled_width, spatial_scale, sample_num = 7, 7, 0.5, 2

    rois_in_list = [[0, 0, 0, 14, 14, 0.4*TWO_PI], [1, 0, 0, 14, 14, 0.6*TWO_PI]]
    rois_in = np.array(rois_in_list, "float32")
    features_in = np.random.randn(
        batch_num, channels, in_height, in_width).astype("float32")
    net = RoiAlignRotatedCell(pooled_height, pooled_width, spatial_scale, sample_num)
    output = net(ms.Tensor(features_in), ms.Tensor(rois_in))
    np_op = NpRoiAlignRotated(features_in, rois_in,
                              pooled_height, pooled_width, spatial_scale, sample_num)
    np_output = np_op.roi_align_rotated_compute()
    print(np.allclose(output.asnumpy(), np_output, 0.1, 0.1))
