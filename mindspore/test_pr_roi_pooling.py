# !/usr/bin/env python3
# -*- coding: UTF-8 -*-
import numpy as np
import mindspore as ms
import mindspore.ops as ops
from mindspore.nn import Cell
from mindspore.ops import DataType, CustomRegOp, custom_info_register
from tbe_pr_roi_pooling import TbePrRoIPooling
from np_pr_roi_pooling import NpPrRoIPooling

ms.set_context(device_target="Ascend")
# 算子实现，注册算子信息
@custom_info_register(CustomRegOp() \
                      .input(0, "features") \
                      .input(1, "rois") \
                      .output(0, "y") \
                      .attr("pooled_height","required","int") \
                      .attr("pooled_width","required","int") \
                      .attr("spatial_scale","required","float") \
                      .dtype_format(DataType.F32_5HD, DataType.F32_Default, DataType.F32_5HD) \
                      .target("Ascend") \
                      .get_op_info())
def pr_roi_pooling(features, rois, y, pooled_height, pooled_width, spatial_scale, kernel_name="pr_roi_pooling"):
    """
    PrRoIPooling operator
    """
    obj = TbePrRoIPooling(features, rois, pooled_height, pooled_width, spatial_scale, kernel_name)

    return obj.pr_roi_pooling_compute()


class PrRoIPoolingCell(Cell):
    def __init__(self, pooled_height, pooled_width, spatial_scale):
        super(PrRoIPoolingCell, self).__init__()
        # TBE with attr
        self.pooled_height = pooled_height
        self.pooled_width = pooled_width
        self.spatial_scale = spatial_scale
        self.pr_roi_pooling = ops.Custom(pr_roi_pooling, out_shape=lambda features, rois, h, w, s:[rois[0],features[1],
                                         pooled_height, pooled_width],
                                         out_dtype=lambda features, rois, h, w, s: features, func_type="tbe")

    def construct(self, features, rois):
        return self.pr_roi_pooling(features, rois, self.pooled_height, self.pooled_width, self.spatial_scale)

if __name__ == "__main__":
    # 定义tbe类型的自定义算子
    batch_num = 4
    channels = 32
    in_height = 24
    in_width = 32
    pooled_height, pooled_width, spatial_scale = 6, 6, 0.5    

    rois_in_list = [[0,0,0,14,14],[1,0,0,14,14]]
    rois_in = np.array(rois_in_list, "float32")
    features_in = np.random.randn(batch_num, channels, in_height, in_width).astype("float32")
    net = PrRoIPoolingCell(pooled_height, pooled_width, spatial_scale)
    output = net(ms.Tensor(features_in), ms.Tensor(rois_in))
    np_op = NpPrRoIPooling(features_in, rois_in,pooled_height, pooled_width, spatial_scale)
    np_output = np_op.pr_roi_pooling_compute()
    print(np.allclose(output.asnumpy(), np_output, 0.1, 0.1))