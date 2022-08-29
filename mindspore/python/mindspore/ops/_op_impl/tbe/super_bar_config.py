# Copyright 2020 Huawei Technologies Co., Ltd
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
# http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
# ============================================================================

"""Abs op"""
from mindspore.ops.op_info_register import load_super_bar_config

super_bar_config = {
    "NodeMap": {
        "Adam": "ApplyAdamD",
        "AdaptiveMaxPool2D": "AdaptiveMaxPool2d",
        "ApplyAdadelta": "ApplyAdadeltaD",
        "ApplyAdagrad": "ApplyAdagradD",
        "ApplyAdagradDA": "ApplyAdagradDAD",
        "ApplyAdagradV2": "ApplyAdagradV2D",
        "ApplyAdaMax": "ApplyAdaMaxD",
        "ApplyAdamWithAmsgrad": "ApplyAdamWithAmsgradD",
        "ApplyAddSign": "ApplyAddSignD",
        "ApplyCenteredRMSProp": "ApplyCenteredRMSPropD",
        "ApplyFtrl": "ApplyFtrlD",
        "ApplyKerasMomentum": "ApplyKerasMomentumD",
        "ApplyMomentum": "ApplyMomentumD",
        "ApplyPowerSign": "ApplyPowerSignD",
        "ApplyProximalAdagrad": "ApplyProximalAdagradD",
        "ApplyRMSProp": "ApplyRMSPropD",
        "Argmax": "ArgMaxD",
        "Argmin": "ArgMinD",
        "AvgPool3D": "AvgPool3DD",
        "AvgPool3DGrad": "AvgPool3DGradD",
        "AvgPoolGrad": "AvgPoolGradD",
        "AvgPoolGradVm": "AvgPoolGradD",
        "BatchToSpaceND": "BatchToSpaceNDD",
        "BCEWithLogitsLoss": "SigmoidCrossEntropyWithLogitsV2",
        "BNInference": "BNInferenceD",
        "BroadcastTo": "BroadcastToD",
        "CeLU": "CeluV2",
        "Concat": "ConcatD",
        "Conv2DBackpropFilter": "Conv2DBackpropFilterD",
        "Conv2DBackpropInput": "Conv2DBackpropInputD",
        "Conv2DTranspose": "Conv2DTransposeD",
        "Conv3DBackpropFilter": "Conv3DBackpropFilterD",
        "Conv3DBackpropInput": "Conv3DBackpropInputD",
        "Conv3DTranspose": "Conv3DTransposeD",
        "CumProd": "CumprodD",
        "CumSum": "CumsumD",
        "DepthwiseConv2dNative": "DepthwiseConv2D",
        "DepthwiseConv2dNativeBackpropFilter": "DepthwiseConv2DBackpropFilterD",
        "DepthwiseConv2dNativeBackpropInput": "DepthwiseConv2DBackpropInputD",
        "Diag": "DiagD",
        "DiagPart": "DiagPartD",
        "Div": "TruncateDiv",
        "DropoutDoMask": "DropOutDoMask",
        "DropoutDoMaskV3": "DropOutDoMaskV3D",
        "FastGeLU": "FastGelu",
        "FastGeLUGrad": "FastGeluGrad",
        "Fill": "FillD",
        "Gather": "GatherV2D",
        "GeLU": "Gelu",
        "GeLUGrad": "GeluGrad",
        "HistogramFixedWidth": "HistogramFixedWidthD",
        "HShrink": "HardShrink",
        "HShrinkGrad": "HardShrinkGrad",
        "HSigmoid": "HardSigmoid",
        "HSigmoidGrad": "HardSigmoidGrad",
        "HSwish": "HardSwish",
        "HSwishGrad": "HardSwishGrad",
        "IndexAdd": "InplaceIndexAdd",
        "InplaceAdd": "InplaceAddD",
        "InplaceSub": "InplaceSubD",
        "InplaceUpdate": "InplaceUpdateD",
        "LARSUpdate": "LarsV2Update",
        "LinSpace": "LinSpaceD",
        "LogSoftmax": "LogSoftmaxV2",
        "MatrixDiag": "MatrixDiagD",
        "MatrixDiagPart": "MatrixDiagPartD",
        "MatrixSetDiag": "MatrixSetDiagD",
        "MaxPool3DGradGrad": "MaxPool3DGradGradD",
        "NewIm2Col": "Im2Col",
        "OneHot": "OneHotD",
        "Pad": "PadD",
        "ParallelResizeBilinear": "SyncResizeBilinearV2",
        "ParallelResizeBilinearGrad": "SyncResizeBilinearV2Grad",
        "PReLU": "PRelu",
        "PReLUGrad": "PReluGrad",
        "Range": "RangeD",
        "ReduceAll": "ReduceAllD",
        "ReduceAny": "ReduceAnyD",
        "ReduceMax": "ReduceMaxD",
        "ReduceMean": "ReduceMeanD",
        "ReduceMin": "ReduceMinD",
        "ReduceProd": "ReduceProdD",
        "ReduceSum": "ReduceSumD",
        "ReLU": "Relu",
        "ReLU6": "Relu6",
        "ReLU6Grad": "Relu6Grad",
        "ReLUV2": "ReluV2",
        "ResizeBilinear": "ResizeBilinearV2D",
        "ResizeBilinearGrad": "ResizeBilinearV2Grad",
        "ResizeNearestNeighbor": "ResizeNearestNeighborV2D",
        "ResizeNearestNeighborGrad": "ResizeNearestNeighborV2GradD",
        "ReverseV2": "ReverseV2D",
        "SeLU": "Selu",
        "Slice": "SliceD",
        "Softmax": "SoftmaxV2",
        "SoftMax": "SoftMaxV2",
        "SoftmaxV2WithDropoutDoMaskV3": "SoftmaxV2WithDropOutDoMaskV3D",
        "SpaceToBatchND": "SpaceToBatchNDD",
        "SparseApplyAdadelta": "SparseApplyAdadeltaD",
        "SparseApplyAdagrad": "SparseApplyAdagradD",
        "SparseApplyAdagradV2": "SparseApplyAdagradV2D",
        "SparseApplyFtrl": "SparseApplyFtrlD",
        "SparseApplyFtrlV2": "SparseApplyFtrlV2D",
        "SparseApplyProximalAdagrad": "SparseApplyProximalAdagradD",
        "SparseApplyRMSProp": "SparseApplyRMSPropD",
        "SparseGatherV2": "GatherV2D",
        "Split": "SplitD",
        "SplitV": "SplitVD",
        "Stack": "Pack",
        "StridedSlice": "StridedSliceD",
        "TensorScatterUpdate": "ScatterUpdate",
        "Tile": "TileD",
        "TopK": "TopKD",
        "Transpose": "TransposeD",
        "TransposeNOD": "Transpose",
        "UnsortedSegmentProd": "UnsortedSegmentProdD",
        "UnsortedSegmentSum": "UnsortedSegmentSumD",
        "Unstack": "Unpack",
    },
    "DynamicShapeNode": {
        "ArgminV2": "ArgMin",
        "Concat": "ConcatD",
        "Conv2DBackpropFilter": "Conv2DBackpropFilter",
        "Conv2DBackpropInput": "Conv2DBackpropInput",
        "Div": "Div",
        "DynamicBroadcastTo": "BroadcastTo",
        "DynamicResizeNearestNeighbor": "ResizeNearestNeighborV2",
        "Fill": "Fill",
        "Gather": "GatherV2",
        "HSwish": "HardSwish",
        "HSwishGrad": "HardSwishGrad",
        "OneHot": "OneHot",
        "ReduceMean": "ReduceMean",
        "ReduceSum": "ReduceSum",
        "ResizeBilinearGrad": "ResizeBilinearV2Grad",
        "ResizeNearestNeighborGrad": "ResizeNearestNeighborV2Grad",
        "SparseGatherV2": "GatherV2",
        "SquareSumAll": "SquareSumAll",
        "StridedSlice": "StridedSlice",
        "Tile": "Tile",
        "Transpose": "Transpose",
        "UnsortedSegmentSum": "UnsortedSegmentSum",
    },
    "NodeAttrMap": {
        "Conv2D": {
            "strides": "stride",
            "pads": "pad_list",
            "dilations": "dilation",
            "data_format": "format"
        },
        "MaxPoolWithArgmax": {
            "ksize": "kernel_size",
            "padding": "pad_mode"
        },
        "SoftmaxGradExt": {
            "axes": "axis",
            "keep_dims": "keepdims"
        },
        "Conv2DBackpropFilterD": {
            "filter_size": "filter_sizes",
            "strides": "stride",
            "pads": "pad_list",
            "dilations": "dilation",
            "data_format": "format"
        },
        "Conv2DBackpropInputD": {
            "input_size": "input_sizes",
            "strides": "stride",
            "pads": "pad_list",
            "dilations": "dilation",
            "data_format": "format"
        },
        "Conv2DBackpropFilter": {
            "strides": "stride",
            "pads": "pad_list",
            "dilations": "dilation",
            "data_format": "format"
        },
        "Conv2DBackpropInput": {
            "strides": "stride",
            "pads": "pad_list",
            "dilations": "dilation",
            "data_format": "format"
        },
        "ConcatD": {
            "concat_dim": "axis"
        },
        "L2Normalize": {
            "eps": "epsilon"
        },
        "L2NormalizeGrad": {
            "dim": "axis",
            "eps": "epsilon"
        },
        "MaxPoolGradWithArgmax": {
            "ksize": "kernel_size",
            "padding": "pad_mode"
        },
        "BiasAddGrad": {
            "data_format": "format"
        },
        "FusedDbnDw": {
            "filter_size": "filter_sizes",
            "strides": "stride",
            "pads": "pad_list",
            "dilations": "dilation",
            "data_format": "format"
        },
        "MaxPool": {
            "ksize": "kernel_size",
            "padding": "pad_mode",
            "data_format": "format"
        },
        "ReduceMeanD": {
            "axes": "axis"
        },
        "ReduceSumD": {
            "axes": "axis"
        },
        "ReduceAnyD": {
            "axes": "axis"
        },
        "ReduceMaxD": {
            "axes": "axis"
        },
        "ReduceMinD": {
            "axes": "axis"
        },
        "ReduceAllD": {
            "axes": "axis"
        },
        "ArgMaxD": {
            "dimension": "axis",
            "dtype": "output_dtype"
        },
        "BatchMatMul": {
            "adj_x1": "transpose_x1",
            "adj_x2": "transpose_x2"
        },
        "BatchNormal": {
            "data_format": "format"
        },
        "ArgMaxWithValue": {
            "dimension": "axis"
        },
        "SplitD": {
            "split_dim": "axis",
            "num_split": "output_num"
        },
        "BiasAdd": {
            "data_format": "format"
        },
        "SliceD": {
            "offsets": "begin"
        },
        "MaxPoolGrad": {
            "ksize": "kernel_size",
            "padding": "pad_mode"
        },
        "AvgPool": {
            "ksize": "kernel_size",
            "padding": "pad_mode",
            "data_format": "format"
        },
        "BatchNorm": {
            "data_format": "format"
        },
        "BatchNormGrad": {
            "data_format": "format"
        },
        "ArgMin": {
            "dimension": "axis"
        },
        "LpNorm": {
            "axes": "axis",
            "keepdim": "keep_dims"
        }
    },
    "AttrDefaultValue": {
        "Log": {
            "base": "-1.0",
            "scale": "1.0",
            "shift": "0.0"
        },
        "ScatterNdUpdate": {
            "use_locking": "false"
        },
        "OneHotD": {
            "axis": "-1"
        },
        "GatherV2D": {
            "axis": "-1"
        },
        "MaxPoolGrad": {
            "data_format": "NHWC"
        },
        "ResizeNearestNeighborV2D": {
            "align_corners": "false",
            "half_pixel_centers": "false"
        },
        "ResizeNearestNeighborV2GradD": {
            "align_corners": "false",
            "half_pixel_centers": "false"
        }
    },
    "InputOrders": {
        "LogSoftmaxGrad": [1, 0],
        "LayerNormGrad": [1, 0, 2, 3, 4],
        "LayerNormBetaGammaBackprop": [1, 0, 2, 3],
        "LayerNormXBackprop": [1, 0, 2, 3, 4],
        "LayerNormXBackpropV2": [1, 0, 2, 3, 4],
        "ApplyCenteredRMSPropD": [0, 1, 2, 3, 8, 4, 5, 6, 7],
        "Conv2DBackpropInputD": [1, 0],
        "Conv2DBackpropFilterD": [1, 0],
        "MinimumGrad": [1, 2, 0],
        "MaximumGrad": [1, 2, 0],
        "StridedSliceGrad": [4, 0, 1, 2, 3],
        "Conv2DBackpropInput": [2, 1, 0],
        "Conv2DBackpropFilter": [2, 0, 1]
    },
    "SkipNodes": ["Reshape", "Identity", "ScatterNd", "DynamicGRUV2", "DynamicRNN", "Squeeze", "SpaceToBatch",
                  "BatchToSpace", "BiasAddGrad", "Cast", "ScatterAdd", "KLDivLoss", "KLDivLossGrad",
                  "UnsortedSegmentMin", "UnsortedSegmentMax"]
}


@load_super_bar_config(super_bar_config)
def _call_super_bar_config():
    """super bar config register"""
    return
