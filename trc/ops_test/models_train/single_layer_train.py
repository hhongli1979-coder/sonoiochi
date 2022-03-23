import sys
import os
import numpy as np
import mindspore as M
import mindspore.nn as nn
from mindspore.train.serialization import export
from mindspore.common.initializer import TruncatedNormal, initializer
from mindspore.ops import operations as P
from mindspore.ops import _selected_grad_ops as SG
from mindspore.ops.operations import _grad_ops as G
from mindspore.common.parameter import Parameter

sys.path.append('../utils')
from train_utils import TrainStepWrap, NetWithLossClass, saveInOut, createCalibOutputFile, TrainWrap

M.context.set_context(mode=M.context.PYNATIVE_MODE,device_target="GPU", save_graphs=False)

#P.FusedBatchNorm
#P.FusedBatchNormEx
#P.BatchNorm

#P.NPUAllocFloatStatus
#P.NPUGetFloatStatus
#P.NPUClearFloatStatus
#P.ScalarCast
#P.Round
#P.Inv
#P.LinSpace
#P.ScalarSummary
#P.TensorSummary
#P.ImageSummary
#P.HistogramSummary
#P.InsertGradientOf
#P.Fill
#P.Ones
#P.Zeros
#P.DType
#P.Cast
#P.Shape
#P.Split
#P.Reshape
#P.ExpandDims
#P.Squeeze
#P.Tile
#P.EmbeddingLookup
#P.Padding
#P.Concat
#P.Slice
#P.GatherV2
#P.GatherD
#P.SparseGatherV2
#P.Sort
#P.Identity
#inner.Range
#P.Pack
#P.ReverseV2
#P.Unpack
#P.StridedSlice
#P.Eye
#P.Select
#P.OnesLike
#P.ZerosLike
#P.ResizeNearestNeighbor
#P.GatherNd
#P.ScatterNd
#P.ScatterNdUpdate
#P.ScatterNonAliasingAdd
#P.TensorScatterUpdate
#P.ScatterMax
#P.Argmax
#P.Argmin
#P.SpaceToDepth
#P.DepthToSpace
#P.Diag
#P.DiagPart
#P.UnsortedSegmentSum
#P.UnsortedSegmentMin
#P.UnsortedSegmentMax
#P.UnsortedSegmentProd
#P.SpaceToBatch
#P.BatchToSpace
#P.SpaceToBatchND
#P.BatchToSpaceND
#P.BroadcastTo
#P.ReverseSequence
#P.TransShape
#P.Unique
#Q.FakeQuantPerLayer
#Q.FakeQuantWithMinMaxVars
#Q.FakeQuantWithMinMaxVarsPerChannel
#Q.FakeQuantPerChannel
#Q.BatchNormFold
#Q.CorrectionMul
#Q.BatchNormFold2
#Q.BatchNormFoldD
#P.BNTrainingReduce
#Q.BatchNormFold2_D
#Q.MinMaxUpdatePerLayer
#Q.MinMaxUpdatePerChannel
#Q.ActsULQ
#Q.WtsARQ
#P.BiasAdd
#P.Conv2D
#nps.Conv3D
#nps.Conv3DTranspose
#inner.ExtractImagePatches
#P.DepthwiseConv2dNative
#P.MaxPoolWithArgmax
#G.MaxPoolGrad
#G.MaxPoolGradGrad
#P.MaxPool
#P.AvgPool
#P.DropoutGenMask
#P.DropoutDoMask
#P.Gelu
#P.FastGelu
#P.InstanceNorm
#P.LayerNorm
#G.LayerNormGrad
#P.L2Normalize
#P.SoftmaxCrossEntropyWithLogits
#P.NLLLoss
#P.SparseSoftmaxCrossEntropyWithLogits
#P.ResizeBilinear
#P.OneHot
#P.TopK
#P.SmoothL1Loss
#P.L2Loss
#P.RNNTLoss
#P.PReLU
#P.LSTM
#P.DynamicRNN
#P.DynamicGRUV2
#P.SigmoidCrossEntropyWithLogits
#P.Pad
#P.MirrorPad
#P.ROIAlign
#P.Conv2DBackpropInput
#P.BinaryCrossEntropy
#P.KLDivLoss
#P.Dropout
#P.CTCLoss
#P.BasicLSTMCell
#P.LRN
#P.SparseToDense
#P.Assign
#P.InvertPermutation
#P.IOU
SingleInputsOps = [ 
  P.Softmax(),
  P.LogSoftmax(),
  P.Flatten(),
  P.Softplus(),
  P.Reciprocal(),
  P.Square(),
  P.Sqrt(),
  P.Rsqrt(),
  P.Floor(),
  P.Gelu(),
  P.ReLU(),
  P.ReLU6(),
  P.HSigmoid(),
  P.Elu(),
  P.Sigmoid(),
  P.Neg(), 
  P.Log(), 
  P.Log1p(), 
  P.Erf(), 
  P.Erfc(), 
  P.Exp(), 
  P.Expm1(), 
  P.Sin(),
  P.Asin(),
  P.Cos(),
  P.ACos(),
  P.Abs()
  #P.Rank(), # works but returns an int
  #P.ArgMaxWithValue(), #works but returns a tuple
  #P.ArgMinWithValue(), #works but returns a tuple
#Only in Ascend
#P.SquareSumAll
#P.Sign(),
#P.Softsign(),
#P.CumProd
#P.Ceil(),
#P.Tan(),
#P.Atan(),
#P.Atanh(),
#P.Asinh(),
#P.Tanh(),
#G.AsinhGrad(),
#G.ACosGrad(),
#P.Acosh(),
#G.AcoshGrad(),
#P.Sinh(),
#P.Cosh(),
#P.BesselI0e(),
#P.BesselI1e(),
]

SingleInputsBoolOps = [ 
  P.ReduceAll(),
  P.ReduceAny(),
  P.LogicalNot(),
  P.LogicalAnd(),
  P.LogicalOr(),
  ]
TwoInputOps = [ 
  P.RealDiv(),
  P.FloorDiv(),
  P.DivNoNan(),
#  G.ReluGrad(),
  G.SqrtGrad(),
  G.SigmoidGrad(),
  P.TensorAdd(), 
  P.BatchMatMul(), 
  P.Sub(), 
  P.Mul(), 
  P.Div(),
  G.AsinGrad(),
  G.ACosGrad(),
  P.Minimum(),
  P.Maximum(),
  P.Equal(),
  P.NotEqual(),
  P.Greater(),
  P.GreaterEqual(),
  P.Less(),
  P.LessEqual(),
  P.EqualCount(),
  P.Div()
#Only in Ascend
  #P.ApproximateEqual
  #G.AtanGrad(),
  #G.TanhGrad
  #P.Atan2(),
  #P.Xdivy
  #P.TruncateDiv
  #P.TruncateMod
  #P.Mod
  #P.SquaredDifference
  #P.Xlogy
  ]
TupleInputs = [ 
  P.AccumulateNV2(),
  P.AddN(),
  ]
TwoDTwoInputsOps = [ P.MatMul() ]

OneInputAndNumOps = [ 
  P.CumSum(),
  P.ReduceSum(),
  P.ReduceMax(),
  P.ReduceMin(),
  P.ReduceMean(),
  P.Pow()
#Only in Ascend
  #P.ReduceProd(),
  ]
  #P.AssignAdd(),
  #P.AssignSub(),

#P.ReLUV2(),
#P.SeLU(),
  #P.HSwish(),
    
BATCH = 2
CHANNELS = 3
HEIGHT = 32
WIDTH = 32

class SingleLayer(nn.Cell):
    def __init__(self, i):
        super(SingleLayer, self).__init__()
        bias_init = M.Tensor(np.random.randn(CHANNELS), M.float32)
        self.bias = Parameter(initializer(bias_init, CHANNELS), name="bias")
        self.bias_add = P.BiasAdd()
        self.i = i
        if i < len(SingleInputsOps):
          self.layer = SingleInputsOps[i]
        elif i < len(SingleInputsOps) + len(TwoInputOps):
          self.layer = TwoInputOps[i - len(SingleInputsOps)]
        else:
          self.layer = OneInputAndNumOps[i - len(SingleInputsOps) - len(TwoInputOps)]
    def construct(self, x):
        x = self.bias_add(x, self.bias)
        if i < len(SingleInputsOps):
          x = self.layer(x)
        elif i < len(SingleInputsOps) + len(TwoInputOps):
          x = self.layer(x,x)
        else:
          x = self.layer(x, 1)
        return x

M.context.set_context(mode=M.context.PYNATIVE_MODE,device_target="GPU", save_graphs=False)

index = 0
if len(sys.argv) > 1:
    index = int(argv[1])

#n = SingleLayer(index)

print("SingleInputsOps len is", len(SingleInputsOps))
for i in range(len(SingleInputsOps) + len(TwoInputOps) + len(OneInputAndNumOps)):
  n = SingleLayer(i)
  x=M.Tensor(np.random.randn(BATCH,CHANNELS,HEIGHT,WIDTH), M.float32)
  print (i, n.layer, end =" ")
  out = n(x)
  print (out.shape)

#export(g_net, dout, x, scale, saved_mean, saved_variance, reserve, file_name="bn_grad", file_format='MINDIR')


#dx = g_net(dout, x, scale, saved_mean, saved_variance, reserve)

