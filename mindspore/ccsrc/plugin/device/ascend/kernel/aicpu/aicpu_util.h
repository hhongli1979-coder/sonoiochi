/**
 * Copyright 2020 Huawei Technologies Co., Ltd
 *
 * Licensed under the Apache License, Version 2.0 (the "License");
 * you may not use this file except in compliance with the License.
 * You may obtain a copy of the License at
 *
 * http://www.apache.org/licenses/LICENSE-2.0
 *
 * Unless required by applicable law or agreed to in writing, software
 * distributed under the License is distributed on an "AS IS" BASIS,
 * WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
 * See the License for the specific language governing permissions and
 * limitations under the License.
 */
#ifndef MINDSPORE_CCSRC_BACKEND_KERNEL_COMPILER_AICPU_AICPU_UTIL_H_
#define MINDSPORE_CCSRC_BACKEND_KERNEL_COMPILER_AICPU_AICPU_UTIL_H_

#include <cstdint>
#include <utility>
#include <memory>
#include <vector>
#include <map>
#include <set>
#include <string>
#include "kernel/kernel.h"
namespace mindspore {
namespace kernel {
constexpr auto kLibAicpuKernelSoName = "libaicpu_kernels.so";
constexpr auto kLibCpuKernelSoName = "libcpu_kernels.so";
constexpr auto kDataFormat = "data_format";

constexpr auto kACos = "ACos";
constexpr auto kAbs = "Abs";
constexpr auto kAcosh = "Acosh";
constexpr auto kAdaptiveAvgPool3D = "AdaptiveAvgPool3D";
constexpr auto kAdaptiveAvgPool3DGrad = "AdaptiveAvgPool3DGrad";
constexpr auto kAdaptiveMaxPool2D = "AdaptiveMaxPool2D";
constexpr auto kAdaptiveMaxPool2DGrad = "AdaptiveMaxPool2DGrad";
constexpr auto kAdaptiveMaxPool3D = "AdaptiveMaxPool3D";
constexpr auto kAdaptiveMaxPool3DGrad = "AdaptiveMaxPool3DGrad";
constexpr auto kAdd = "Add";
constexpr auto kAddcdiv = "Addcdiv";
constexpr auto kAddcmul = "Addcmul";
constexpr auto kAffineGrid = "AffineGrid";
constexpr auto kArgmax = "Argmax";
constexpr auto kArgmin = "Argmin";
constexpr auto kAsin = "Asin";
constexpr auto kAsinh = "Asinh";
constexpr auto kAtanh = "Atanh";
constexpr auto kAvgPoolGradV1 = "AvgPoolGradV1";
constexpr auto kAvgPoolV1 = "AvgPoolV1";
constexpr auto kBetainc = "Betainc";
constexpr auto kCTCLossV2 = "CTCLossV2";
constexpr auto kCTCLossV2Grad = "CTCLossV2Grad";
constexpr auto kCacheSwapTable = "CacheSwapTable";
constexpr auto kCast = "Cast";
constexpr auto kChannelName = "channel_name";
constexpr auto kChannelShuffle = "ChannelShuffle";
constexpr auto kCheckNumerics = "CheckNumerics";
constexpr auto kCol2Im = "Col2Im";
constexpr auto kCompareAndBitpack = "CompareAndBitpack";
constexpr auto kConcatOffset = "ConcatOffset";
constexpr auto kConcatOffsetV1 = "ConcatOffsetV1";
constexpr auto kConj = "Conj";
constexpr auto kConjugateTranspose = "ConjugateTranspose";
constexpr auto kCosh = "Cosh";
constexpr auto kCpuRunApi = "RunCpuKernel";
constexpr auto kCross = "Cross";
constexpr auto kCumProd = "CumProd";
constexpr auto kCumSum = "CumSum";
constexpr auto kDeformableOffsets = "DeformableOffsets";
constexpr auto kDeformableOffsetsGrad = "DeformableOffsetsGrad";
constexpr auto kDiv = "Div";
constexpr auto kDropout2D = "Dropout2D";
constexpr auto kDropout3D = "Dropout3D";
constexpr auto kDropoutGenMaskOpName = "DropoutGenMask";
constexpr auto kDynamicStitch = "DynamicStitch";
constexpr auto kEditDistance = "EditDistance";
constexpr auto kEnvironCreate = "EnvironCreate";
constexpr auto kEnvironDestroyAll = "EnvironDestroyAll";
constexpr auto kEnvironGet = "EnvironGet";
constexpr auto kEnvironSet = "EnvironSet";
constexpr auto kEqual = "Equal";
constexpr auto kExpand = "Expand";
constexpr auto kExpandDims = "ExpandDims";
constexpr auto kExtractGlimpse = "ExtractGlimpse";
constexpr auto kFSEDecode = "FSEDecode";
constexpr auto kFillDiagonal = "FillDiagonal";
constexpr auto kFillV2 = "FillV2";
constexpr auto kFlatten = "Flatten";
constexpr auto kFloorDiv = "FloorDiv";
constexpr auto kFmax = "Fmax";
constexpr auto kFmin = "Fmin";
constexpr auto kGLU = "GLU";
constexpr auto kGather = "Gather";
constexpr auto kGatherD = "GatherD";
constexpr auto kGatherDGradV2 = "GatherDGradV2";
constexpr auto kGetNext = "GetNext";
constexpr auto kGreater = "Greater";
constexpr auto kGreaterEqual = "GreaterEqual";
constexpr auto kGridSampler2D = "GridSampler2D";
constexpr auto kGridSampler2DGrad = "GridSampler2DGrad";
constexpr auto kGridSampler3D = "GridSampler3D";
constexpr auto kGridSampler3DGrad = "GridSampler3DGrad";
constexpr auto kHSigmoid = "HSigmoid";
constexpr auto kHSigmoidGrad = "HSigmoidGrad";
constexpr auto kHistogram = "Histogram";
constexpr auto kIdentity = "Identity";
constexpr auto kIdentityN = "IdentityN";
constexpr auto kIm2Col = "Im2Col";
constexpr auto kIndexPut = "IndexPut";
constexpr auto kInitData = "InitData";
constexpr auto kInitDataSetQueue = "InitDataSetQueue";
constexpr auto kIsInf = "IsInf";
constexpr auto kIsNan = "IsNan";
constexpr auto kKLDivLoss = "KLDivLoss";
constexpr auto kKLDivLossGrad = "KLDivLossGrad";
constexpr auto kLess = "Less";
constexpr auto kLinSpace = "LinSpace";
constexpr auto kLog1p = "Log1p";
constexpr auto kLogMatrixDeterminant = "LogMatrixDeterminant";
constexpr auto kMaskedFill = "MaskedFill";
constexpr auto kMaskedScatter = "MaskedScatter";
constexpr auto kMaskedSelect = "MaskedSelect";
constexpr auto kMaskedSelectGrad = "MaskedSelectGrad";
constexpr auto kMatrixBandPart = "MatrixBandPart";
constexpr auto kMatrixDiagPartV3 = "MatrixDiagPartV3";
constexpr auto kMatrixDiagV3 = "MatrixDiagV3";
constexpr auto kMaxPoolGradV1 = "MaxPoolGradV1";
constexpr auto kMaxPoolV1 = "MaxPoolV1";
constexpr auto kMeshgrid = "Meshgrid";
constexpr auto kNameRangeV2 = "RangeV2";
constexpr auto kNeg = "Neg";
constexpr auto kNonMaxSuppressionV3 = "NonMaxSuppressionV3";
constexpr auto kNonZero = "NonZero";
constexpr auto kNotEqual = "NotEqual";
constexpr auto kOnesLike = "OnesLike";
constexpr auto kOutputShapes = "output_shapes";
constexpr auto kOutputTypes = "output_types";
constexpr auto kPack = "Pack";
constexpr auto kPadAndShift = "PadAndShift";
constexpr auto kPrint = "Print";
constexpr auto kPriorityReplayBufferCreate = "PriorityReplayBufferCreate";
constexpr auto kPriorityReplayBufferDestroy = "PriorityReplayBufferDestroy";
constexpr auto kPriorityReplayBufferPush = "PriorityReplayBufferPush";
constexpr auto kPriorityReplayBufferSample = "PriorityReplayBufferSample";
constexpr auto kPriorityReplayBufferUpdate = "PriorityReplayBufferUpdate";
constexpr auto kQuantDTypeCast = "QuantDTypeCast";
constexpr auto kQueueName = "queue_name";
constexpr auto kRaggedTensorToSparse = "RaggedTensorToSparse";
constexpr auto kRaggedTensorToTensor = "RaggedTensorToTensor";
constexpr auto kRandomChoiceWithMask = "RandomChoiceWithMask";
constexpr auto kRandomShuffle = "RandomShuffle";
constexpr auto kRandpermV2 = "RandpermV2";
constexpr auto kRange = "Range";
constexpr auto kReLUV3 = "ReLUV3";
constexpr auto kRealDiv = "RealDiv";
constexpr auto kReservoirReplayBufferCreate = "ReservoirReplayBufferCreate";
constexpr auto kReservoirReplayBufferDestroy = "ReservoirReplayBufferDestroy";
constexpr auto kReservoirReplayBufferPush = "ReservoirReplayBufferPush";
constexpr auto kReservoirReplayBufferSample = "ReservoirReplayBufferSample";
constexpr auto kReshape = "Reshape";
constexpr auto kResizeBilinear = "ResizeBilinear";
constexpr auto kResizeBilinearGrad = "ResizeBilinearGrad";
constexpr auto kResizeNearestNeighborV2 = "ResizeNearestNeighborV2";
constexpr auto kResizeNearestNeighborV2Grad = "ResizeNearestNeighborV2Grad";
constexpr auto kResizeV2 = "ResizeV2";
constexpr auto kResizeV2Grad = "ResizeV2Grad";
constexpr auto kRightShift = "RightShift";
constexpr auto kRound = "Round";
constexpr auto kRsqrt = "Rsqrt";
constexpr auto kSampleDistortedBoundingBoxV2 = "SampleDistortedBoundingBoxV2";
constexpr auto kScatterNdMax = "ScatterNdMax";
constexpr auto kScatterNdMin = "ScatterNdMin";
constexpr auto kSearchSorted = "SearchSorted";
constexpr auto kSeed = "seed";
constexpr auto kSeed0 = "Seed0";
constexpr auto kSeed1 = "Seed1";
constexpr auto kSeed2 = "seed2";
constexpr auto kSegmentMean = "SegmentMean";
constexpr auto kSegmentSum = "SegmentSum";
constexpr auto kSequenceAdd = "SequenceAdd";
constexpr auto kSequenceAddN = "SequenceAddN";
constexpr auto kSequenceAddOffset = "SequenceAddOffset";
constexpr auto kSequenceConcat = "SequenceConcat";
constexpr auto kSequenceStack = "SequenceStack";
constexpr auto kShapes = "shapes";
constexpr auto kSharedName = "shared_name";
constexpr auto kSign = "Sign";
constexpr auto kSliceGrad = "SliceGrad";
constexpr auto kSmoothL1Loss = "SmoothL1Loss";
constexpr auto kSmoothL1LossGrad = "SmoothL1LossGrad";
constexpr auto kSort = "Sort";
constexpr auto kSparseConcat = "SparseConcat";
constexpr auto kSparseCross = "SparseCross";
constexpr auto kSparseSegmentMeanGrad = "SparseSegmentMeanGrad";
constexpr auto kSparseSegmentSum = "SparseSegmentSum";
constexpr auto kSparseSoftmaxCrossEntropyWithLogitsV2 = "SparseSoftmaxCrossEntropyWithLogitsV2";
constexpr auto kSparseTensorDenseMatmul = "SparseTensorDenseMatmul";
constexpr auto kSparseToDenseV2 = "SparseToDenseV2";
constexpr auto kSquare = "Square";
constexpr auto kSquaredDifference = "SquaredDifference";
constexpr auto kSqueeze = "Squeeze";
constexpr auto kStack = "Stack";
constexpr auto kStackDestroy = "StackDestroy";
constexpr auto kStackInit = "StackInit";
constexpr auto kStackPop = "StackPop";
constexpr auto kStackPush = "StackPush";
constexpr auto kStatelessDropOutGenMask = "StatelessDropOutGenMask";
constexpr auto kStft = "Stft";
constexpr auto kStridedSliceV2 = "StridedSliceV2";
constexpr auto kStridedSliceV2Grad = "StridedSliceV2Grad";
constexpr auto kSub = "Sub";
constexpr auto kSubAndFilter = "SubAndFilter";
constexpr auto kTan = "Tan";
constexpr auto kTanhGrad = "TanhGrad";
constexpr auto kTensorScatterElements = "TensorScatterElements";
constexpr auto kTopK = "TopK";
constexpr auto kTopKV2 = "TopKV2";
constexpr auto kTril = "Tril";
constexpr auto kTriu = "Triu";
constexpr auto kTypes = "types";
constexpr auto kUniformCandidateSampler = "UniformCandidateSampler";
constexpr auto kUniqueConsecutive = "UniqueConsecutive";
constexpr auto kUnstack = "Unstack";
constexpr auto kUpdateCache = "UpdateCache";
constexpr auto kUpsampleNearest3D = "UpsampleNearest3D";
constexpr auto kUpsampleNearest3DGrad = "UpsampleNearest3DGrad";
constexpr auto kUpsampleTrilinear3D = "UpsampleTrilinear3D";
constexpr auto kUpsampleTrilinear3DGrad = "UpsampleTrilinear3DGrad";
constexpr auto kZerosLike = "ZerosLike";
constexpr auto kZeta = "Zeta";

const std::set<std::string> kCpuKernelOps{kACos,
                                          kAcosh,
                                          kAdaptiveMaxPool2D,
                                          kAdd,
                                          kAddcdiv,
                                          kAddcmul,
                                          kAffineGrid,
                                          kAsin,
                                          kAsinh,
                                          kAtanh,
                                          kCTCLossV2,
                                          kCTCLossV2Grad,
                                          kCompareAndBitpack,
                                          kConjugateTranspose,
                                          kCosh,
                                          kCross,
                                          kCumSum,
                                          kDynamicStitch,
                                          kEqual,
                                          kFillDiagonal,
                                          kGather,
                                          kGreater,
                                          kGreaterEqual,
                                          kGridSampler2D,
                                          kGridSampler2DGrad,
                                          kGridSampler3D,
                                          kGridSampler3DGrad,
                                          kIdentity,
                                          kLess,
                                          kLinSpace,
                                          kMaskedFill,
                                          kMaskedScatter,
                                          kMatrixDiagPartV3,
                                          kMatrixDiagV3,
                                          kNeg,
                                          kNonZero,
                                          kNotEqual,
                                          kOnesLike,
                                          kRandpermV2,
                                          kRealDiv,
                                          kResizeBilinear,
                                          kResizeBilinearGrad,
                                          kRound,
                                          kRsqrt,
                                          kScatterNdMax,
                                          kScatterNdMin,
                                          kSearchSorted,
                                          kSort,
                                          kSparseSegmentSum,
                                          kSquare,
                                          kSquaredDifference,
                                          kStatelessDropOutGenMask,
                                          kStft,
                                          kSub,
                                          kTan,
                                          kTanhGrad,
                                          kTensorScatterElements,
                                          kTopK,
                                          kTriu,
                                          kZeta};

const std::set<std::string> kCacheKernelOps{kUpdateCache, kCacheSwapTable,      kSubAndFilter, kPadAndShift, kDropout3D,
                                            kDropout2D,   kNonMaxSuppressionV3, kGetNext,      kInitData,    kPrint};
const std::set<std::string> kCpuKernelBaseOps{kDropoutGenMaskOpName,
                                              kRandomChoiceWithMask,
                                              kEnvironCreate,
                                              kEnvironSet,
                                              kEnvironGet,
                                              kEnvironDestroyAll,
                                              kPriorityReplayBufferCreate,
                                              kPriorityReplayBufferPush,
                                              kPriorityReplayBufferSample,
                                              kPriorityReplayBufferUpdate,
                                              kPriorityReplayBufferDestroy,
                                              kReservoirReplayBufferCreate,
                                              kReservoirReplayBufferPush,
                                              kReservoirReplayBufferSample,
                                              kReservoirReplayBufferDestroy,
                                              kGatherDGradV2,
                                              kConcatOffset,
                                              kSequenceAdd,
                                              kSequenceAddN,
                                              kSequenceAddOffset,
                                              kSequenceConcat,
                                              kSequenceStack,
                                              kSliceGrad,
                                              kRandomShuffle,
                                              kRange,
                                              kQuantDTypeCast,
                                              kFSEDecode,
                                              kReshape,
                                              kFlatten,
                                              kSqueeze,
                                              kUniformCandidateSampler,
                                              kExpandDims,
                                              kCast};
const std::set<std::string> kDynamicInputOps{kRaggedTensorToTensor,
                                             kSparseCross,
                                             kRaggedTensorToSparse,
                                             kPrint,
                                             kPack,
                                             kMeshgrid,
                                             kStackInitOpName,
                                             kStackDestroyOpName,
                                             kStackPushOpName,
                                             kStackPopOpName,
                                             kDynamicStitch,
                                             kPriorityReplayBufferPush,
                                             kPriorityReplayBufferSample,
                                             kReservoirReplayBufferPush,
                                             kReservoirReplayBufferSample,
                                             kIdentityN,
                                             kIndexPut,
                                             kSparseConcat,
                                             kConcatOffsetV1};
const std::map<std::string, std::string> kOpNameToAicpuOpNameMap{
  {kKLDivLoss, "KLDiv"},
  {kKLDivLossGrad, "KlDivLossGrad"},
  {kHistogram, "HistogramD"},
  {kMaxPoolV1, "MaxPool"},
  {kCol2Im, "Col2im"},
  {kIm2Col, "Im2col"},
  {kMaxPoolGradV1, "MaxPoolGrad"},
  {kUpsampleNearest3D, "UpsampleNearest3d"},
  {kUpsampleNearest3DGrad, "UpsampleNearest3dGrad"},
  {kNameRangeV2, "Range"},
  {kReLUV3, "Relu"},
  {kSparseTensorDenseMatmul, "SparseTensorDenseMatMul"},
  {kFillV2, "Fill"},
  {kUpsampleTrilinear3D, "UpsampleTrilinear3d"},
  {kUpsampleTrilinear3DGrad, "UpsampleTrilinear3dGrad"},
  {kStack, "Pack"},
  {kUnstack, "Unpack"},
  {kGather, "GatherV2"},
  {kCumSum, "Cumsum"},
  {kCumProd, "Cumprod"},
  {kSampleDistortedBoundingBoxV2, "SampleDistortedBoundingBoxExt2"},
  {kSparseSoftmaxCrossEntropyWithLogitsV2, "SparseSoftmaxCrossEntropyWithLogits"},
  {kSparseToDenseV2, "SparseToDense"},
  {kSmoothL1Loss, "SmoothL1LossV2"},
  {kSmoothL1LossGrad, "SmoothL1LossGradV2"},
  {kAvgPoolV1, "AvgPool"},
  {kNonZero, "Where"},
  {kAvgPoolGradV1, "AvgPoolGrad"},
  {kAdaptiveMaxPool2D, "AdaptiveMaxPool2d"},
  {kAdaptiveMaxPool2DGrad, "AdaptiveMaxPool2dGrad"},
  {kConcatOffsetV1, "ConcatOffset"},
  {kAdaptiveAvgPool3D, "AdaptiveAvgPool3d"},
  {kAdaptiveAvgPool3DGrad, "AdaptiveAvgPool3dGrad"},
  {kTensorScatterElements, "ScatterElements"},
  {kACos, "Acos"},
  {kHSigmoid, "HardSigmoid"},
  {kFmin, "Minimum"},
  {kFmax, "Maximum"},
  {kHSigmoidGrad, "HardSigmoidGrad"},
  {kArgmax, "ArgMax"},
  {kArgmin, "ArgMin"},
  {kResizeV2, "Resize"},
  {kResizeV2Grad, "ResizeGrad"},
  {kGLU, "Glu"},
  {kChannelShuffle, "ShuffleChannel"},
  {kStridedSliceV2, "StridedSlice"},
  {kAdaptiveMaxPool3D, "AdaptiveMaxPool3d"},
  {kRandpermV2, "StatelessRandperm"},
  {kStridedSliceV2Grad, "StridedSliceGrad"},
  {kAdaptiveMaxPool3DGrad, "AdaptiveMaxPool3dGrad"}};

class AicpuOpUtil {
 public:
  static int MsTypeToProtoType(TypeId ms_type);
  static int ProtoTypeToMsType(int proto_type);

 private:
  // kernel id
  static uint64_t KernelId_;
};

class OpKernelBin {
 public:
  OpKernelBin(std::string name, std::vector<char> &&data) : name_(std::move(name)), data_(std::move(data)) {}
  ~OpKernelBin() = default;

  const std::string &GetName() const { return name_; }
  const uint8_t *GetBinData() const { return reinterpret_cast<const uint8_t *>(data_.data()); }
  size_t GetBinDataSize() const { return data_.size(); }
  OpKernelBin(const OpKernelBin &) = delete;
  const OpKernelBin &operator=(const OpKernelBin &) = delete;

  bool loaded() const { return loaded_; }
  void SetLoaded(bool flag) { loaded_ = flag; }

 private:
  std::string name_;
  std::vector<char> data_;
  bool loaded_{false};
};

using OpKernelBinPtr = std::shared_ptr<OpKernelBin>;
}  // namespace kernel
}  // namespace mindspore

#endif  // MINDSPORE_CCSRC_BACKEND_KERNEL_COMPILER_AICPU_AICPU_UTIL_H_
