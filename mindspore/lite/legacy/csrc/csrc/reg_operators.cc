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

#include "runtime/runtime_api.h"

#ifdef MS_COMPILE_IOS
extern "C" {
using TensorSet = const Vector<DLTensor *>;
extern int Activation_ndim1_float32_TANH(TensorSet &);
extern int CaffePReLU_ndim4_float32_channelNotShared(TensorSet &);
extern int DeConv2D_ndim5_float32_k2_s2_p0000_d1_act0_vc4_vh2_vw12_hasbias1(TensorSet &);
extern int DeConv2D_ndim5_float32_k2_s2_p0000_d1_act0_vc4_vh2_vw2_hasbias0(TensorSet &);
extern int DeConv2D_ndim5_float32_k2_s2_p0000_d1_act0_vc4_vh2_vw2_hasbias1(TensorSet &);
extern int DeConv2D_ndim5_float32_k2_s2_p0000_d1_act0_vc4_vh2_vw4_hasbias1(TensorSet &);
extern int DeConv2D_ndim5_float32_k2_s2_p0000_d1_act0_vc4_vh2_vw8_hasbias1(TensorSet &);
extern int LeakyReLU_ndim4_float32(TensorSet &);
extern int Mean_ndim3_float32_axis2_keepDims(TensorSet &);
extern int Mean_ndim4_float32_axis12_notkeepDims(TensorSet &);
extern int Mean_ndim4_float32_axis23_keepDims(TensorSet &);
extern int Mean_ndim4_float32_axis2_keepDims(TensorSet &);
extern int Mean_ndim4_float32_axis3_keepDims(TensorSet &);
extern int Power_ndim4_float32(TensorSet &);
extern int Resize_ndim4_float32_bilinear_Align(TensorSet &);
extern int Resize_ndim4_float32_bilinear_NotAlign(TensorSet &);
extern int Resize_ndim4_float32_nearest_neighbor_NotAlign(TensorSet &);
}
#endif  // MS_COMPILE_IOS

namespace mindspore {
namespace predict_c {
#ifdef MS_COMPILE_IOS
extern void _kCPUOpT_Squeeze();
extern void _kCPUOpT_CaffeCrop();
extern void _kCPUOpT_Nhwc2Nchw();
extern void _kCPUOpT_Nchw2Nhwc();
extern void _kCPUOpT_Scale();
extern void _kCPUOpT_SoftMax();
extern void _kCPUInferShapeOpT_Power();
extern void _kCPUOpT_Activation();
extern void _kCPUInferShapeOpT_Activation();
extern void _kCPUInferShapeOpT_Resize();
extern void _kCPUOpT_StridedSlice();
extern void _kCPUOpT_Slice();
extern void _kCPUOpT_FullConnection();
extern void _kCPUOpT_Split();
extern void _kCPUInferShapeOpT_Mean();
extern void _kCPUOpT_Maximum();
extern void _kCPUOpT_Pad();
extern void _kCPUOpT_FusedBatchNorm();
extern void _kCPUOpT_Mul();
extern void _kCPUInferShapeOpT_Shape();
extern void _kCPUOpT_Eltwise();
extern void _kCPUInferShapeOpT_Stack();
extern void _kCPUOpT_Sub();
extern void _kCPUOpT_Range();
extern void _kCPUOpT_Rank();
extern void _kCPUOpT_Reverse();
extern void _kCPUOpT_Reshape();
extern void _kCPUOpT_ReverseSequence();
extern void _kCPUOpT_DeDepthwiseConv2D();
extern void _kCPUOpT_Conv2D();
extern void _kCPUOpT_DepthwiseConv2D();
#ifdef MS_USE_FP16
extern void _kCPUOpT_DeConv2D();
#else
extern void _kCPUInferShapeOpT_DeConv2D();
#endif
extern void _kCPUOpT_CaffeBatchNorm();
extern void _kCPUOpT_ExpandDims();
extern void _kCPUInferShapeOpT_CaffePReLU();
extern void _kCPUInferShapeOpT_LeakyReLU();
extern void _kCPUOpT_Pooling();
extern void _kCPUOpT_ArgMax();
extern void _kCPUOpT_ArgMin();
extern void _kCPUOpT_Cast();
extern void _kCPUOpT_MatMul();
extern void _kCPUOpT_QuantDTypeCast();
extern void _kCPUInferShapeOpT_Permute();
extern void _kCPUOpT_Tile();
extern void _kCPUOpT_BiasAdd();
extern void _kCPUOpT_Rsqrt();
extern void _kCPUOpT_Concat();
extern void _kCPUOpT_Add();
extern void _kCPUOpT_DetectionPostProcess();
extern void _kCPUOpT_Unique();
extern void _kCPUOpT_Reduce();
extern void _kCPUOpT_Transpose();
extern void _kCPUOpT_RealDiv();
extern void _kCPUOpT_Ceil();
extern void _kCPUOpT_AddN();
extern void _kCPUOpT_DepthToSpace();
extern void _kCPUOpT_Floor();
extern void _kCPUOpT_FloorDiv();
extern void _kCPUOpT_FloorMod();
extern void _kCPUOpT_Gather();
extern void _kCPUOpT_GatherNd();
extern void _kCPUInferShapeOpT_Lrn();
extern void _kCPUOpT_LocalResponseNormalization();
extern void _kCPUOpT_LogicalOr();
extern void _kCPUOpT_LogicalAnd();
extern void _kCPUOpT_LogicalNot();
extern void _kCPUOpT_Minimum();
extern void _kCPUOpT_Maxmum();
extern void _kCPUOpT_Round();
extern void _kCPUOpT_SpaceToBatch();
extern void _kCPUOpT_SpaceToDepth();
extern void _kCPUOpT_Unstack();
extern void _kCPUOpT_TopK();
extern void _kCPUOpT_Fill();
extern void _kCPUOpT_BatchMatMul();
extern void _kCPUOpT_Sin();
extern void _kCPUOpT_Cos();
extern void _kCPUOpT_Log();
extern void _kCPUOpT_Abs();
extern void _kCPUOpT_Exp();
extern void _kCPUOpT_Sqrt();
extern void _kCPUOpT_Square();
extern void _kCPUOpT_Scatter();
extern void _kCPUOpT_SquaredDifference();
extern void _kCPUOpT_Where();

//=============tvm module and operators========================
extern void RegisterTVMModule();

static void RegisterTVMOps() {
  LiteBackendRegisterSystemLibSymbol("Activation_ndim1_float32_TANH",
                                     reinterpret_cast<void *>(Activation_ndim1_float32_TANH));
  LiteBackendRegisterSystemLibSymbol("CaffePReLU_ndim4_float32_channelNotShared",
                                     reinterpret_cast<void *>(CaffePReLU_ndim4_float32_channelNotShared));
  LiteBackendRegisterSystemLibSymbol(
    "DeConv2D_ndim5_float32_k2_s2_p0000_d1_act0_vc4_vh2_vw12_hasbias1",
    reinterpret_cast<void *>(DeConv2D_ndim5_float32_k2_s2_p0000_d1_act0_vc4_vh2_vw12_hasbias1));
  LiteBackendRegisterSystemLibSymbol(
    "DeConv2D_ndim5_float32_k2_s2_p0000_d1_act0_vc4_vh2_vw2_hasbias0",
    reinterpret_cast<void *>(DeConv2D_ndim5_float32_k2_s2_p0000_d1_act0_vc4_vh2_vw2_hasbias0));
  LiteBackendRegisterSystemLibSymbol(
    "DeConv2D_ndim5_float32_k2_s2_p0000_d1_act0_vc4_vh2_vw2_hasbias1",
    reinterpret_cast<void *>(DeConv2D_ndim5_float32_k2_s2_p0000_d1_act0_vc4_vh2_vw2_hasbias1));
  LiteBackendRegisterSystemLibSymbol(
    "DeConv2D_ndim5_float32_k2_s2_p0000_d1_act0_vc4_vh2_vw4_hasbias1",
    reinterpret_cast<void *>(DeConv2D_ndim5_float32_k2_s2_p0000_d1_act0_vc4_vh2_vw4_hasbias1));
  LiteBackendRegisterSystemLibSymbol(
    "DeConv2D_ndim5_float32_k2_s2_p0000_d1_act0_vc4_vh2_vw8_hasbias1",
    reinterpret_cast<void *>(DeConv2D_ndim5_float32_k2_s2_p0000_d1_act0_vc4_vh2_vw8_hasbias1));
  LiteBackendRegisterSystemLibSymbol("LeakyReLU_ndim4_float32",
                                     reinterpret_cast<void *>(LeakyReLU_ndim4_float32));
  LiteBackendRegisterSystemLibSymbol("Mean_ndim3_float32_axis2_keepDims",
                                     reinterpret_cast<void *>(Mean_ndim3_float32_axis2_keepDims));
  LiteBackendRegisterSystemLibSymbol("Mean_ndim4_float32_axis12_notkeepDims",
                                     reinterpret_cast<void *>(Mean_ndim4_float32_axis12_notkeepDims));
  LiteBackendRegisterSystemLibSymbol("Mean_ndim4_float32_axis2_keepDims",
                                     reinterpret_cast<void *>(Mean_ndim4_float32_axis2_keepDims));
  LiteBackendRegisterSystemLibSymbol("Mean_ndim4_float32_axis23_keepDims",
                                     reinterpret_cast<void *>(Mean_ndim4_float32_axis23_keepDims));
  LiteBackendRegisterSystemLibSymbol("Mean_ndim4_float32_axis3_keepDims",
                                     reinterpret_cast<void *>(Mean_ndim4_float32_axis3_keepDims));
  LiteBackendRegisterSystemLibSymbol("Power_ndim4_float32", reinterpret_cast<void *>(Power_ndim4_float32));
  LiteBackendRegisterSystemLibSymbol("Resize_ndim4_float32_bilinear_Align",
                                     reinterpret_cast<void *>(Resize_ndim4_float32_bilinear_Align));
  LiteBackendRegisterSystemLibSymbol("Resize_ndim4_float32_bilinear_NotAlign",
                                     reinterpret_cast<void *>(Resize_ndim4_float32_bilinear_NotAlign));
  LiteBackendRegisterSystemLibSymbol("Resize_ndim4_float32_nearest_neighbor_NotAlign",
                                     reinterpret_cast<void *>(Resize_ndim4_float32_nearest_neighbor_NotAlign));
}

static void RegisterModule() {
  RegisterTVMModule();
  RegisterTVMOps();
}
//============end tvm module and operators===========================================
void registerOps() {
  _kCPUOpT_Squeeze();
  _kCPUOpT_CaffeCrop();
  _kCPUOpT_Nhwc2Nchw();
  _kCPUOpT_Nchw2Nhwc();
  _kCPUOpT_Exp();
  _kCPUOpT_Scale();
  _kCPUOpT_SoftMax();
  _kCPUInferShapeOpT_Power();
  _kCPUOpT_Activation();
  _kCPUInferShapeOpT_Activation();
  _kCPUInferShapeOpT_Resize();
  _kCPUOpT_StridedSlice();
  _kCPUOpT_Slice();
  _kCPUOpT_FullConnection();
  _kCPUOpT_Split();
  _kCPUInferShapeOpT_Mean();
  _kCPUOpT_Maximum();
  _kCPUOpT_Pad();
  _kCPUOpT_FusedBatchNorm();
  _kCPUOpT_Mul();
  _kCPUInferShapeOpT_Shape();
  _kCPUOpT_Eltwise();
  _kCPUInferShapeOpT_Stack();
  _kCPUOpT_Sub();
  _kCPUOpT_Range();
  _kCPUOpT_Rank();
  _kCPUOpT_Reshape();
  _kCPUOpT_Reverse();
  _kCPUOpT_ReverseSequence();
  _kCPUOpT_DeDepthwiseConv2D();
  _kCPUOpT_Conv2D();
  _kCPUOpT_DepthwiseConv2D();
#ifdef MS_USE_FP16
  _kCPUOpT_DeConv2D();
#else
  _kCPUInferShapeOpT_DeConv2D();
#endif
  _kCPUOpT_CaffeBatchNorm();
  _kCPUOpT_ExpandDims();
  _kCPUInferShapeOpT_CaffePReLU();
  _kCPUInferShapeOpT_LeakyReLU();
  _kCPUOpT_Pooling();
  _kCPUOpT_ArgMax();
  _kCPUOpT_ArgMin();
  _kCPUOpT_Cast();
  _kCPUOpT_MatMul();
  _kCPUOpT_QuantDTypeCast();
  _kCPUInferShapeOpT_Permute();
  _kCPUOpT_Tile();
  _kCPUOpT_BiasAdd();
  _kCPUOpT_Rsqrt();
  _kCPUOpT_Concat();
  _kCPUOpT_Add();
  _kCPUOpT_DetectionPostProcess();
  _kCPUOpT_Unique();
  _kCPUOpT_Reduce();
  _kCPUOpT_Transpose();
  _kCPUOpT_RealDiv();
  _kCPUOpT_Ceil();
  _kCPUOpT_AddN();
  _kCPUOpT_DepthToSpace();
  _kCPUOpT_Floor();
  _kCPUOpT_FloorDiv();
  _kCPUOpT_FloorMod();
  _kCPUOpT_Gather();
  _kCPUOpT_GatherNd();
  _kCPUOpT_LocalResponseNormalization();
  _kCPUOpT_LogicalOr();
  _kCPUOpT_LogicalAnd();
  _kCPUOpT_LogicalNot();
  _kCPUOpT_Minimum();
  _kCPUOpT_Maximum();
  _kCPUOpT_Round();
  _kCPUOpT_SpaceToBatch();
  _kCPUOpT_SpaceToDepth();
  _kCPUOpT_Unstack();
  _kCPUOpT_TopK();
  _kCPUOpT_Fill();
  _kCPUOpT_BatchMatMul();
  _kCPUOpT_Sin();
  _kCPUOpT_Cos();
  _kCPUOpT_Log();
  _kCPUOpT_Abs();
  _kCPUOpT_Sqrt();
  _kCPUOpT_Square();
  _kCPUOpT_Scatter();
  _kCPUOpT_SquaredDifference();
  _kCPUOpT_Where();

  RegisterModule();
}
#endif  // MS_COMPILE_IOS
}  //  namespace predict_c
}  //  namespace mindspore
