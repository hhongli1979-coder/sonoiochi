/**
 * Copyright 2021 Huawei Technologies Co., Ltd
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

#include "src/delegate/npu/npu_delegate.h"
#include <queue>
#include "include/errorcode.h"
#include "src/common/prim_util.h"
#include "src/delegate/npu/pass/npu_pass_utils.h"
#include "src/delegate/npu/op/npu_op.h"
#include "src/delegate/npu/op/activation_npu.h"
#include "src/delegate/npu/op/argmax_npu.h"
#include "src/delegate/npu/op/arithmetic_npu.h"
#include "src/delegate/npu/op/arithmetic_self_npu.h"
#include "src/delegate/npu/op/avg_pooling_npu.h"
#include "src/delegate/npu/op/batchnorm_npu.h"
#include "src/delegate/npu/op/cast_npu.h"
#include "src/delegate/npu/op/concat_npu.h"
#include "src/delegate/npu/op/convolution_npu.h"
#include "src/delegate/npu/op/crop_and_resize_npu.h"
#include "src/delegate/npu/op/deconvolution_npu.h"
#include "src/delegate/npu/op/eltwise_npu.h"
#include "src/delegate/npu/op/expand_dims_npu.h"
#include "src/delegate/npu/op/fullconnection_npu.h"
#include "src/delegate/npu/op/gather_npu.h"
#include "src/delegate/npu/op/instance_norm_npu.h"
#include "src/delegate/npu/op/matmul_npu.h"
#include "src/delegate/npu/op/max_pooling_npu.h"
#include "src/delegate/npu/op/pad_npu.h"
#include "src/delegate/npu/op/reduce_npu.h"
#include "src/delegate/npu/op/reshape_npu.h"
#include "src/delegate/npu/op/resize_npu.h"
#include "src/delegate/npu/op/scale_npu.h"
#include "src/delegate/npu/op/slice_npu.h"
#include "src/delegate/npu/op/softmax_npu.h"
#include "src/delegate/npu/op/split_npu.h"
#include "src/delegate/npu/op/squeeze_npu.h"
#include "src/delegate/npu/op/strided_slice_npu.h"
#include "src/delegate/npu/op/tile_npu.h"
#include "src/delegate/npu/op/transpose_npu.h"
#include "src/delegate/npu/op/unsqueeze_npu.h"
#include "src/delegate/npu/npu_graph.h"
#include "src/delegate/delegate_utils.h"
#include "src/delegate/npu/pass/npu_transform_pass.h"
#include "src/delegate/npu/pass/npu_insert_transform_pass.h"
#include "src/delegate/npu/pass/npu_fusion_pass.h"
#include "src/delegate/npu/pass/npu_infer_format_pass.h"
#include "src/delegate/npu/pass/npu_trans_addition_pass.h"

using mindspore::lite::RET_ERROR;
using mindspore::lite::RET_OK;

namespace mindspore {
NPUDelegate::~NPUDelegate() {
  if (npu_manager_ != nullptr) {
    npu_manager_->Reset();
    delete npu_manager_;
    npu_manager_ = nullptr;
  }
  if (pass_manager_ != nullptr) {
    pass_manager_->Clear();
    delete pass_manager_;
    pass_manager_ = nullptr;
  }
}

Status NPUDelegate::Init() {
  npu_manager_ = new (std::nothrow) NPUManager(frequency_);
  if (npu_manager_ == nullptr) {
    MS_LOG(ERROR) << "New npu manager failed.";
    return mindspore::kLiteNullptr;
  }
  if (!npu_manager_->IsSupportNPU()) {
    MS_LOG(DEBUG) << "Checking that npu is unsupported.";
    free(npu_manager_);
    npu_manager_ = nullptr;
    return mindspore::kLiteNotSupport;
  }
  pass_manager_ = new (std::nothrow) NPUPassManager();
  if (pass_manager_ == nullptr) {
    free(npu_manager_);
    npu_manager_ = nullptr;
    MS_LOG(ERROR) << "New npu pass manager failed.";
    return mindspore::kLiteNullptr;
  }
  auto transform_pass = new (std::nothrow) NPUTransformPass();
  pass_manager_->AddPass(transform_pass);
  auto insert_transform_pass = new (std::nothrow) NPUInsertTransformPass();
  pass_manager_->AddPass(insert_transform_pass);
  auto fusion_pass = new (std::nothrow) NPUFusionPass();
  pass_manager_->AddPass(fusion_pass);
  auto infer_format_pass = new (std::nothrow) NPUInferFormatPass();
  pass_manager_->AddPass(infer_format_pass);
  auto trans_addition_pass = new (std::nothrow) NPUTransAdditionPass();
  pass_manager_->AddPass(trans_addition_pass);

  op_func_lists_.clear();
  op_func_lists_ = {
    {schema::PrimitiveType_Activation, GetNPUOp<ActivationNPUOp>},
    {schema::PrimitiveType_ArgMaxFusion, GetNPUOp<ArgmaxNPUOp>},
    {schema::PrimitiveType_MulFusion, GetNPUOp<ArithmeticNPUOp>},
    {schema::PrimitiveType_AddFusion, GetNPUOp<ArithmeticNPUOp>},
    {schema::PrimitiveType_SubFusion, GetNPUOp<ArithmeticNPUOp>},
    {schema::PrimitiveType_DivFusion, GetNPUOp<ArithmeticNPUOp>},
    {schema::PrimitiveType_FloorMod, GetNPUOp<ArithmeticNPUOp>},
    {schema::PrimitiveType_FloorDiv, GetNPUOp<ArithmeticNPUOp>},
    {schema::PrimitiveType_LogicalAnd, GetNPUOp<ArithmeticNPUOp>},
    {schema::PrimitiveType_LogicalOr, GetNPUOp<ArithmeticNPUOp>},
    {schema::PrimitiveType_Maximum, GetNPUOp<ArithmeticNPUOp>},
    {schema::PrimitiveType_Minimum, GetNPUOp<ArithmeticNPUOp>},
    {schema::PrimitiveType_NotEqual, GetNPUOp<ArithmeticNPUOp>},
    {schema::PrimitiveType_Equal, GetNPUOp<ArithmeticNPUOp>},
    {schema::PrimitiveType_Less, GetNPUOp<ArithmeticNPUOp>},
    {schema::PrimitiveType_LessEqual, GetNPUOp<ArithmeticNPUOp>},
    {schema::PrimitiveType_Greater, GetNPUOp<ArithmeticNPUOp>},
    {schema::PrimitiveType_GreaterEqual, GetNPUOp<ArithmeticNPUOp>},
    {schema::PrimitiveType_Ceil, GetNPUOp<ArithmeticSelfNPUOp>},
    {schema::PrimitiveType_Cos, GetNPUOp<ArithmeticSelfNPUOp>},
    {schema::PrimitiveType_Floor, GetNPUOp<ArithmeticSelfNPUOp>},
    {schema::PrimitiveType_Log, GetNPUOp<ArithmeticSelfNPUOp>},
    {schema::PrimitiveType_LogicalNot, GetNPUOp<ArithmeticSelfNPUOp>},
    {schema::PrimitiveType_Neg, GetNPUOp<ArithmeticSelfNPUOp>},
    {schema::PrimitiveType_Reciprocal, GetNPUOp<ArithmeticSelfNPUOp>},
    {schema::PrimitiveType_Round, GetNPUOp<ArithmeticSelfNPUOp>},
    {schema::PrimitiveType_Rsqrt, GetNPUOp<ArithmeticSelfNPUOp>},
    {schema::PrimitiveType_Sin, GetNPUOp<ArithmeticSelfNPUOp>},
    {schema::PrimitiveType_Sqrt, GetNPUOp<ArithmeticSelfNPUOp>},
    {schema::PrimitiveType_Square, GetNPUOp<ArithmeticSelfNPUOp>},
    {schema::PrimitiveType_ExpFusion, GetNPUOp<ArithmeticSelfNPUOp>},
    {schema::PrimitiveType_AvgPoolFusion, GetNPUOp<AvgPoolingNPUOp>},
    {schema::PrimitiveType_MaxPoolFusion, GetNPUOp<MaxPoolingNPUOp>},
    {schema::PrimitiveType_FusedBatchNorm, GetNPUOp<BatchnormNPUOp>},
    {schema::PrimitiveType_Cast, GetNPUOp<CastNPUOp>},
    {schema::PrimitiveType_Concat, GetNPUOp<ConcatNPUOp>},
    {schema::PrimitiveType_Conv2dTransposeFusion, GetNPUOp<DeconvolutionNPUOp>},
    {schema::PrimitiveType_CropAndResize, GetNPUOp<CropAndResizeNPUOp>},
    {schema::PrimitiveType_Eltwise, GetNPUOp<EltwiseNPUOp>},
    {schema::PrimitiveType_ExpandDims, GetNPUOp<ExpandDimsNPUOp>},
    {schema::PrimitiveType_FullConnection, GetNPUOp<FullconnectionNPUOp>},
    {schema::PrimitiveType_Gather, GetNPUOp<GatherNPUOp>},
    {schema::PrimitiveType_InstanceNorm, GetNPUOp<InstanceNormNPUOp>},
    {schema::PrimitiveType_MatMul, GetNPUOp<MatMulNPUOp>},
    {schema::PrimitiveType_PadFusion, GetNPUOp<PadNPUOp>},
    {schema::PrimitiveType_ReduceFusion, GetNPUOp<ReduceNPUOp>},
    {schema::PrimitiveType_Reshape, GetNPUOp<ReshapeNPUOp>},
    {schema::PrimitiveType_Resize, GetNPUOp<ResizeNPUOp>},
    {schema::PrimitiveType_ScaleFusion, GetNPUOp<ScaleNPUOp>},
    {schema::PrimitiveType_SliceFusion, GetNPUOp<SliceNPUOp>},
    {schema::PrimitiveType_Softmax, GetNPUOp<SoftmaxNPUOp>},
    {schema::PrimitiveType_Split, GetNPUOp<SplitNPUOp>},
    {schema::PrimitiveType_Squeeze, GetNPUOp<SqueezeNPUOp>},
    {schema::PrimitiveType_StridedSlice, GetNPUOp<StridedSliceNPUOp>},
    {schema::PrimitiveType_TileFusion, GetNPUOp<TileNPUOp>},
    {schema::PrimitiveType_Transpose, GetNPUOp<TransposeNPUOp>},
    {schema::PrimitiveType_Unsqueeze, GetNPUOp<UnsqueezeNPUOp>},
  };
  return mindspore::kSuccess;
}

std::vector<KernelIter> NPUDelegate::FindLinkedFrontKernelIters(DelegateModel *model, KernelIter it) {
  std::vector<KernelIter> in_iters;
  std::vector<mindspore::MSTensor> in_tensors = (*it)->inputs();
  for (KernelIter iter = model->BeginKernelIterator(); iter != model->EndKernelIterator() /*it + 1*/; iter++) {
    std::vector<mindspore::MSTensor> out_tensors = (*iter)->outputs();
    for (auto out_tensor : out_tensors) {
      if (std::find(in_tensors.begin(), in_tensors.end(), out_tensor) != in_tensors.end()) {
        in_iters.push_back(iter);
        break;
      }
    }
  }

  return in_iters;
}

std::vector<KernelIter> NPUDelegate::FindLinkedBackKernelIters(DelegateModel *model, KernelIter it) {
  std::vector<KernelIter> out_iters;
  std::vector<mindspore::MSTensor> out_tensors = (*it)->outputs();
  for (KernelIter iter = model->BeginKernelIterator() /*it + 1*/; iter != model->EndKernelIterator(); iter++) {
    std::vector<mindspore::MSTensor> in_tensors = (*iter)->inputs();
    for (auto in_tensor : in_tensors) {
      if (std::find(out_tensors.begin(), out_tensors.end(), in_tensor) != out_tensors.end()) {
        out_iters.push_back(iter);
        break;
      }
    }
  }

  return out_iters;
}

KernelIter NPUDelegate::FindSubgraphKernels(int recursive_num, DelegateModel *model, KernelIter it,
                                            std::map<KernelIter, KernelIter> &iters_map, std::vector<NPUOp *> &npu_ops,
                                            std::vector<KernelIter> &linked_kernel_iters) {
  KernelIter end_iter = it;
  KernelIter linked_next_iter = ++it;
  for (; it != model->EndKernelIterator(); it++) {
    auto front_linked_iters = FindLinkedFrontKernelIters(model, it);
    if (front_linked_iters.size() > 1 && recursive_num != 1) {
      end_iter = it - 1;
      break;
    }

    auto back_linked_iters = FindLinkedBackKernelIters(model, it);
    if (back_linked_iters.size() > 1) {
      end_iter = FindSubgraphKernels(1, model, it, iters_map, npu_ops, back_linked_iters);
      break;
    } else {
      kernel::Kernel *kernel = *it;
      auto npu_op = GetOP(kernel, model->GetPrimitive(kernel));
      if (npu_op != nullptr) {
        npu_ops.push_back(npu_op);
        end_iter = it;
      } else {
        break;
      }
    }
  }

  auto iter = std::find(linked_kernel_iters.begin(), linked_kernel_iters.end(), linked_next_iter);
  linked_kernel_iters.erase(iter);
  for (auto next_iter : linked_kernel_iters) {
    if (next_iter <= end_iter + 1) {
      continue;
    }
    KernelIter iter1 = next_iter;
    KernelIter iter2 = next_iter;
    for (; next_iter != model->EndKernelIterator(); next_iter++) {
      auto front_linked_iters = FindLinkedFrontKernelIters(model, next_iter);
      if (front_linked_iters.size() > 1) {
        iter2 = --next_iter;
        break;
      }
      kernel::Kernel *kernel = *next_iter;
      auto npu_op = GetOP(kernel, model->GetPrimitive(kernel));
      if (npu_op != nullptr) {
        auto back_linked_iters = FindLinkedBackKernelIters(model, next_iter);
        if (back_linked_iters.size() > 1) {
          iter2 = FindSubgraphKernels(++recursive_num, model, next_iter, iters_map, npu_ops, back_linked_iters);
          break;
        } else {
          npu_ops.push_back(npu_op);
          iter2 = next_iter;
        }
      } else {
        iter2 = --next_iter;
        break;
      }
    }
    if (iter1 <= iter2) {
      iters_map[iter1] = iter2;
    }
  }

  return end_iter;
}

Status NPUDelegate::Build(DelegateModel *model) {
  KernelIter from, end;
  std::vector<NPUOp *> npu_ops;
  std::map<KernelIter, KernelIter> kernel_iter_map;
  int graph_index = 0;
  for (KernelIter iter = model->BeginKernelIterator(); iter != model->EndKernelIterator(); iter++) {
    kernel::Kernel *kernel = *iter;
    auto npu_op = GetOP(kernel, model->GetPrimitive(kernel));
    if (npu_op != nullptr) {
      // If npu_op does not equal nullptr, this kernel can be supported by delegate
      if (npu_ops.size() == 0) {
        from = iter;
      }

      auto linked_kernel_iters = FindLinkedBackKernelIters(model, iter);
      if (linked_kernel_iters.size() > 1) {
        int recursive_count = 1;
        end = FindSubgraphKernels(recursive_count, model, iter, kernel_iter_map, npu_ops, linked_kernel_iters);
        iter = end;
      } else {
        end = iter;
      }
      npu_ops.push_back(npu_op);
    } else {
      if (npu_ops.size() > 0) {
        // It should be guaranteed that the npu graph output format is NHWC. Thus, if the last NPU op is a Nhwc2Nchw
        // transpose op, it will be removed and left to CPU.
        auto last_op = npu_ops.back();
        if (NPUPassUtils::IsNhwc2Nchw(last_op)) {
          npu_ops.pop_back();
          delete last_op;
          last_op = nullptr;
          end -= 1;
        }
      }
      if (npu_ops.size() > 0) {
        auto npu_graph_kernel = CreateNPUGraph(npu_ops, model, kernel_iter_map);
        if (npu_graph_kernel == nullptr) {
          MS_LOG(ERROR) << "Create NPU Graph failed.";
          return mindspore::kLiteNullptr;
        }

        for (auto riter = kernel_iter_map.rbegin(); riter != kernel_iter_map.rend(); ++riter) {
          iter = model->Replace(riter->first, riter->second + 1, nullptr);
        }
        kernel_iter_map.clear();
        npu_graph_kernel->set_name("NpuGraph" + std::to_string(graph_index++));
        iter = model->Replace(from, end + 1, npu_graph_kernel);
        from = iter;
        end = iter;
        npu_ops.clear();
      }
    }
  }
  if (npu_ops.size() > 0) {
    std::map<KernelIter, KernelIter> tail_iter_map;
    tail_iter_map[from] = end;
    auto npu_graph_kernel = CreateNPUGraph(npu_ops, model, tail_iter_map);
    if (npu_graph_kernel == nullptr) {
      MS_LOG(ERROR) << "Create NPU Graph failed.";
      return mindspore::kLiteNullptr;
    }
    npu_graph_kernel->set_name("NpuGraph" + std::to_string(graph_index++));
    model->Replace(from, end + 1, npu_graph_kernel);
    npu_ops.clear();
  }
  auto ret = npu_manager_->LoadOMModel();
  if (ret != RET_OK) {
    MS_LOG(ERROR) << "NPU client load model failed.";
    return mindspore::kLiteError;
  }
  return mindspore::kSuccess;
}

NPUOp *NPUDelegate::GetOP(kernel::Kernel *kernel, const schema::Primitive *primitive) {
  if (primitive == nullptr) {
    MS_LOG(ERROR) << "primitive is NULL!";
    return nullptr;
  }
  if (kernel == nullptr) {
    MS_LOG(ERROR) << "kernel is NULL!";
    return nullptr;
  }
  auto name = kernel->name();
  NPUOp *npu_op = nullptr;
  auto node_type = primitive->value_type();
  if (node_type == schema::PrimitiveType_Conv2DFusion) {
    npu_op = GetNPUConvOp(primitive, kernel->inputs(), kernel->outputs(), name);
  } else {
    if (op_func_lists_.find(node_type) != op_func_lists_.end()) {
      npu_op = op_func_lists_[node_type](primitive, kernel->inputs(), kernel->outputs(), name);
    } else {
      MS_LOG(DEBUG) << "Unsupported op type for NPU.";
      return nullptr;
    }
  }

  for (int i = 0; i < kernel->inputs().size(); i++) {
    mindspore::MSTensor tensor = kernel->inputs()[i];
    if (tensor.DataType() == DataType::kNumberTypeFloat16 && tensor.Data() == nullptr) {
      tensor.SetDataType(DataType::kNumberTypeFloat32);
    }
  }
  for (int i = 0; i < kernel->outputs().size(); i++) {
    mindspore::MSTensor tensor = kernel->outputs()[i];
    if (tensor.DataType() == DataType::kNumberTypeFloat16) {
      tensor.SetDataType(DataType::kNumberTypeFloat32);
    }
  }

  if (npu_op != nullptr) {
    MS_LOG(DEBUG) << "kernel: [" << kernel->name().c_str() << "] op success. "
                  << "op_type: " << lite::PrimitiveCurVersionTypeName(kernel->type()) << ", "
                  << "arch: " << kKirinNPU;
  }
  return npu_op;
}

std::vector<mindspore::MSTensor> GraphOutTensors(const std::vector<NPUOp *> &ops, DelegateModel *model,
                                                 std::map<KernelIter, KernelIter> &kernel_iter_map) {
  auto out_tensors = lite::GetGraphOutTensors(ops);
  std::vector<mindspore::MSTensor> all_out_tensors;
  for (auto op : ops) {
    for (auto out_tensor : op->outputs()) {
      if (find(out_tensors.begin(), out_tensors.end(), out_tensor) == out_tensors.end()) {
        all_out_tensors.push_back(out_tensor);
      }
    }
  }

  auto in_subgraph_range = [&](KernelIter itr) -> bool {
    for (auto map_it : kernel_iter_map) {
      KernelIter start_it = map_it.first;
      KernelIter end_it = map_it.second;
      if (itr >= start_it && itr <= end_it) {
        return true;
      }
    }
    return false;
  };

  for (KernelIter iter = model->BeginKernelIterator(); iter != model->EndKernelIterator(); iter++) {
    if (in_subgraph_range(iter)) {
      continue;
    }
    // The input of other kernels is the output of the current subgraph kernel.
    for (auto in_tensor : (*iter)->inputs()) {
      if (find(all_out_tensors.begin(), all_out_tensors.end(), in_tensor) != all_out_tensors.end() &&
          find(out_tensors.begin(), out_tensors.end(), in_tensor) == out_tensors.end()) {
        out_tensors.push_back(in_tensor);
      }
    }
  }
  return out_tensors;
}

kernel::Kernel *NPUDelegate::CreateNPUGraph(const std::vector<NPUOp *> &ops, DelegateModel *model,
                                            std::map<KernelIter, KernelIter> &kernel_iter_map) {
  auto in_tensors = lite::GetGraphInTensors(ops);
  auto out_tensors = GraphOutTensors(ops, model, kernel_iter_map);
  auto graph_kernel = new (std::nothrow) NPUGraph(ops, npu_manager_, in_tensors, out_tensors);
  if (graph_kernel == nullptr) {
    MS_LOG(DEBUG) << "New NPU Graph failed.";
    return nullptr;
  }
  // 1. For every op, find pre and next ops
  auto ret = graph_kernel->FindPreNextOps();
  if (ret != RET_OK) {
    MS_LOG(DEBUG) << "NPU Graph find input and output ops for every op failed.";
    return nullptr;
  }
  // 2. Pass
  ret = pass_manager_->RunPass(graph_kernel);
  if (ret != RET_OK) {
    MS_LOG(DEBUG) << "NPU Graph run pass failed. This function mainly solves the problem that the format is "
                     "inconsistent and requires interpolation transpose operators.";
    return nullptr;
  }
  // 3. NPUGraph init, create subgraph_kernel and transpose_kernel
  ret = graph_kernel->Init();
  if (ret != RET_OK) {
    MS_LOG(DEBUG) << "NPU subgraph Init failed.";
    return nullptr;
  }
  return graph_kernel;
}
}  // namespace mindspore
