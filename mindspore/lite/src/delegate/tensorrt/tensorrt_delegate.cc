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

#include "src/delegate/tensorrt/tensorrt_delegate.h"
#include "src/delegate/delegate_utils.h"
#include "src/delegate/tensorrt/op/tensorrt_activation.h"
#include "src/delegate/tensorrt/op/tensorrt_shape.h"
#include "src/delegate/tensorrt/op/tensorrt_gather.h"
#include "src/delegate/tensorrt/op/tensorrt_shuffle.h"
#include "src/delegate/tensorrt/op/tensorrt_concate.h"
#include "src/delegate/tensorrt/op/tensorrt_convolution.h"

namespace mindspore::lite {
int TensorRTDelegate::Init() {
  // TODO do what?
  return RET_OK;
}

int TensorRTDelegate::Build(DelegateModel *model) {
  KernelIter from, end;
  std::vector<TensorRTOp *> tensorrt_ops;
  int graph_index = 0;
  for (KernelIter iter = model->BeginKernelIterator(); iter != model->EndKernelIterator(); iter++) {
    kernel::Kernel *kernel = *iter;
    if (tensorrt_ops.size() == 0 && !IsValidInputOp(kernel)) {
      MS_LOG(WARNING) << "this kernel can't be the input of TensorRT network: " << kernel->name();
      continue;
    }
    auto tensorrt_op = FindTensorRTOp(kernel, model->GetPrimitive(kernel));

    if (tensorrt_op != nullptr) {
      // If tensorrt_ops does not equal nullptr, this kernel can be supported by delegate
      if (tensorrt_ops.size() == 0) {
        from = iter;
      }
      tensorrt_ops.push_back(tensorrt_op);
      end = iter;
    } else {
      // TODO:抽象函数 65-72
      if (tensorrt_ops.size() > 0) {
        auto tensorrt_subgraph = CreateTensorRTGraph(tensorrt_ops, model, from, end);
        if (tensorrt_subgraph == nullptr) {
          MS_LOG(ERROR) << "Create TensorRT Graph failed.";
          return RET_ERROR;
        }
        tensorrt_subgraph->set_name("TensorRtGraph" + std::to_string(graph_index++));
        iter = model->Replace(from, end + 1, tensorrt_subgraph);
        tensorrt_ops.clear();
      }
    }
  }
  if (tensorrt_ops.size() > 0) {
    auto tensorrt_subgraph = CreateTensorRTGraph(tensorrt_ops, model, from, end);
    if (tensorrt_subgraph == nullptr) {
      MS_LOG(DEBUG) << "Create TensorRT Graph failed.";
      return RET_ERROR;
    }
    tensorrt_subgraph->set_name("TensorRtGraph" + std::to_string(graph_index++));
    model->Replace(from, end + 1, tensorrt_subgraph);
    tensorrt_ops.clear();
  }
  return RET_OK;
}

bool TensorRTDelegate::IsValidInputOp(kernel::Kernel *kernel) {
  for (tensor::MSTensor *one_input : kernel->inputs()) {
    for (int one_input_shape : one_input->shape()) {
      if (one_input_shape <= 0) {
        return false;
      }
    }
  }
  return true;
}

TensorRTOp *TensorRTDelegate::FindTensorRTOp(kernel::Kernel *kernel, const schema::Primitive *primitive) {
  // TODO just new a TensorRTOP, set actual value after addxxxlayer
  auto in_tensors = kernel->inputs();
  auto out_tensors = kernel->outputs();
  auto name = kernel->name();
  TensorRTOp *tensorRT_op = nullptr;
  auto node_type = primitive->value_type();
  std::cout << "Get FindTensorRTOp node_type:" << node_type << ", name: " << name << std::endl;
  switch (node_type) {
    // TODO more shcema
    case schema::PrimitiveType_Activation:
      tensorRT_op = GetTensorRTOp<ActivationTensorRTOp>(primitive, in_tensors, out_tensors, name);
      break;
    case schema::PrimitiveType_Shape:
      tensorRT_op = GetTensorRTOp<ShapeTensorRTOp>(primitive, in_tensors, out_tensors, name);
      break;
    case schema::PrimitiveType_Gather:
      tensorRT_op = GetTensorRTOp<GatherTensorRTOp>(primitive, in_tensors, out_tensors, name);
      break;
    case schema::PrimitiveType_Concat:
      tensorRT_op = GetTensorRTOp<ConcateTensorRTOp>(primitive, in_tensors, out_tensors, name);
      break;
    case schema::PrimitiveType_Conv2DFusion:
      tensorRT_op = GetTensorRTOp<ConvolutionTensorRTOp>(primitive, in_tensors, out_tensors, name);
      break;
    case schema::PrimitiveType_Unsqueeze:
      // case schema::PrimitiveType_Squeeze:
      // case schema::PrimitiveType_Transpose:
      tensorRT_op = GetTensorRTOp<ShuffleTensorRTOp>(primitive, in_tensors, out_tensors, name);
      break;
    // case schema::PrimitiveType_ConstantOfShape:
    //   tensorRT_op = GetTensorRTOp<ConstantTensorRTOp>(primitive, in_tensors, out_tensors, name);
    //   break;
    default:
      MS_LOG(WARNING) << "Unsupported op type for TensorRT. kernel->name:" << kernel->name()
                      << schema::EnumNamePrimitiveType(primitive->value_type());
      return nullptr;
  }
  std::cout << "Get TensorRT Kernel " << kernel->name() << ":\t " << kernel << std::endl;
  return tensorRT_op;
}

TensorRTSubGraph *TensorRTDelegate::CreateTensorRTGraph(const std::vector<TensorRTOp *> &ops, DelegateModel *model,
                                                        KernelIter from, KernelIter end) {
  auto in_tensors = GraphInTensors<TensorRTOp>(ops, model, from, end);
  auto out_tensors = GraphOutTensors<TensorRTOp>(ops, model, from, end);
  auto *tensorrt_graph = new (std::nothrow) TensorRTSubGraph(ops, in_tensors, out_tensors);
  if (tensorrt_graph == nullptr) {
    MS_LOG(ERROR) << "new tensorrt_graph failed.";
    return nullptr;
  }
  // 1. For every op, find pre and next ops
  FindPreNextOps<TensorRTOp>(ops);

  auto ret = tensorrt_graph->Init();
  if (ret != RET_OK) {
    MS_LOG(ERROR) << "TensorRTGraph init failed.";
    return nullptr;
  }

  ret = tensorrt_graph->BuildTensorRTGraph();
  if (ret != RET_OK) {
    MS_LOG(ERROR) << "TensorRTGraph build failed.";
    return nullptr;
  }

  return tensorrt_graph;
}
}  // namespace mindspore::lite
