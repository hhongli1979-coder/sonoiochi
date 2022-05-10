/**
 * Copyright 2022 Huawei Technologies Co., Ltd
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

#include "src/delegate/coreml/coreml_delegate.h"
#include "include/errorcode.h"
#include "src/common/prim_util.h"
#include "src/delegate/coreml/op/coreml_op.h"
#include "src/delegate/coreml/op/activation_coreml.h"
#include "src/delegate/coreml/op/transpose_coreml.h"
#include "src/delegate/coreml/coreml_graph.h"
#include "src/delegate/delegate_utils.h"

using mindspore::lite::RET_ERROR;
using mindspore::lite::RET_OK;

namespace mindspore {
bool CoreMLDelegate::IsSupportCoreML() {
  if (@available(iOS 11, *)) {
    return true;
  }
  return false;
}

Status CoreMLDelegate::Init() {
  if (!IsSupportCoreML()) {
    return mindspore::kLiteNotSupport;
  }
  op_func_lists_.clear();
  op_func_lists_ = {
    {schema::PrimitiveType_Activation, GetCoreMLOp<ActivationCoreMLOp>},
    {schema::PrimitiveType_Transpose, GetCoreMLOp<TransposeCoreMLOp>},
  };
  return mindspore::kSuccess;
}

Status CoreMLDelegate::Build(DelegateModel<schema::Primitive> *model) {
  KernelIter from, end;
  std::vector<CoreMLOp *> coreml_ops;
  for (KernelIter iter = model->BeginKernelIterator(); iter != model->EndKernelIterator(); iter++) {
    kernel::Kernel *kernel = *iter;
    auto coreml_op = GetOP(kernel, model->GetPrimitive(kernel));
    std::cout << "kernel : " << kernel->name();
    if (coreml_op != nullptr) {
      std::cout << "got!" << std::endl;
      // If coreml_op does not equal nullptr, this kernel can be supported by delegate
      if (coreml_ops.size() == 0) {
        from = iter;
      }
      coreml_ops.push_back(coreml_op);
      end = iter;
    } else {
      std::cout << "is null!" << std::endl;
      if (!coreml_ops.empty()) {
        auto coreml_graph_kernel = CreateCoreMLGraph(coreml_ops, model, from, end);
        if (coreml_graph_kernel == nullptr) {
          MS_LOG(ERROR) << "Create CoreML Graph failed.";
          return mindspore::kLiteNullptr;
        }
        iter = model->Replace(from, end + 1, coreml_graph_kernel);
        coreml_ops.clear();
      }
    }
  }
  if (!coreml_ops.empty()) {
    auto coreml_graph_kernel = CreateCoreMLGraph(coreml_ops, model, from, end);
    if (coreml_graph_kernel == nullptr) {
      MS_LOG(ERROR) << "Create CoreML Graph failed.";
      return mindspore::kLiteNullptr;
    }
    model->Replace(from, end + 1, coreml_graph_kernel);
    coreml_ops.clear();
  }
  std::cout << "coreml graph build success!" << std::endl;
  return mindspore::kSuccess;
}

CoreMLOp *CoreMLDelegate::GetOP(kernel::Kernel *kernel, const schema::Primitive *primitive) {
  if (primitive == nullptr) {
    MS_LOG(ERROR) << "primitive is NULL!";
    return nullptr;
  }
  if (kernel == nullptr) {
    MS_LOG(ERROR) << "kernel is NULL!";
    return nullptr;
  }
  auto name = kernel->name();
  CoreMLOp *coreml_op = nullptr;
  auto node_type = primitive->value_type();
  if (op_func_lists_.find(node_type) != op_func_lists_.end()) {
    coreml_op = op_func_lists_[node_type](primitive, kernel->inputs(), kernel->outputs(), name);
  } else {
    MS_LOG(DEBUG) << "Unsupported op type for CoreML.";
    return nullptr;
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

  if (coreml_op != nullptr) {
    MS_LOG(DEBUG) << "kernel: [" << kernel->name().c_str() << "] op success. "
                  << "op_type: " << lite::PrimitiveCurVersionTypeName(kernel->type());
  }
  return coreml_op;
}

kernel::Kernel *CoreMLDelegate::CreateCoreMLGraph(const std::vector<CoreMLOp *> &ops,
                                                  DelegateModel<schema::Primitive> *model, KernelIter from,
                                                  KernelIter end) {
  auto in_tensors = lite::GetGraphInTensors(ops, nullptr);
  auto out_tensors = lite::GraphOutTensors<CoreMLOp>(ops, model, from, end);
  auto graph_kernel = new (std::nothrow) CoreMLGraph(ops, in_tensors, out_tensors);
  if (graph_kernel == nullptr) {
    MS_LOG(DEBUG) << "New CoreML Graph failed.";
    return nullptr;
  }
  graph_kernel->set_name("CoreMLGraph" + std::to_string(graph_index_++));

  // 1. For every op, find pre and next ops
  lite::FindPreNextOps<CoreMLOp>(ops);

  // 2. CoreMLGraph init, build and compile the MLModel
  auto ret = graph_kernel->Init();
  if (ret != RET_OK) {
    MS_LOG(DEBUG) << "CoreML subgraph Init failed.";
    return nullptr;
  }
  return graph_kernel;
}
}  // namespace mindspore
