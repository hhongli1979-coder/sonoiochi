/**
 * Copyright 2023 Huawei Technologies Co., Ltd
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

#include "src/extendrt/kernel_libs/cpu_native/cpu_native_backend.h"
#include <string>
#include "src/extendrt/utils/func_graph_utils.h"
#include "src/common/log_adapter.h"
#include "utils/ms_context.h"
#include "extendrt/mock/lite_runtime/converters.h"
#include "litert/kernel_exec_util.h"
#include "src/common/draw/drawer.h"
#include "src/litert/pass/format_pass/format_pass.h"
#include "src/litert/pass/format_pass/pass_utils.h"
#include "nnacl/format_transpose_parameter.h"
#include "src/extendrt/kernel_libs/cpu_native/nnacl/nnacl_base_kernel.h"
#include "src/litert/kernel_registry.h"

namespace mindspore::lite {
int CPUNativeBackend::Init() {
  inner_context_ = ContextUtils::Convert(context_.get());
  if (inner_context_ == nullptr || inner_context_->Init() != RET_OK) {
    MS_LOG(ERROR) << "DefaultGraphCompiler::Compile init inner context failed";
    return RET_NULL_PTR;
  }
  builder_ = std::make_shared<CompileResultBuilder>(compile_option_);
  kernel_selector_ = kernel::CreateKernelSelector(compile_option_);
  return RET_OK;
}

void CPUNativeBackend::ReplaceNodes(const std::shared_ptr<FuncGraph> &graph) {
  auto nodes = TopoSort(graph->get_return());
  for (auto &node : nodes) {
    if (!utils::isa<CNodePtr>(node)) {
      continue;
    }
    auto device = FuncGraphUtils::GetBackendTagFromCNode(node);
    if (device == kDeviceUnDefined) {
      FuncGraphUtils::SetBackendTagToCNode(node, kCPUDevice);
    }
  }
}

kernel::SubGraphKernel *CPUNativeBackend::SelectKernel(const CompileResultPtr &node_list) {
  std::vector<InferKernel *> kernels;
  for (const auto &node : node_list->GetNodes()) {
    MSLITE_CHECK_PTR_RETURN(node, nullptr);
    auto kernel_exec =
      kernel_selector_->CreateKernel({node->GetType(), node->GetKernelAttr(), compile_option_->graph_format,
                                      compile_option_->backend, node->GetBaseOperator(), node->GetCNode()},
                                     node->GetInputs(), node->GetOutputs(), inner_context_.get());
    if (kernel_exec == nullptr) {
      MS_LOG(ERROR) << "Create kernel exec for node: " << node->GetName() << " failed.";
      for (auto &kernel : kernels) {
        delete kernel;
      }
      return nullptr;
    }
    kernel_exec->set_name(node->GetName());
    kernels.emplace_back(kernel_exec);
  }
  kernel::KernelExecUtil::FindAllInoutKernels(kernels);
  auto sub_graph = kernel::KernelExecUtil::CreateSubGraphKernel(
    kernels, &node_list->GetInputs(), &node_list->GetOutputs(), kernel::kCpuFP32SubGraph, *inner_context_, 0);
  if (sub_graph == nullptr) {
    MS_LOG(ERROR) << "Create sub_graph failed.";
    return nullptr;
  }
  sub_graph->set_tensors(node_list->GetTensors());
  return sub_graph;
}

namespace {
kernel::KernelExec *CreateFormatTransFunc(InferTensor *input, InferTensor *output,
                                          const pass::TransInfoPair &trans_info, const std::string &name,
                                          const InferContext *ctx, const kernel::KernelKey &desc) {
  auto param = reinterpret_cast<FormatTransposeParameter *>(malloc(sizeof(FormatTransposeParameter)));
  if (param == nullptr) {
    MS_LOG(ERROR) << "Malloc FormatTransposeParameter failed.";
    return nullptr;
  }
  (void)memset(param, 0, sizeof(FormatTransposeParameter));
  param->op_parameter_.type_ = static_cast<int>(schema::PrimitiveType_FormatTranspose);
  param->src_format_ = static_cast<FormatC>((trans_info.src_format_));
  param->dst_format_ = static_cast<FormatC>((trans_info.dst_format_));
  kernel::KernelKey format_transpose_key = desc;
  format_transpose_key.type = schema::PrimitiveType_FormatTranspose;
  format_transpose_key.format = NHWC;
  format_transpose_key.data_type = input->data_type();

  auto lite_kernel = KernelRegistry::GetInstance()->GetLiteKernel({input}, {output}, ctx, &format_transpose_key,
                                                                  reinterpret_cast<OpParameter *>(param));
  if (lite_kernel == nullptr) {
    MS_LOG(ERROR) << "Create format-transpose lite-kernel failed.";
    free(param);
    return nullptr;
  }
  auto base_kernel = new (std::nothrow) kernel::NNACLBaseKernel(std::shared_ptr<kernel::LiteKernel>(lite_kernel));
  if (base_kernel == nullptr) {
    MS_LOG(ERROR) << "Create format-transpose base-kernel failed.";
    return nullptr;
  }
  auto *kernel_exec = new (std::nothrow) kernel::ExtendRTKernelExec(std::shared_ptr<kernel::MSKernel>(base_kernel));
  if (kernel_exec == nullptr) {
    MS_LOG(ERROR) << "Create format-transpose kernel-exec failed.";
    return nullptr;
  }
  kernel_exec->set_desc(format_transpose_key);
  kernel_exec->set_context(ctx);
  kernel_exec->set_name(name);
  return kernel_exec;
}
}  // namespace

InferKernel *CPUNativeBackend::Compile(const GraphSegmentPtr &segment, const std::vector<AnfNodePtr> &inputs,
                                       const std::vector<AnfNodePtr> &outputs) {
  auto compile_result = builder_->Build(segment, inputs, outputs);
  if (compile_result == nullptr) {
    MS_LOG(ERROR) << "Create node list failed.";
    return nullptr;
  }
  DrawDot(compile_result.get(), "cpu_native_format_compile_result");
  (void)GraphFallBackInferShape(compile_result, compile_option_->graph_format, inner_context_.get());
  DrawDot(compile_result.get(), "cpu_native_fallback_infershape");
  auto subgraph_kernel = SelectKernel(compile_result);
  if (subgraph_kernel == nullptr) {
    MS_LOG(ERROR) << "Create subgraph_kernel failed.";
    return nullptr;
  }
  DrawDot(compile_result.get(), "cpu_native_select_kernel");
  std::vector<kernel::KernelExec *> subkernels = {subgraph_kernel};
  auto ret = pass::DoFormatPass(&subkernels, &subgraph_kernel->mutable_tensors(), compile_option_->graph_format,
                                CreateFormatTransFunc);
  if (ret != RET_OK) {
    MS_LOG(INFO) << "Run Optimize transpose pass failed.";
    delete subgraph_kernel;
    return nullptr;
  }
  DrawDot(subgraph_kernel, "cpu_native_format_optimize");
  return subgraph_kernel;
}
}  // namespace mindspore::lite
