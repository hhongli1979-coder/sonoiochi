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

#include <fstream>
#include "tools/converter/quantizer/quant_param_holder.h"
#include "tools/optimizer/common/gllo_utils.h"
#include "src/common/ops/anf_utils.h"
#include "src/common/primitive_t_utils.h"
#include "tools/common/graph_util.h"
#include "nnacl/matmul_parameter.h"
#include "offline_packing_optimizer.h"
#include "src/common/ops/populate/populate_register.h"
#include "src/litert/kernel/cpu/int8/matmul_dynamic_base_int8.h"
#include "src/common/file_utils.h"

using mindspore::kernel::MatmulDynamicBaseInt8CPUKernel;

namespace mindspore::lite {
namespace {
constexpr const int kPrimIndex = 0;
const std::string kAndroidArmCpuBackendOption = "ANDROID_ARM_CPU";
}  // namespace

mindspore::lite::InnerContext *InitInnerContextForAndroidArmCpu() {
  auto inner_context = new lite::InnerContext();
  return inner_context;
}

void SaveLiteKernelData(kernel::LiteKernel *lite_kernel) {
  if (lite_kernel->type() == schema::PrimitiveType_MatMulFusion) {
    auto matmul_kernel = dynamic_cast<kernel::MatmulDynamicBaseInt8CPUKernel *>(lite_kernel);
    if (matmul_kernel != nullptr) {
      auto kernel_name = matmul_kernel->name();
      std::replace(kernel_name.begin(), kernel_name.end(), '/', '_');
      std::ofstream out_file_param;
      out_file_param.open("./" + kernel_name + "_param.txt", std::ios::out);
      if (!out_file_param.good() || !out_file_param.is_open()) {
        return;
      }
      out_file_param << "col_tile: " << matmul_kernel->col_tile_ << "\n"
                     << "deep_tile: " << matmul_kernel->deep_tile_ << "\n"
                     << "col_align: " << matmul_kernel->param_->col_align_ << "\n"
                     << "deep_align: " << matmul_kernel->param_->deep_align_ << "\n"
                     << "batch: " << matmul_kernel->param_->batch << "\n";

      WriteToBin("./" + kernel_name + "_weight_sum.bin", (void *)matmul_kernel->weight_sums_,
                 matmul_kernel->param_->batch * matmul_kernel->param_->col_align_ * sizeof(int));
      WriteToBin("./" + kernel_name + "_pack.bin", (void *)matmul_kernel->pack_b_ptr_,
                 matmul_kernel->param_->batch * matmul_kernel->param_->col_align_ * matmul_kernel->param_->deep_align_ *
                   sizeof(int8_t));
      out_file_param.close();
    }
  }
}

STATUS CreateMatmulPackDataIntoTable(const std::vector<Tensor *> &in_tensors, const std::vector<Tensor *> &out_tensors,
                                     OpParameter *op_parameter, const kernel::KernelKey &desc,
                                     mindspore::lite::InnerContext *ctx) {
  // Judge according to node input's dtype.
  if (!KernelRegistry::GetInstance()->SupportKernel(desc)) {
    MS_LOG(ERROR) << op_parameter->name_ << " is not supported.";
    return RET_ERROR;
  }

  kernel::LiteKernel *kernel =
    KernelRegistry::GetInstance()->GetLiteKernel(in_tensors, out_tensors, ctx, desc, op_parameter);
  if (kernel == nullptr) {
    MS_LOG(ERROR) << "Anf node cannot be nullptr.";
    return RET_ERROR;
  }

  //  Call prepare to generate packing data.
  kernel->Prepare();
  SaveLiteKernelData(kernel);

  //  kernel->op_parameter()->kernel_name_;  // Kernel type can be obtained from kernel.
  PackDataWrapper::GetInstance().AddPackedKernel(op_parameter->name_, kernel);

  return RET_OK;
}

quant::QuantType GetQuantType(const CNodePtr &cnode) {
  MS_CHECK_TRUE_MSG(cnode != nullptr, quant::QUANT_NONE, "cnode cannot be nullptr.");
  auto prim = GetValueNode<std::shared_ptr<mindspore::Primitive>>(cnode->input(kPrimIndex));
  auto quant_tensor_info_ptr = prim->GetAttr("quant_params");

  if (quant_tensor_info_ptr == nullptr) {
    return quant::QUANT_NONE;
  }

  auto quant_param_holder = quant_tensor_info_ptr->cast<QuantParamHolderPtr>();
  if (quant_param_holder != nullptr) {
    return quant_param_holder->quant_type();
  }
  return quant::QUANT_NONE;
}

TypeId GetDataType(const CNodePtr &cnode, const std::vector<Tensor *> &in_tensors,
                   const std::vector<Tensor *> &out_tensors) {
  if (in_tensors.empty()) {
    MS_LOG(ERROR) << "in tensor is empty.";
    return kTypeUnknown;
  }

  quant::QuantType quant_type = GetQuantType(cnode);

  TypeId data_type =
    in_tensors[0]->data_type() == kObjectTypeTensorType ? kNumberTypeFloat32 : in_tensors[0]->data_type();
  // How to judge quant type?
  if (quant_type == schema::QuantType_QUANT_WEIGHT) {
    data_type =
      in_tensors.front()->data_type() == kNumberTypeBool ? TypeId::kNumberTypeBool : TypeId::kNumberTypeFloat32;
  }
  return data_type;
}

STATUS CreateLiteTensor(const CNodePtr &cnode, std::vector<Tensor *> &in_tensors, std::vector<Tensor *> &out_tensors) {
  auto int64_t_to_int_func = [](int64_t x) { return static_cast<int>(x); };
  std::vector<int> shape(0);
  mindspore::TypeId type_id = TypeId::kTypeUnknown;

  // Generate input tensor.
  for (size_t i = kPrimIndex + 1; i < cnode->inputs().size(); i++) {
    MS_CHECK_FALSE_MSG(opt::GetDataTypeFromAnfNode(cnode->input(i), &type_id) != RET_OK, RET_ERROR,
                       "Cannot get data type from " + cnode->input(i)->fullname_with_scope());
    std::vector<int64_t> in_shape;

    if (cnode->input(i)->isa<CNode>()) {
      GetShapeVectorAndIdxFromCNode(cnode->input(i)->cast<CNodePtr>(), &in_shape);
    } else if (cnode->input(i)->isa<Parameter>()) {
      GetShapeVectorFromParameter(cnode->input(i)->cast<ParameterPtr>(), &in_shape);
    } else {
      MS_LOG(ERROR) << "Node type is not recognized.";
      return RET_ERROR;
    }

    MS_CHECK_TRUE_MSG(!in_shape.empty(), RET_ERROR, "Infer shape must be done when using offline packing.");
    shape.resize(in_shape.size());
    std::transform(in_shape.begin(), in_shape.end(), shape.begin(), int64_t_to_int_func);
    auto in_tensor = new Tensor(type_id, shape);
    in_tensors.emplace_back(in_tensor);
    shape.clear();
    type_id = TypeId::kTypeUnknown;
  }

  // Generate output tensor.
  std::vector<int64_t> out_shape;
  GetShapeVectorAndIdxFromCNode(cnode, &out_shape);
  MS_CHECK_TRUE_MSG(!out_shape.empty(), RET_ERROR, "Infer shape must be done when using offline packing.");
  shape.resize(out_shape.size());
  std::transform(out_shape.begin(), out_shape.end(), shape.begin(), int64_t_to_int_func);
  MS_CHECK_FALSE_MSG(opt::GetDataTypeFromAnfNode(cnode, &type_id) != RET_OK, RET_ERROR,
                     "Cannot get data type from " + cnode->fullname_with_scope() + ".");
  auto out_tensor = new Tensor(type_id, shape);
  out_tensors.emplace_back(out_tensor);

  return RET_OK;
}

STATUS MatmulPacking(mindspore::CNodePtr &cnode_ptr, const FuncGraphPtr &funcGraphPtr, lite::InnerContext *ctx) {
  if (cnode_ptr == nullptr) {
    MS_LOG(ERROR) << "Matmul node cannot be nullptr.";
    return RET_ERROR;
  }

  auto primT = mindspore::lite::GetPrimitiveT(cnode_ptr->input(kPrimIndex));
  OpParameter *op_parameter = GetOpParameter(primT.get());
  MS_CHECK_TRUE_MSG(op_parameter != nullptr, RET_ERROR,
                    "Can't generate op parameter for " + cnode_ptr->fullname_with_scope() + ".");
  op_parameter->quant_type_ = GetQuantType(cnode_ptr);

  std::vector<Tensor *> in_tensors;
  std::vector<Tensor *> out_tensors;
  CreateLiteTensor(cnode_ptr, in_tensors, out_tensors);

  TypeId data_type = GetDataType(cnode_ptr, in_tensors, out_tensors);
  MS_CHECK_TRUE_MSG(data_type != TypeId::kTypeUnknown, RET_ERROR,
                    "Can't get data type from " + cnode_ptr->fullname_with_scope() + ".");
  kernel::KernelKey desc{kernel::KERNEL_ARCH::kCPU, data_type, NHWC, op_parameter->type_};

  // Judge op type dynamic_matmul_int8/matmul_fp16...
  return CreateMatmulPackDataIntoTable(in_tensors, out_tensors, op_parameter, desc, ctx);
}

OfflinePackingOptimizer::OfflinePackingOptimizer() {
  this->packing_strategies_selector_[BackendType::kAndroidArmCpuBackend] =
    std::map<std::string, OfflinePackingFunc>{{"Matmul", MatmulPacking}};
  this->ctx_creator_selector_[BackendType::kAndroidArmCpuBackend] = InitInnerContextForAndroidArmCpu;
}

BackendType FindBackend(const std::string &target_backend) {
  if (target_backend == kAndroidArmCpuBackendOption) {
    return BackendType::kAndroidArmCpuBackend;
  }
  return BackendType::kUnknownBackend;
}

STATUS OfflinePackingOptimizer::Optimize(FuncGraphPtr &func_graph, const std::string &target_backend) {
  BackendType backend = FindBackend(target_backend);
  MS_CHECK_TRUE_MSG(backend != BackendType::kUnknownBackend, RET_ERROR,
                    target_backend + " is not supported to do offline packing.");
  MS_CHECK_TRUE_MSG(this->packing_strategies_selector_.find(backend) != this->packing_strategies_selector_.end(),
                    RET_ERROR, "Cannot do offline optimization for " << target_backend << " yet.");

  // Get built-in backend optimizer.
  std::map<std::string, OfflinePackingFunc> selected_backend_op_cvt = this->packing_strategies_selector_[backend];

  // FIXME: Init context
  mindspore::lite::InnerContext *inner_context = InitInnerContextForAndroidArmCpu();

  auto anf_nodes = mindspore::TopoSort(func_graph->get_return());
  for (auto &anf_node : anf_nodes) {
    if (!utils::isa<CNodePtr>(anf_node)) {
      continue;
    }
    std::cout << "-> " << anf_node->fullname_with_scope() << std::endl;
    if (anf_node->fullname_with_scope() == "") {
      std::cout << "Found " << anf_node->fullname_with_scope() << std::endl;
    }
    auto cnode = anf_node->cast<CNodePtr>();
    if (mindspore::opt::CheckPrimitiveType(anf_node, prim::kPrimMatMulFusion) ||
        mindspore::opt::CheckPrimitiveType(anf_node, prim::kPrimMatMul)) {
      const std::string op_key = "Matmul";
      OfflinePackingFunc packing_func = selected_backend_op_cvt[op_key];
      if (packing_func(cnode, func_graph, inner_context) != RET_OK) {
        MS_LOG(ERROR) << "Do packing failed for " << anf_node->fullname_with_scope();
      }
    }
  }
  delete inner_context;
  return RET_OK;
}
}  // namespace mindspore::lite
