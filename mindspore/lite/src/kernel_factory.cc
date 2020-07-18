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

#include "mindspore/lite/src/kernel_factory.h"
#include "utils/log_adapter.h"
#include "src/populate_parameter.h"
#include "schema/model_generated.h"
#include "src/anf_importer/primitive_value.h"

using mindspore::kernel::KERNEL_ARCH;
using mindspore::kernel::KernelKey;
using mindspore::kernel::LiteKernel;

namespace mindspore::lite {
KernelFactory::KernelFactory() = default;

KernelFactory::~KernelFactory() = default;

KernelFactory *KernelFactory::GetInstance() {
  static KernelFactory instance;
  return &instance;
}

LiteKernel *KernelFactory::GetKernel(const std::vector<tensor::Tensor *> &inputs,
                                     const std::vector<tensor::Tensor *> &outputs, const lite::Primitive *primitive,
                                     const Context *ctx, const kernel::KernelKey &key) {
  MS_EXCEPTION_IF_NULL(primitive);
  MS_EXCEPTION_IF_NULL(ctx);
  auto parameter = kernel::PopulateParameter(primitive);
  if (parameter == nullptr) {
    MS_LOG(ERROR) << "PopulateParameter return nullptr, type: " << schema::EnumNamePrimitiveType(primitive->Type());
    return nullptr;
  }
  auto creator = KernelRegistry::GetInstance()->GetKernelCreator(key);
  if (creator != nullptr) {
    auto *kernel = creator(inputs, outputs, parameter, ctx, key);
    if (kernel != nullptr) {
      return kernel;
    } else {
      MS_LOG(ERROR) << "Creator kernel failed for " << schema::EnumNamePrimitiveType(key.type);
      return nullptr;
    }
  } else {
    MS_LOG(ERROR) << "Can not find OpCreator for " << schema::EnumNamePrimitiveType(key.type);
    return nullptr;
  }
}

//LiteKernel *KernelFactory::GetKernel(const std::vector<tensor::Tensor *> &inputs,
//                                     const std::vector<tensor::Tensor *> &outputs, const CNodePtr &cNode,
//                                     const Context *ctx, const kernel::KernelKey &key) {
//  MS_EXCEPTION_IF_NULL(cNode);
//  MS_EXCEPTION_IF_NULL(ctx);
//  //  KernelKey desc{};
//  //  switch (ctx->deviceCtx.type) {
//  //    case DeviceType::DT_CPU:
//  //      desc.arch = KERNEL_ARCH::kCPU;
//  //      break;
//  //    case DeviceType::DT_GPU:
//  //      desc.arch = KERNEL_ARCH::kGPU;
//  //      break;
//  //    case DeviceType::DT_NPU:
//  //      desc.arch = KERNEL_ARCH::kNPU;
//  //      break;
//  //    default:
//  //      MS_LOG(ERROR) << "Unsupported DeviceType: " << ctx->deviceCtx.type;
//  //      return nullptr;
//  //  }
//  //
//  //  if (!IsValueNode<lite::PrimitiveValue>(cNode->input(0))) {
//  //    MS_LOG(EXCEPTION) << "Op node is not primitive_value: " << cNode->ToString();
//  //  }
//  auto prim = GetValueNode<std::shared_ptr<lite::PrimitiveValue>>(cNode->input(0));
//  if (prim == nullptr) {
//    MS_LOG(ERROR) << "PrimitiveValue in cNode is nullptr, node name: " << cNode->fullname_with_scope();
//    return nullptr;
//  }
//  auto lite_primitive = prim->GetPrimitive();
//  if (prim == nullptr) {
//    MS_LOG(ERROR) << "lite::Primitive in cNode is nullptr, node name: " << cNode->fullname_with_scope();
//    return nullptr;
//  }
//  auto schema_primitive = lite_primitive->Value();
//  if (prim == nullptr) {
//    MS_LOG(ERROR) << "schema::Primitive in cNode is nullptr, node name: " << cNode->fullname_with_scope();
//    return nullptr;
//  }
//  //  desc.type = prim->GetPrimitive()->Type();
//  auto parameter = kernel::PopulateParameter(schema_primitive);
//  if (parameter == nullptr) {
//    MS_LOG(ERROR) << "PopulateParameter return nullptr, node name: " << cNode->fullname_with_scope()
//                  << ", type: " << schema::EnumNamePrimitiveType(schema_primitive->value_type());
//    return nullptr;
//  }
//  auto creator = KernelRegistry::GetInstance()->GetKernelCreator(key);
//  if (creator != nullptr) {
//    auto op = creator(inputs, outputs, parameter, ctx, key);
//    if (op != nullptr) {
//      return op;
//    } else {
//      MS_LOG(ERROR) << "Creator kernel failed for " << schema::EnumNamePrimitiveType(key.type);
//      return nullptr;
//    }
//  } else {
//    MS_LOG(ERROR) << "Can not find OpCreator for " << schema::EnumNamePrimitiveType(key.type);
//    return nullptr;
//  }
//}
}  // namespace mindspore::lite
