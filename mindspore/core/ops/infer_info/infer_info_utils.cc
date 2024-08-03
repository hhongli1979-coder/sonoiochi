/**
 * Copyright 2024 Huawei Technologies Co., Ltd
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

#include "ops/op_def.h"
#include "ops/ops_frontend_func_impl.h"
#include "ops/infer_info/infer_info.h"
#include "ops/infer_info/abstract_infer_info_adapter.h"
#include "ops/ops_func_impl/op_func_impl.h"
#include "abstract/utils.h"

namespace mindspore::ops {
InferInfoPtrList ConvertAbstractListToInferInfoList(const AbstractBasePtrList &abstract_list, const std::string &op_type) {
  InferInfoPtrList infer_infos;
  for (size_t i = 0; i < abstract_list.size(); ++i) {
    infer_infos.push_back(std::make_shared<AbstractInferInfoAdapter>(abstract_list[i], op_type, i));
  }
  return infer_infos;
}

AbstractBasePtr DoGeneralInfer(const PrimitivePtr primitive, const AbstractBasePtrList &abstract_list,
                                 const OpFrontendFuncImplPtr frontend_func_impl) {
  const auto &op_type = primitive->name();
  MS_LOG(DEBUG) << "DoGeneralInfer for op " << op_type;
  const auto op_def = GetOpDef(op_type);
  const std::vector<InferInfoPtr> infer_infos = ConvertAbstractListToInferInfoList(abstract_list, op_type);
  auto ret = op_def->func_impl_.CheckValidation(primitive, infer_infos);
  if (ret != OP_CHECK_SUCCESS) {
    MS_LOG(EXCEPTION) << "CheckValidation failed for op " << op_type;
  }
  if (frontend_func_impl != nullptr) {
    auto infer_result = frontend_func_impl->InferAbstract(primitive, abstract_list);
    if (infer_result != nullptr) {
      return infer_result;
    }
  }
  auto types = op_def->func_impl_.InferType(primitive, infer_infos);
  auto shapes = op_def->func_impl_.InferShape(primitive, infer_infos);
  if (types.size() != shapes.size()) {
  MS_LOG(EXCEPTION) << "Infer shape size " << shapes.size() << " not equal to infer type size " << types.size()
                    << " for op " << op_type;
  }
  return abstract::MakeAbstract(shapes, types);
}
}  // namespace mindspore::ops