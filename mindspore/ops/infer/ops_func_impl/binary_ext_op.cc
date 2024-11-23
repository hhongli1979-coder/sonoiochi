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

#include "infer/ops_func_impl/binary_ext_op.h"
#include <vector>
#include <map>
#include <string>
#include "mindspore/ops/ops_utils/op_utils.h"
#include "utils/check_convert_utils.h"
#include "ops/ops_func_impl/simple_infer.h"

namespace mindspore {
namespace ops {
static inline bool isIntegralType(TypeId t) {
  return t == kNumberTypeInt8 || t == kNumberTypeInt16 || t == kNumberTypeInt32 || t == kNumberTypeInt64 ||
         t == kNumberTypeUInt8 || t == kNumberTypeUInt16 || t == kNumberTypeUInt32 || t == kNumberTypeUInt64;
}
std::vector<TypeId> BinaryExtOpFuncImpl::InferType(const PrimitivePtr &primitive, const InferInfoPtrList &input_infos) const {
  auto dtype1 = input_infos[kInputIndex0]->GetType();
  auto dtype2 = input_infos[kInputIndex1]->GetType();

  // std::map<std::string, TypePtr> types;
  // auto x = input_infos[kInputIndex0]->GetTypePtr();
  // auto y = input_infos[kInputIndex1]->GetTypePtr();
  // (void)types.emplace("x", dtype1.value());
  // (void)types.emplace("y", dtype2.value());

  auto alpha_type = input_infos[kInputIndex2]->GetType();
  if (alpha_type == kNumberTypeFloat32 && (isIntegralType(dtype1) || isIntegralType(dtype2))) {
    MS_EXCEPTION(ValueError) << "For '" << primitive->name()
                             << "', floating alpha need floating input and other, but got " << dtype1
                             << " and " << dtype2;
  }

  if (alpha_type == kNumberTypeBool && (dtype1 != kNumberTypeBool || dtype2 != kNumberTypeBool)) {
    MS_EXCEPTION(ValueError) << "For '" << primitive->name()
                             << "', boolean alpha need boolean input and other, but got " << dtype1
                             << " and " << dtype2;
  }
  // CheckAndConvertUtils::CheckMathBinaryOpTensorType(types, common_valid_types_with_complex_and_bool,
  //                                                          primitive->name());

  return { input_infos[kInputIndex0]->GetType() };
}
}
// REGISTER_SIMPLE_INFER(kNameBinary, BinaryExtOpFuncImpl)
}  // namespace mindspore::ops
