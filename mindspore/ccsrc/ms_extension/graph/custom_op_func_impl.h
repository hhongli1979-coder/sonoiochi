/**
 * Copyright 2025 Huawei Technologies Co., Ltd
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
#ifndef MINDSPORE_CCSRC_MS_EXTENSION_GRAPH_CUSTOM_OP_FUNC_IMPL_H_
#define MINDSPORE_CCSRC_MS_EXTENSION_GRAPH_CUSTOM_OP_FUNC_IMPL_H_

#include <vector>
#include <set>
#include <memory>
#include "ops/ops_func_impl/op_func_impl.h"
#include "ms_extension/graph/custom_infer_info.h"
#include "ms_extension/common/visible.h"

namespace ms {
using namespace mindspore;
using namespace mindspore::ops;
using mindspore::abstract::AbstractBasePtr;
using TypeIdList = std::vector<TypeId>;

/// \brief This class is a collection of functions related to operator, such as InferShape, InferType, Check, etc.
class EXTENSION_API CustomOpFuncImpl : public OpFuncImpl {
 public:
  CustomOpFuncImpl() = default;
  ~CustomOpFuncImpl() = default;

  virtual std::vector<std::vector<int64_t>> InferShapeImpl(const CustomInferInfoPtrList &input_infos) const = 0;

  virtual std::vector<TypeId> InferTypeImpl(const CustomInferInfoPtrList &input_infos) const = 0;

  /// \brief Infer the output shape for target operator.
  ///
  /// \param[in] primitive Operator's primitive.
  /// \param[in] input_infos Operator's input InferInfo list.
  ///
  /// \return The inferred output shape array.
  ShapeArray InferShape(const PrimitivePtr &primitive, const InferInfoPtrList &input_infos) const;

  /// \brief Infer the output shape for target operator.
  ///
  /// \param[in] primitive Operator's primitive.
  /// \param[in] input_infos Operator's input InferInfo list.
  ///
  /// \return The inferred output type id.
  TypeIdList InferType(const PrimitivePtr &primitive, const InferInfoPtrList &input_infos) const;

  /// \brief Get the indices of infer-depend value.
  ///
  /// \return Set with indices of infer-depend value.
  virtual std::set<int64_t> GetValueDependArgIndices() const { return {}; }

  /// \brief If the general infer is implemented
  ///
  /// \return Boolean value indicating if the general infer is implemented
  bool GeneralInferRegistered() const { return true; }
};

}  // namespace ms

#endif  // MINDSPORE_CCSRC_MS_EXTENSION_GRAPH_CUSTOM_OP_FUNC_IMPL_H_
