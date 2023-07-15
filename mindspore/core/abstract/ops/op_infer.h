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
#ifndef MINDSPORE_CORE_ABSTRACT_OPS_OP_INFER_H
#define MINDSPORE_CORE_ABSTRACT_OPS_OP_INFER_H

#include <vector>
#include <set>
#include <memory>
#include <algorithm>
#include "ir/primitive.h"
#include "abstract/abstract_value.h"
#include "ir/anf.h"
#include "ops/kernel/kernel_tensor.h"

namespace mindspore {
namespace abstract {
class OpInferBase {
 public:
  OpInferBase() = default;
  virtual ~OpInferBase() = default;

  /// \brief Infer the output shape for target operator.
  ///
  /// \param[in] primitive Operator's primitive.
  /// \param[in] input_args Operator's inputs.
  ///
  /// \return The inferred shape.
  virtual BaseShapePtr InferShape(const PrimitivePtr &primitive, const std::vector<AbstractBasePtr> &input_args) const {
    MS_LOG(EXCEPTION) << "The method 'InferShape' doesn't implemente";
  }

  /// \brief Infer the output shape for target operator, all subclass must implement the virtual method.
  /// The Infer function of the OpArgBase input type is a lightweight implementation of the Abstract input type,
  /// which has reached the highest performance. The Infer function of the OpArgBase input type is mainly invoked
  /// at runtime.
  ///
  /// \param[in] primitive Operator's primitive.
  /// \param[in] input_args Operator's input OpBaseInterfaces pointer list.
  ///
  /// \return The inferred shape.
  virtual std::vector<ShapeVector> InferShape(const PrimitivePtr &primitive,
                                              const std::vector<OpArgBase *> &input_args) const {
    MS_LOG(EXCEPTION) << "The method 'InferShape' doesn't implemente";
  }

  /// \brief Infer the output type for target operator.
  ///
  /// \param[in] primitive Operator's primitive.
  /// \param[in] input_args Operator's inputs.
  ///
  /// \return The inferred type.
  virtual TypePtr InferType(const PrimitivePtr &primitive, const std::vector<AbstractBasePtr> &input_args) const {
    MS_LOG(EXCEPTION) << "The method 'InferType' doesn't implemente";
  }

  /// \brief Infer the output type for target operator, all subclass must implement the virtual method.
  /// The Infer function of the OpArgBase input type is a lightweight implementation of the Abstract input type,
  /// which has reached the highest performance. The Infer function of the OpArgBase input type is mainly invoked
  /// at runtime.
  ///
  /// \param[in] primitive Operator's primitive.
  /// \param[in] input_args Operator's input OpArgBase pointer list.
  ///
  /// \return The inferred type.
  virtual TypePtr InferType(const PrimitivePtr &primitive, const std::vector<OpArgBase *> &input_args) const {
    MS_LOG(EXCEPTION) << "The method 'InferType' doesn't implemente";
  }

  /// \brief Infer the output value for target operator. Only override when needed.
  ///
  /// \param[in] primitive Operator's primitive.
  /// \param[in] input_args Operator's inputs.
  ///
  /// \return Inferred Value based on given inputs.
  virtual ValuePtr InferValue(const PrimitivePtr &primitive, const std::vector<AbstractBasePtr> &input_args) const {
    return kValueAny;
  }

  /// \brief Get the indices of infer-depend value.
  ///
  /// \return Set with indices of infer-depend value.
  virtual std::set<int64_t> GetValueDependArgIndices() const { return {}; }

  /// \brief Infer the related shape and type for target operator.
  ///
  /// \param[in] engine
  /// \param[in] primitive Operator's primitive.
  /// \param[in] input_args Operator's inputs.
  ///
  /// \return AbstractBasePtr with inferred shape and inferred type.
  virtual AbstractBasePtr InferShapeAndType(const abstract::AnalysisEnginePtr &, const PrimitivePtr &primitive,
                                            const std::vector<AbstractBasePtr> &input_args) const {
    std::vector<OpArgBase *> op_base_inputs;
    op_base_inputs.reserve(input_args.size());

    (void)std::transform(input_args.begin(), input_args.end(), std::back_inserter(op_base_inputs),
                         [](const AbstractBasePtr &abs) { return abs.get(); });
    auto shape = InferShape(primitive, op_base_inputs);
    auto type = InferType(primitive, op_base_inputs);
    return MakeAbstract(shape, type);
  }
};

using OpInferBasePtr = std::shared_ptr<OpInferBase>;
}  // namespace abstract
}  // namespace mindspore
#endif  // MINDSPORE_CORE_ABSTRACT_OPS_OP_INFER_H
