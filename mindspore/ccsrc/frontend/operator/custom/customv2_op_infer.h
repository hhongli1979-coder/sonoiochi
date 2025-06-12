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
#ifndef MINDSPORE_CCSRC_FRONTEND_OPERATOR_CUSTOM_INFER_H_
#define MINDSPORE_CCSRC_FRONTEND_OPERATOR_CUSTOM_INFER_H_

#include "include/common/utils/utils.h"
#include "pipeline/jit/ps/static_analysis/prim.h"
#include "pipeline/jit/ps/static_analysis/prim_utils.h"
#include "ms_extension/common/tensor.h"
namespace mindspore {
namespace ops {

class CustomV2Infer : public abstract::OpInferBase {
 public:
  BaseShapePtr InferShape(const PrimitivePtr &primitive, const std::vector<AbstractBasePtr> &input_args) const override;

  TypePtr InferType(const PrimitivePtr &primitive, const std::vector<AbstractBasePtr> &input_args) const override;

  AbstractBasePtr InferShapeAndType(const abstract::AnalysisEnginePtr & /* engine */, const PrimitivePtr &primitive,
                                    const std::vector<AbstractBasePtr> &input_args) const override;

 private:
  std::vector<ms::Tensor> AutoInferFunc(const PrimitivePtr &primitive,
                                        const std::vector<AbstractBasePtr> &input_args) const;
};



}  // namespace ops
}  // namespace mindspore

#endif  // MINDSPORE_CCSRC_FRONTEND_OPERATOR_CUSTOM_INFER_H_
