/**
 * Copyright (c) 2023 Huawei Technologies Co., Ltd.  All rights reserved.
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

#include "inc/ops/random_ops.h"
#include "inc/ops/stateful_random_ops.h"
#include "custom_op_proto/cust_random_ops.h"
#include "register/op_impl_registry.h"
#include "utils/util.h"
#include "utils/common_shape_fns.h"

namespace ge {
CUST_IMPLEMT_INFERFUNC(Multinomial, MultinomialInfer) {
  std::vector<std::string> input_infer_depends = {"num_samples"};
  auto op_desc = OpDescUtils::GetOpDescFromOperator(op);
  op_desc->SetOpInferDepends(input_infer_depends);
  Operator::OpType type;
  if (op.GetAttr("dtype", type) != GRAPH_SUCCESS) {
    AICPU_INFER_SHAPE_INNER_ERR_REPORT(TbeGetName(op), std::string("get attr[dtype] failed"));
    return GRAPH_FAILED;
  }
  Shape shape;
  Shape logits_shape;
  Shape unused;
  if (WithRank(op.GetInputDesc(0), 2, logits_shape, "Multinomial") != GRAPH_SUCCESS) {
    return GRAPH_FAILED;
  }
  if (WithRank(op.GetInputDesc(1), 0, unused, "Multinomial") != GRAPH_SUCCESS) {
    return GRAPH_FAILED;
  }
  Tensor num_samples_tensor;
  if (op.GetInputConstData("num_samples", num_samples_tensor) != GRAPH_SUCCESS) {
    TensorDesc output_desc = op.GetOutputDescByName("y");
    output_desc.SetDataType(type);
    output_desc.SetShape(Shape({logits_shape.GetDim(0), UNKNOWN_DIM}));
    return op.UpdateOutputDesc("y", output_desc);
  }
  int64_t num_samples;
  if (MakeDimForScalarInput(num_samples_tensor, num_samples, "Multinomial") != GRAPH_SUCCESS) {
    return GRAPH_FAILED;
  }

  (void)Matrix(logits_shape.GetDim(0), num_samples, shape);

  TensorDesc output_desc = op.GetOutputDescByName("y");
  output_desc.SetDataType(type);
  output_desc.SetShape(shape);
  return op.UpdateOutputDesc("y", output_desc);
}

CUST_INFER_FUNC_REG(Multinomial, MultinomialInfer);
}  // namespace ge