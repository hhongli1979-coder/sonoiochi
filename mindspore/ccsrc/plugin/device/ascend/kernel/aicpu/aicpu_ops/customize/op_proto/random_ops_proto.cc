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
IMPLEMT_INFERFUNC(NonDeterministicInts, NonDeterministicIntsInfer) {
  Shape shape;
  Tensor shape_tensor;
  if (op.GetInputConstData("shape", shape_tensor) != GRAPH_SUCCESS) {
    OP_LOGE(TbeGetName(op).c_str(), "Get shape_tensor error.");
    return GRAPH_FAILED;
  }
  if (MakeShapeFromShapeTensor(shape_tensor, shape, op) != GRAPH_SUCCESS) {
    OP_LOGE(TbeGetName(op).c_str(), "Get shape error.");
    return GRAPH_FAILED;
  }

  DataType dtype;
  if (op.GetAttr("dtype", dtype) != GRAPH_SUCCESS) {
    OP_LOGE(TbeGetName(op).c_str(), "Get attr dtype error.");
    return GRAPH_FAILED;
  }
  TensorDesc outputDesc = op.GetOutputDescByName("y");
  outputDesc.SetDataType(dtype);
  outputDesc.SetShape(shape);
  return op.UpdateOutputDesc("y", outputDesc);
}

INFER_FUNC_REG(NonDeterministicInts, NonDeterministicIntsInfer);

// ----------------LogNormalReverse-------------------
// Obtains the processing function of the output tensor description.
IMPLEMT_COMMON_INFERFUNC(LogNormalReverseInferShape) {
  TensorDesc v_output_desc = op.GetOutputDescByName("y");

  DataType input_dtype = op.GetInputDescByName("x").GetDataType();
  Format input_format = op.GetInputDescByName("x").GetFormat();
  ge::Shape shape_input = op.GetInputDescByName("x").GetShape();

  v_output_desc.SetShape(shape_input);
  v_output_desc.SetDataType(input_dtype);
  v_output_desc.SetFormat(input_format);

  if (op.UpdateOutputDesc("y", v_output_desc) != GRAPH_SUCCESS) {
    return GRAPH_FAILED;
  }
  return GRAPH_SUCCESS;
}

CUST_COMMON_INFER_FUNC_REG(LogNormalReverse, LogNormalReverseInferShape);
// ----------------LogNormalReverse END-------------------

// ----------------Dropout2D-------------------
IMPLEMT_COMMON_INFERFUNC(Dropout2DInferShape) {
  TensorDesc output_desc = op.GetOutputDescByName("output");
  TensorDesc mask_desc = op.GetOutputDescByName("mask");

  DataType input_dtype = op.GetInputDescByName("x").GetDataType();
  ge::Shape shape_input = op.GetInputDescByName("x").GetShape();

  output_desc.SetShape(shape_input);
  output_desc.SetDataType(input_dtype);
  mask_desc.SetShape(shape_input);
  mask_desc.SetDataType(DT_BOOL);

  if (op.UpdateOutputDesc("output", output_desc) != GRAPH_SUCCESS ||
      op.UpdateOutputDesc("mask", mask_desc) != GRAPH_SUCCESS) {
    return GRAPH_FAILED;
  }
  return GRAPH_SUCCESS;
}

CUST_COMMON_INFER_FUNC_REG(Dropout2D, Dropout2DInferShape);
// ----------------Dropout2D END-------------------

// ---------------DropoutGenMask-------------------
CUST_IMPLEMT_VERIFIER(DropoutGenMask, DropoutGenMaskVerify) {
  DataType shape_type = op.GetInputDescByName("shape").GetDataType();
  DataType prob_type = op.GetInputDescByName("prob").GetDataType();
  DataType offset1_type = op.GetInputDescByName("offset1").GetDataType();
  DataType offset2_type = op.GetInputDescByName("offset2").GetDataType();
  Shape shape_shape = op.GetInputDescByName("shape").GetShape();

  // verify input type
  if ((shape_type != DT_INT32) && (shape_type != DT_INT64)) {
    OP_LOGE(TbeGetName(op).c_str(), "the data type of input [shape] should be in [DT_INT32, DT_INT64].");
    return GRAPH_FAILED;
  }
  if ((prob_type != DT_FLOAT16) && (prob_type != DT_FLOAT)) {
    OP_LOGE(TbeGetName(op).c_str(), "the data type of input [prob] should be in [DT_FLOAT16, DT_FLOAT].");
    return GRAPH_FAILED;
  }

  if (offset1_type != DT_UINT64) {
    OP_LOGE(TbeGetName(op).c_str(), "the data type of input [offset1] should be in [DT_UINT64], but got %d.", offset1_type);
    return GRAPH_FAILED;
  }
  if (offset2_type != DT_UINT64) {
    OP_LOGE(TbeGetName(op).c_str(), "the data type of input [offset2] should be in [DT_UINT64], but got %d.", offset2_type);
    return GRAPH_FAILED;
  }

  // verify input shape
  if (shape_shape.GetDimNum() != 1) {
    OP_LOGE(TbeGetName(op).c_str(), "the dimensions of input [shape] should be 1-D, but got %lu-D.",
            shape_shape.GetDimNum());
    return GRAPH_FAILED;
  }

  return GRAPH_SUCCESS;
}

CUST_IMPLEMT_INFERFUNC(DropoutGenMask, DropoutGenMaskInfer) {
  TensorDesc shape_desc = op.GetInputDescByName("shape");
  TensorDesc y_desc = op.GetOutputDescByName("y");

  // set output type
  y_desc.SetDataType(DT_UINT8);

  // set output shape
  Tensor shape_tensor;
  if (op.GetInputConstData("shape", shape_tensor) != GRAPH_SUCCESS) {
    OP_LOGE(TbeGetName(op).c_str(), "failed to get the tensor of input [shape]");
    return GRAPH_FAILED;
  }
  int64_t *shape_data = reinterpret_cast<int64_t *>(shape_tensor.GetData());
  if (shape_data == nullptr) {
    OP_LOGE(TbeGetName(op).c_str(), "failed to get the data of input [shape]");
    return GRAPH_FAILED;
  }
  auto shape_data_num = shape_desc.GetShape().GetDim(0);
  std::vector<int64_t> y_shape(shape_data_num);
  for (int64_t i = 0; i < shape_data_num; ++i) {
    y_shape[i] = shape_data[i];
  }
  y_desc.SetShape(Shape(y_shape));

  // update output
  if (op.UpdateOutputDesc("y", y_desc) != GRAPH_SUCCESS) {
    OP_LOGE(TbeGetName(op).c_str(), "failed to update output desc");
    return GRAPH_FAILED;
  }

  return GRAPH_SUCCESS;
}

CUST_VERIFY_FUNC_REG(DropoutGenMask, DropoutGenMaskVerify);
CUST_INFER_FUNC_REG(DropoutGenMask, DropoutGenMaskInfer);
// ---------------DropoutGenMask End---------------


// ---------------Multinomial-------------------
CUST_IMPLEMT_VERIFIER(Multinomial, MultinomialVerify) {
  DataType x_type = op.GetInputDescByName("x").GetDataType();
  DataType num_samples_type = op.GetInputDescByName("num_samples").GetDataType();
  DataType counts_type = op.GetInputDescByName("counts").GetDataType();
  DataType states_type = op.GetInputDescByName("states").GetDataType();
  Shape x_shape = op.GetInputDescByName("x").GetShape();

  // verify input type
  if ((x_type != DT_FLOAT16) && (x_type != DT_FLOAT) && (x_type != DT_DOUBLE)) {
    OP_LOGE(TbeGetName(op).c_str(), "the data type of input [x] should be in [DT_FLOAT16, DT_FLOAT, DT_DOUBLE].");
    return GRAPH_FAILED;
  }
  if (num_samples_type != DT_INT32) {
    OP_LOGE(TbeGetName(op).c_str(), "the data type of input [num_samples] should be in [DT_INT32].");
    return GRAPH_FAILED;
  }
  if (counts_type != DT_UINT64) {
    OP_LOGE(TbeGetName(op).c_str(), "the data type of input [counts] should be in [DT_UINT64], but got %d.", counts_type);
    return GRAPH_FAILED;
  }
  if (states_type != DT_UINT64) {
    OP_LOGE(TbeGetName(op).c_str(), "the data type of input [states] should be in [DT_UINT64], but got %d.", states_type);
    return GRAPH_FAILED;
  }

  // verify input shape
  const size_t x_rank_max = 2;
  const size_t x_rank_min = 1;
  if (x_shape.GetDimNum() < x_rank_min || x_shape.GetDimNum() > x_rank_max) {
    OP_LOGE(TbeGetName(op).c_str(), "the dimensions of input [x] should be 1-D or 2-D, but got %lu-D.",
            x_shape.GetDimNum());
    return GRAPH_FAILED;
  }

  return GRAPH_SUCCESS;
}

CUST_IMPLEMT_INFERFUNC(Multinomial, MultinomialInfer) {
  TensorDesc x_desc = op.GetInputDescByName("x");
  TensorDesc num_samples_desc = op.GetInputDescByName("num_samples");
  Shape x_shape = x_desc.GetShape();
  TensorDesc output_desc = op.GetOutputDescByName("output");

  // set output type
  ge::DataType dtype;
  if (op.GetAttr("dtype", dtype) == GRAPH_SUCCESS) {
    output_desc.SetDataType(dtype);
  } else {
    OP_LOGW(TbeGetName(op).c_str(), "get attr [dtype] failed.");
    output_desc.SetDataType(DT_INT32);
  }

  // set output shape
  std::vector<int64_t> output_shape;
  Tensor num_samples_tensor;
  if (op.GetInputConstData("num_samples", num_samples_tensor) != GRAPH_SUCCESS) {
    OP_LOGE(TbeGetName(op).c_str(), "failed to get the tensor of input [num_samples]");
    return GRAPH_FAILED;
  }
  int64_t *num_samples_data = reinterpret_cast<int64_t *>(num_samples_tensor.GetData());
  if (num_samples_data == nullptr) {
    OP_LOGE(TbeGetName(op).c_str(), "failed to get the data of input [num_samples]");
    return GRAPH_FAILED;
  }
  output_shape.push_back(x_shape.GetDim(0));
  output_shape.push_back(num_samples_data[0]);
  output_desc.SetShape(Shape(output_shape));

  // update output
  if (op.UpdateOutputDesc("output", output_desc) != GRAPH_SUCCESS) {
    OP_LOGE(TbeGetName(op).c_str(), "failed to update output desc");
    return GRAPH_FAILED;
  }

  return GRAPH_SUCCESS;
}

CUST_VERIFY_FUNC_REG(Multinomial, MultinomialVerify);
CUST_INFER_FUNC_REG(Multinomial, MultinomialInfer);
// ---------------Multinomial End---------------


// ---------------ParameterizedTruncatedNormal-------------------
CUST_IMPLEMT_VERIFIER(ParameterizedTruncatedNormal, ParameterizedTruncatedNormalVerify) {
  DataType shape_type = op.GetInputDescByName("shape").GetDataType();
  DataType mean_type = op.GetInputDescByName("mean").GetDataType();
  DataType stdevs_type = op.GetInputDescByName("stdevs").GetDataType();
  DataType min_type = op.GetInputDescByName("min").GetDataType();
  DataType max_type = op.GetInputDescByName("max").GetDataType();
  DataType counts_type = op.GetInputDescByName("counts").GetDataType();
  DataType states_type = op.GetInputDescByName("states").GetDataType();
  Shape shape_shape = op.GetInputDescByName("shape").GetShape();
  Shape mean_shape = op.GetInputDescByName("mean").GetShape();
  Shape stdevs_shape = op.GetInputDescByName("stdevs").GetShape();
  Shape min_shape = op.GetInputDescByName("min").GetShape();
  Shape max_shape = op.GetInputDescByName("max").GetShape();

  // verify input type
  if (mean_type != stdevs_type || stdevs_type != min_type || min_type != max_type) {
    OP_LOGE(TbeGetName(op).c_str(), "the data type of input [mean | stdevs | min | max] is not the same!");
    return GRAPH_FAILED;
  }
  if ((shape_type != DT_INT32) && (shape_type != DT_INT64)) {
    OP_LOGE(TbeGetName(op).c_str(), "the data type of input [shape] should be in [DT_INT32, DT_INT64].");
    return GRAPH_FAILED;
  }
  if ((mean_type != DT_FLOAT16) && (mean_type != DT_FLOAT) && (mean_type != DT_DOUBLE)) {
    OP_LOGE(TbeGetName(op).c_str(), "the data type of input [mean] should be in [DT_FLOAT16, DT_FLOAT, DT_DOUBLE].");
    return GRAPH_FAILED;
  }
  if ((stdevs_type != DT_FLOAT16) && (stdevs_type != DT_FLOAT) && (stdevs_type != DT_DOUBLE)) {
    OP_LOGE(TbeGetName(op).c_str(), "the data type of input [stdevs] should be in [DT_FLOAT16, DT_FLOAT, DT_DOUBLE].");
    return GRAPH_FAILED;
  }
  if ((min_type != DT_FLOAT16) && (min_type != DT_FLOAT) && (min_type != DT_DOUBLE)) {
    OP_LOGE(TbeGetName(op).c_str(), "the data type of input [min] should be in [DT_FLOAT16, DT_FLOAT, DT_DOUBLE].");
    return GRAPH_FAILED;
  }
  if ((max_type != DT_FLOAT16) && (max_type != DT_FLOAT) && (max_type != DT_DOUBLE)) {
    OP_LOGE(TbeGetName(op).c_str(), "the data type of input [max] should be in [DT_FLOAT16, DT_FLOAT, DT_DOUBLE].");
    return GRAPH_FAILED;
  }
  if (counts_type != DT_UINT64) {
    OP_LOGE(TbeGetName(op).c_str(), "the data type of input [counts] should be in [DT_UINT64], but got %d.", counts_type);
    return GRAPH_FAILED;
  }
  if (states_type != DT_UINT64) {
    OP_LOGE(TbeGetName(op).c_str(), "the data type of input [states] should be in [DT_UINT64], but got %d.", states_type);
    return GRAPH_FAILED;
  }

  // verify input shape
  if (shape_shape.GetDimNum() != 1) {
    OP_LOGE(TbeGetName(op).c_str(), "the dimensions of input [x] should be 1-D, but got %lu-D.",
            shape_shape.GetDimNum());
    return GRAPH_FAILED;
  }
  if (shape_shape.GetDim(0) < 2) {
    OP_LOGE(TbeGetName(op).c_str(), "the num of input [shape] should be greater than 2, but got %lu.",
            shape_shape.GetDim(0));
    return GRAPH_FAILED;
  }
  Tensor shape_tensor;
  if (op.GetInputConstData("shape", shape_tensor) != GRAPH_SUCCESS) {
    OP_LOGE(TbeGetName(op).c_str(), "failed to get the tensor of input [shape]");
    return GRAPH_FAILED;
  }
  int64_t *shape_data = reinterpret_cast<int64_t *>(shape_tensor.GetData());
  if (shape_data == nullptr) {
    OP_LOGE(TbeGetName(op).c_str(), "failed to get the data of input [shape]");
    return GRAPH_FAILED;
  }
  int64_t batch_size = shape_data[0];
  std::vector<string> name_vec = {"mean", "stdevs", "min", "max"};
  std::vector<Shape> shape_vec = {mean_shape, stdevs_shape, min_shape, max_shape};
  for (size_t i = 0; i < name_vec.size(); i++) {
    if (shape_vec[i].GetDimNum() > 1) {
      OP_LOGE(TbeGetName(op).c_str(), "the dimensions of input [%s] should be at most 1-D, but got %lu-D.",
              name_vec[i].c_str(), shape_shape.GetDim(0));
    }
    if (shape_vec[i].GetDimNum() == 1) {
      if (!(shape_vec[i].GetDim(0) == 1 || shape_vec[i].GetDim(0) == batch_size)) {
        OP_LOGE(TbeGetName(op).c_str(), "the dimensions of input [%s] must be 0-D, or [%s].shape == (%lu, ), but got (%lu, ).",
                name_vec[i].c_str(), name_vec[i].c_str(), batch_size, shape_vec[i].GetDim(0));
      }
    }
  }

  return GRAPH_SUCCESS;
}

CUST_IMPLEMT_INFERFUNC(ParameterizedTruncatedNormal, ParameterizedTruncatedNormalInfer) {
  DataType mean_type = op.GetInputDescByName("mean").GetDataType();
  Shape shape_shape = op.GetInputDescByName("shape").GetShape();
  TensorDesc y_desc = op.GetOutputDescByName("y");

  // set output type
  y_desc.SetDataType(mean_type);

  // set output shape
  Tensor shape_tensor;
  if (op.GetInputConstData("shape", shape_tensor) != GRAPH_SUCCESS) {
    OP_LOGE(TbeGetName(op).c_str(), "failed to get the tensor of input [shape]");
    return GRAPH_FAILED;
  }
  int64_t *shape_data = reinterpret_cast<int64_t *>(shape_tensor.GetData());
  if (shape_data == nullptr) {
    OP_LOGE(TbeGetName(op).c_str(), "failed to get the data of input [shape]");
    return GRAPH_FAILED;
  }
  auto shape_data_num = shape_shape.GetDim(0);
  std::vector<int64_t> y_shape(shape_data_num);
  for (int64_t i = 0; i < shape_data_num; ++i) {
    y_shape[i] = shape_data[i];
  }
  y_desc.SetShape(Shape(y_shape));

  // update output
  if (op.UpdateOutputDesc("y", y_desc) != GRAPH_SUCCESS) {
    OP_LOGE(TbeGetName(op).c_str(), "failed to update output desc");
    return GRAPH_FAILED;
  }

  return GRAPH_SUCCESS;
}

CUST_VERIFY_FUNC_REG(ParameterizedTruncatedNormal, ParameterizedTruncatedNormalVerify);
CUST_INFER_FUNC_REG(ParameterizedTruncatedNormal, ParameterizedTruncatedNormalInfer);
// ---------------ParameterizedTruncatedNormal End---------------


// ---------------RandomCategorical-------------------
CUST_IMPLEMT_VERIFIER(RandomCategorical, RandomCategoricalVerify) {
  DataType logits_type = op.GetInputDescByName("logits").GetDataType();
  DataType num_sample_type = op.GetInputDescByName("num_sample").GetDataType();
  DataType seed_type = op.GetInputDescByName("seed").GetDataType();
  DataType counts_type = op.GetInputDescByName("counts").GetDataType();
  DataType states_type = op.GetInputDescByName("states").GetDataType();
  Shape logits_shape = op.GetInputDescByName("logits").GetShape();

  if (num_sample_type != seed_type) {
    OP_LOGE(TbeGetName(op).c_str(), "Data type of attributes [num_sample |seed] is not the same!");
    return GRAPH_FAILED;
  }

  // verify input type
  if ((logits_type != DT_FLOAT16) && (logits_type != DT_FLOAT) && (logits_type != DT_DOUBLE)) {
    OP_LOGE(TbeGetName(op).c_str(), "the data type of input [logits] should be in [DT_FLOAT16, DT_FLOAT, DT_DOUBLE].");
    return GRAPH_FAILED;
  }
  if ((num_sample_type != DT_INT32) && (num_sample_type != DT_INT64)) {
    OP_LOGE(TbeGetName(op).c_str(), "the data type of input [num_sample] should be in [DT_INT32, DT_INT64].");
    return GRAPH_FAILED;
  }
  if ((seed_type != DT_INT32) && (seed_type != DT_INT64)) {
    OP_LOGE(TbeGetName(op).c_str(), "the data type of input [seed] should be in [DT_INT32, DT_INT64].");
    return GRAPH_FAILED;
  }
  if (counts_type != DT_UINT64) {
    OP_LOGE(TbeGetName(op).c_str(), "the data type of input [counts] should be in [DT_UINT64], but got %d.", counts_type);
    return GRAPH_FAILED;
  }
  if (states_type != DT_UINT64) {
    OP_LOGE(TbeGetName(op).c_str(), "the data type of input [states] should be in [DT_UINT64], but got %d.", states_type);
    return GRAPH_FAILED;
  }

  // verify input shape
  if (logits_shape.GetDimNum() != 2) {
    OP_LOGE(TbeGetName(op).c_str(), "the dimensions of input [logits] should be 2-D, but got %lu-D.",
            logits_shape.GetDimNum());
    return GRAPH_FAILED;
  }

  return GRAPH_SUCCESS;
}

CUST_IMPLEMT_INFERFUNC(RandomCategorical, RandomCategoricalInfer) {
  TensorDesc logits_desc = op.GetInputDescByName("logits");
  TensorDesc num_sample_desc = op.GetInputDescByName("num_sample");
  Shape logits_shape = logits_desc.GetShape();
  TensorDesc output_desc = op.GetOutputDescByName("output");

  // set output type
  ge::DataType dtype;
  if (op.GetAttr("dtype", dtype) == GRAPH_SUCCESS) {
    output_desc.SetDataType(dtype);
  } else {
    OP_LOGW(TbeGetName(op).c_str(), "get attr [dtype] failed.");
    output_desc.SetDataType(DT_INT64);
  }

  // set output shape
  std::vector<int64_t> output_shape;
  Tensor num_sample_tensor;
  if (op.GetInputConstData("num_sample", num_sample_tensor) != GRAPH_SUCCESS) {
    OP_LOGE(TbeGetName(op).c_str(), "failed to get the tensor of input [num_sample]");
    return GRAPH_FAILED;
  }
  int64_t *num_sample_data = reinterpret_cast<int64_t *>(num_sample_tensor.GetData());
  if (num_sample_data == nullptr) {
    OP_LOGE(TbeGetName(op).c_str(), "failed to get the data of input [num_sample]");
    return GRAPH_FAILED;
  }
  output_shape.push_back(logits_shape.GetDim(0));
  output_shape.push_back(num_sample_data[0]);
  output_desc.SetShape(Shape(output_shape));

  // update output
  if (op.UpdateOutputDesc("output", output_desc) != GRAPH_SUCCESS) {
    OP_LOGE(TbeGetName(op).c_str(), "failed to update output desc");
    return GRAPH_FAILED;
  }

  return GRAPH_SUCCESS;
}

CUST_VERIFY_FUNC_REG(RandomCategorical, RandomCategoricalVerify);
CUST_INFER_FUNC_REG(RandomCategorical, RandomCategoricalInfer);
// ---------------RandomCategorical End---------------


// ---------------RandomChoiceWithMask-------------------
CUST_IMPLEMT_VERIFIER(RandomChoiceWithMask, RandomChoiceWithMaskVerify) {
  DataType x_type = op.GetInputDescByName("x").GetDataType();
  DataType counts_type = op.GetInputDescByName("counts").GetDataType();
  DataType states_type = op.GetInputDescByName("states").GetDataType();
  Shape x_shape = op.GetInputDescByName("x").GetShape();

  // verify input type
  if (x_type != DT_BOOL) {
    OP_LOGE(TbeGetName(op).c_str(), "the data type of input [x] should be in [DT_BOOL].");
    return GRAPH_FAILED;
  }
  if (counts_type != DT_UINT64) {
    OP_LOGE(TbeGetName(op).c_str(), "the data type of input [counts] should be in [DT_UINT64], but got %d.", counts_type);
    return GRAPH_FAILED;
  }
  if (states_type != DT_UINT64) {
    OP_LOGE(TbeGetName(op).c_str(), "the data type of input [states] should be in [DT_UINT64], but got %d.", states_type);
    return GRAPH_FAILED;
  }

  // verify input shape
  const size_t x_rank_max = 5;
  const size_t x_rank_min = 1;
  if (x_shape.GetDimNum() < x_rank_min || x_shape.GetDimNum() > x_rank_max) {
    OP_LOGE(TbeGetName(op).c_str(), "the dimensions of input [x] be greater than or equal to 1-D and less than or equal to 5-D, but got %lu-D.",
            x_shape.GetDimNum());
    return GRAPH_FAILED;
  }

  return GRAPH_SUCCESS;
}

CUST_IMPLEMT_INFERFUNC(RandomChoiceWithMask, RandomChoiceWithMaskInfer) {
  TensorDesc x_desc = op.GetInputDescByName("x");
  Shape x_shape = x_desc.GetShape();
  TensorDesc index_desc = op.GetOutputDescByName("index");
  TensorDesc mask_desc = op.GetOutputDescByName("mask");

  // set output type
  index_desc.SetDataType(DT_INT32);
  mask_desc.SetDataType(DT_BOOL);

  // set output shape
  int64_t count;
  if (op.GetAttr("count", count) != GRAPH_SUCCESS) {
    OP_LOGW(TbeGetName(op).c_str(), "get attr [count] failed.");
    count = 256;
  }
  std::vector<int64_t> output_shape;
  output_shape.push_back(count);
  mask_desc.SetShape(Shape(output_shape));
  output_shape.push_back(x_shape.GetDimNum());
  index_desc.SetShape(Shape(output_shape));

  // update output
  if (op.UpdateOutputDesc("index", index_desc) != GRAPH_SUCCESS) {
    OP_LOGE(TbeGetName(op).c_str(), "failed to update output [index] desc");
    return GRAPH_FAILED;
  }
  if (op.UpdateOutputDesc("mask", mask_desc) != GRAPH_SUCCESS) {
    OP_LOGE(TbeGetName(op).c_str(), "failed to update output [mask] desc");
    return GRAPH_FAILED;
  }

  return GRAPH_SUCCESS;
}

CUST_VERIFY_FUNC_REG(RandomChoiceWithMask, RandomChoiceWithMaskVerify);
CUST_INFER_FUNC_REG(RandomChoiceWithMask, RandomChoiceWithMaskInfer);
// ---------------RandomChoiceWithMask End---------------


// ---------------RandomPoisson-------------------
CUST_IMPLEMT_VERIFIER(RandomPoisson, RandomPoissonVerify) {
  DataType shape_type = op.GetInputDescByName("shape").GetDataType();
  DataType rate_type = op.GetInputDescByName("rate").GetDataType();
  DataType counts_type = op.GetInputDescByName("counts").GetDataType();
  DataType states_type = op.GetInputDescByName("states").GetDataType();
  Shape shape_shape = op.GetInputDescByName("shape").GetShape();

  // verify input type
  if ((shape_type != DT_INT32) && (shape_type != DT_INT64)) {
    OP_LOGE(TbeGetName(op).c_str(), "the data type of input [shape] should be in [DT_INT32, DT_INT64].");
    return GRAPH_FAILED;
  }
  if ((rate_type != DT_FLOAT16) && (rate_type != DT_FLOAT) && (rate_type != DT_DOUBLE) && (rate_type != DT_INT32) && (rate_type != DT_INT64)) {
    OP_LOGE(TbeGetName(op).c_str(), "the data type of input [rate] should be in [DT_FLOAT16, DT_FLOAT, DT_DOUBLE, DT_INT32, DT_INT64].");
    return GRAPH_FAILED;
  }
  if (counts_type != DT_UINT64) {
    OP_LOGE(TbeGetName(op).c_str(), "the data type of input [counts] should be in [DT_UINT64], but got %d.", counts_type);
    return GRAPH_FAILED;
  }
  if (states_type != DT_UINT64) {
    OP_LOGE(TbeGetName(op).c_str(), "the data type of input [states] should be in [DT_UINT64], but got %d.", states_type);
    return GRAPH_FAILED;
  }

  // verify input shape
  if (shape_shape.GetDimNum() != 1) {
    OP_LOGE(TbeGetName(op).c_str(), "the dimensions of input [shape] should be 1-D, but got %lu-D.",
            shape_shape.GetDimNum());
    return GRAPH_FAILED;
  }

  return GRAPH_SUCCESS;
}

CUST_IMPLEMT_INFERFUNC(RandomPoisson, RandomPoissonInfer) {
  Shape shape_shape = op.GetInputDescByName("shape").GetShape();
  Shape rate_shape = op.GetInputDescByName("rate").GetShape();
  TensorDesc output_desc = op.GetOutputDescByName("output");

  // set output type
  ge::DataType dtype;
  if (op.GetAttr("dtype", dtype) == GRAPH_SUCCESS) {
    output_desc.SetDataType(dtype);
  } else {
    OP_LOGW(TbeGetName(op).c_str(), "get attr [dtype] failed.");
    output_desc.SetDataType(DT_INT64);
  }

  // set output shape
  Tensor shape_tensor;
  if (op.GetInputConstData("shape", shape_tensor) != GRAPH_SUCCESS) {
    OP_LOGE(TbeGetName(op).c_str(), "failed to get the tensor of input [shape]");
    return GRAPH_FAILED;
  }
  int64_t *shape_data = reinterpret_cast<int64_t *>(shape_tensor.GetData());
  if (shape_data == nullptr) {
    OP_LOGE(TbeGetName(op).c_str(), "failed to get the data of input [shape]");
    return GRAPH_FAILED;
  }
  auto shape_data_num = shape_shape.GetDim(0);
  std::vector<int64_t> output_shape;
  for (int64_t i = 0; i < shape_data_num; ++i) {
    output_shape.push_back(shape_data[i]);
  }
  for (uint64_t j = 0; j < rate_shape.GetDimNum(); ++j) {
    output_shape.push_back(rate_shape.GetDim(j));
  }
  output_desc.SetShape(Shape(output_shape));

  // update output
  if (op.UpdateOutputDesc("output", output_desc) != GRAPH_SUCCESS) {
    OP_LOGE(TbeGetName(op).c_str(), "failed to update output desc");
    return GRAPH_FAILED;
  }

  return GRAPH_SUCCESS;
}

CUST_VERIFY_FUNC_REG(RandomPoisson, RandomPoissonVerify);
CUST_INFER_FUNC_REG(RandomPoisson, RandomPoissonInfer);
// ---------------RandomPoisson End---------------


// ---------------RandomShuffle-------------------
CUST_IMPLEMT_VERIFIER(RandomShuffle, RandomShuffleVerify) {
  DataType x_type = op.GetInputDescByName("x").GetDataType();
  DataType counts_type = op.GetInputDescByName("counts").GetDataType();
  DataType states_type = op.GetInputDescByName("states").GetDataType();
  bool validXType = (x_type != DT_BOOL) && (x_type != DT_INT8) && (x_type != DT_INT16) && (x_type != DT_INT32) && (x_type != DT_INT64) && (x_type != DT_UINT8) && (x_type != DT_UINT16) && (x_type != DT_UINT32) && (x_type != DT_UINT64) && (x_type != DT_FLOAT16) && (x_type != DT_FLOAT) && (x_type != DT_DOUBLE) && (x_type != DT_COMPLEX64) && (x_type != DT_COMPLEX128);
  bool validCountsType = (counts_type != DT_UINT64);
  bool validStatesType = (states_type != DT_UINT64);

  // verify input type
  if (validXType || validCountsType || validStatesType) {
    OP_LOGE(TbeGetName(op).c_str(), "Data type of some input is wrong!");
    return GRAPH_FAILED;
  }

  if ((x_type != DT_BOOL) && (x_type != DT_INT8) && (x_type != DT_INT16) && (x_type != DT_INT32) && (x_type != DT_INT64) && (x_type != DT_UINT8) && (x_type != DT_UINT16) && (x_type != DT_UINT32) && (x_type != DT_UINT64) && (x_type != DT_FLOAT16) && (x_type != DT_FLOAT) && (x_type != DT_DOUBLE) && (x_type != DT_COMPLEX64) && (x_type != DT_COMPLEX128)) {
    OP_LOGE(TbeGetName(op).c_str(), "the data type of input [x] should be in [DT_BOOL, DT_INT8, DT_INT16, DT_INT32, DT_INT64, DT_UINT8, DT_UINT16, DT_UINT32, DT_UINT64, DT_FLOAT16, DT_FLOAT, DT_DOUBLE, DT_COMPLEX64, DT_COMPLEX128].");
    return GRAPH_FAILED;
  }
  if (counts_type != DT_UINT64) {
    OP_LOGE(TbeGetName(op).c_str(), "the data type of input [counts] should be in [DT_UINT64], but got %d.", counts_type);
    return GRAPH_FAILED;
  }
  if (states_type != DT_UINT64) {
    OP_LOGE(TbeGetName(op).c_str(), "the data type of input [states] should be in [DT_UINT64], but got %d.", states_type);
    return GRAPH_FAILED;
  }

  return GRAPH_SUCCESS;
}

CUST_IMPLEMT_INFERFUNC(RandomShuffle, RandomShuffleInfer) {
  DataType x_type = op.GetInputDescByName("x").GetDataType();
  Shape x_shape = op.GetInputDescByName("x").GetShape();
  TensorDesc y_desc = op.GetOutputDescByName("y");

  // set output type
  y_desc.SetDataType(x_type);

  // set output shape
  std::vector<int64_t> y_shape;
  for (uint64_t j = 0; j < x_shape.GetDimNum(); ++j) {
    y_shape.push_back(x_shape.GetDim(j));
  }
  y_desc.SetShape(Shape(y_shape));

  // update output
  if (op.UpdateOutputDesc("y", y_desc) != GRAPH_SUCCESS) {
    OP_LOGE(TbeGetName(op).c_str(), "failed to update output desc");
    return GRAPH_FAILED;
  }

  return GRAPH_SUCCESS;
}

CUST_VERIFY_FUNC_REG(RandomShuffle, RandomShuffleVerify);
CUST_INFER_FUNC_REG(RandomShuffle, RandomShuffleInfer);
// ---------------RandomShuffle End---------------


// ---------------StandardLaplace-------------------
CUST_IMPLEMT_VERIFIER(StandardLaplace, StandardLaplaceVerify) {
  DataType shape_type = op.GetInputDescByName("shape").GetDataType();
  DataType counts_type = op.GetInputDescByName("counts").GetDataType();
  DataType states_type = op.GetInputDescByName("states").GetDataType();
  Shape shape_shape = op.GetInputDescByName("shape").GetShape();

  // verify input type
  if ((shape_type != DT_INT32) && (shape_type != DT_INT64)) {
    OP_LOGE(TbeGetName(op).c_str(), "the data type of input [shape] should be in [DT_INT32, DT_INT64].");
    return GRAPH_FAILED;
  }
  if (counts_type != DT_UINT64) {
    OP_LOGE(TbeGetName(op).c_str(), "the data type of input [counts] should be in [DT_UINT64], but got %d.", counts_type);
    return GRAPH_FAILED;
  }
  if (states_type != DT_UINT64) {
    OP_LOGE(TbeGetName(op).c_str(), "the data type of input [states] should be in [DT_UINT64], but got %d.", states_type);
    return GRAPH_FAILED;
  }

  // verify input shape
  if (shape_shape.GetDimNum() != 1) {
    OP_LOGE(TbeGetName(op).c_str(), "the dimensions of input [shape] should be 1-D, but got %lu-D.",
            shape_shape.GetDimNum());
    return GRAPH_FAILED;
  }

  return GRAPH_SUCCESS;
}

CUST_IMPLEMT_INFERFUNC(StandardLaplace, StandardLaplaceInfer) {
  Shape shape_shape = op.GetInputDescByName("shape").GetShape();
  TensorDesc output_desc = op.GetOutputDescByName("output");

  // set output type
  output_desc.SetDataType(DT_FLOAT);

  // set output shape
  Tensor shape_tensor;
  if (op.GetInputConstData("shape", shape_tensor) != GRAPH_SUCCESS) {
    OP_LOGE(TbeGetName(op).c_str(), "failed to get the tensor of input [shape]");
    return GRAPH_FAILED;
  }
  int64_t *shape_data = reinterpret_cast<int64_t *>(shape_tensor.GetData());
  if (shape_data == nullptr) {
    OP_LOGE(TbeGetName(op).c_str(), "failed to get the data of input [shape]");
    return GRAPH_FAILED;
  }
  auto shape_data_num = shape_shape.GetDim(0);
  std::vector<int64_t> output_shape;
  for (int64_t i = 0; i < shape_data_num; ++i) {
    output_shape.push_back(shape_data[i]);
  }
  output_desc.SetShape(Shape(output_shape));

  // update output
  if (op.UpdateOutputDesc("output", output_desc) != GRAPH_SUCCESS) {
    OP_LOGE(TbeGetName(op).c_str(), "failed to update output desc");
    return GRAPH_FAILED;
  }

  return GRAPH_SUCCESS;
}

CUST_VERIFY_FUNC_REG(StandardLaplace, StandardLaplaceVerify);
CUST_INFER_FUNC_REG(StandardLaplace, StandardLaplaceInfer);
// ---------------StandardLaplace End---------------


// ---------------StandardNormal-------------------
CUST_IMPLEMT_VERIFIER(StandardNormal, StandardNormalVerify) {
  DataType shape_type = op.GetInputDescByName("shape").GetDataType();
  DataType counts_type = op.GetInputDescByName("counts").GetDataType();
  DataType states_type = op.GetInputDescByName("states").GetDataType();
  Shape shape_shape = op.GetInputDescByName("shape").GetShape();

  // verify input type
  if ((shape_type != DT_INT32) && (shape_type != DT_INT64)) {
    OP_LOGE(TbeGetName(op).c_str(), "the data type of input [shape] should be in [DT_INT32, DT_INT64].");
    return GRAPH_FAILED;
  }
  if (counts_type != DT_UINT64) {
    OP_LOGE(TbeGetName(op).c_str(), "the data type of input [counts] should be in [DT_UINT64], but got %d.", counts_type);
    return GRAPH_FAILED;
  }
  if (states_type != DT_UINT64) {
    OP_LOGE(TbeGetName(op).c_str(), "the data type of input [states] should be in [DT_UINT64], but got %d.", states_type);
    return GRAPH_FAILED;
  }

  // verify input shape
  if (shape_shape.GetDimNum() != 1) {
    OP_LOGE(TbeGetName(op).c_str(), "the dimensions of input [shape] should be 1-D, but got %lu-D.",
            shape_shape.GetDimNum());
    return GRAPH_FAILED;
  }

  return GRAPH_SUCCESS;
}

CUST_IMPLEMT_INFERFUNC(StandardNormal, StandardNormalInfer) {
  Shape shape_shape = op.GetInputDescByName("shape").GetShape();
  TensorDesc output_desc = op.GetOutputDescByName("output");

  // set output type
  output_desc.SetDataType(DT_FLOAT);

  // set output shape
  Tensor shape_tensor;
  if (op.GetInputConstData("shape", shape_tensor) != GRAPH_SUCCESS) {
    OP_LOGE(TbeGetName(op).c_str(), "failed to get the tensor of input [shape]");
    return GRAPH_FAILED;
  }
  int64_t *shape_data = reinterpret_cast<int64_t *>(shape_tensor.GetData());
  if (shape_data == nullptr) {
    OP_LOGE(TbeGetName(op).c_str(), "failed to get the data of input [shape]");
    return GRAPH_FAILED;
  }
  auto shape_data_num = shape_shape.GetDim(0);
  std::vector<int64_t> output_shape;
  for (int64_t i = 0; i < shape_data_num; ++i) {
    output_shape.push_back(shape_data[i]);
  }
  output_desc.SetShape(Shape(output_shape));

  // update output
  if (op.UpdateOutputDesc("output", output_desc) != GRAPH_SUCCESS) {
    OP_LOGE(TbeGetName(op).c_str(), "failed to update output desc");
    return GRAPH_FAILED;
  }

  return GRAPH_SUCCESS;
}

CUST_VERIFY_FUNC_REG(StandardNormal, StandardNormalVerify);
CUST_INFER_FUNC_REG(StandardNormal, StandardNormalInfer);
// ---------------StandardNormal End---------------


// ---------------TruncatedNormal-------------------
CUST_IMPLEMT_VERIFIER(TruncatedNormal, TruncatedNormalVerify) {
  DataType shape_type = op.GetInputDescByName("shape").GetDataType();
  DataType counts_type = op.GetInputDescByName("counts").GetDataType();
  DataType states_type = op.GetInputDescByName("states").GetDataType();
  Shape shape_shape = op.GetInputDescByName("shape").GetShape();

  // verify input type
  if ((shape_type != DT_INT32) && (shape_type != DT_INT64)) {
    OP_LOGE(TbeGetName(op).c_str(), "the data type of input [shape] should be in [DT_INT32, DT_INT64].");
    return GRAPH_FAILED;
  }
  if (counts_type != DT_UINT64) {
    OP_LOGE(TbeGetName(op).c_str(), "the data type of input [counts] should be in [DT_UINT64], but got %d.", counts_type);
    return GRAPH_FAILED;
  }
  if (states_type != DT_UINT64) {
    OP_LOGE(TbeGetName(op).c_str(), "the data type of input [states] should be in [DT_UINT64], but got %d.", states_type);
    return GRAPH_FAILED;
  }

  // verify input shape
  if (shape_shape.GetDimNum() != 1) {
    OP_LOGE(TbeGetName(op).c_str(), "the dimensions of input [shape] should be 1-D, but got %lu-D.",
            shape_shape.GetDimNum());
    return GRAPH_FAILED;
  }

  return GRAPH_SUCCESS;
}

CUST_IMPLEMT_INFERFUNC(TruncatedNormal, TruncatedNormalInfer) {
  Shape shape_shape = op.GetInputDescByName("shape").GetShape();
  TensorDesc output_desc = op.GetOutputDescByName("output");

  // set output type
  ge::DataType dtype;
  if (op.GetAttr("dtype", dtype) == GRAPH_SUCCESS) {
    output_desc.SetDataType(dtype);
  } else {
    OP_LOGW(TbeGetName(op).c_str(), "get attr [dtype] failed.");
    output_desc.SetDataType(DT_FLOAT);
  }

  // set output shape
  Tensor shape_tensor;
  if (op.GetInputConstData("shape", shape_tensor) != GRAPH_SUCCESS) {
    OP_LOGE(TbeGetName(op).c_str(), "failed to get the tensor of input [shape]");
    return GRAPH_FAILED;
  }
  int64_t *shape_data = reinterpret_cast<int64_t *>(shape_tensor.GetData());
  if (shape_data == nullptr) {
    OP_LOGE(TbeGetName(op).c_str(), "failed to get the data of input [shape]");
    return GRAPH_FAILED;
  }
  auto shape_data_num = shape_shape.GetDim(0);
  std::vector<int64_t> output_shape;
  for (int64_t i = 0; i < shape_data_num; ++i) {
    output_shape.push_back(shape_data[i]);
  }
  output_desc.SetShape(Shape(output_shape));

  // update output
  if (op.UpdateOutputDesc("output", output_desc) != GRAPH_SUCCESS) {
    OP_LOGE(TbeGetName(op).c_str(), "failed to update output desc");
    return GRAPH_FAILED;
  }

  return GRAPH_SUCCESS;
}

CUST_VERIFY_FUNC_REG(TruncatedNormal, TruncatedNormalVerify);
CUST_INFER_FUNC_REG(TruncatedNormal, TruncatedNormalInfer);
// ---------------TruncatedNormal End---------------


// ---------------Uniform-------------------
CUST_IMPLEMT_VERIFIER(Uniform, UniformVerify) {
  DataType x_type = op.GetInputDescByName("x").GetDataType();
  DataType counts_type = op.GetInputDescByName("counts").GetDataType();
  DataType states_type = op.GetInputDescByName("states").GetDataType();

  // verify input type
  if ((x_type != DT_FLOAT) && (x_type != DT_DOUBLE)) {
    OP_LOGE(TbeGetName(op).c_str(), "the data type of input [x] should be in [DT_FLOAT, DT_DOUBLE].");
    return GRAPH_FAILED;
  }
  if (counts_type != DT_UINT64) {
    OP_LOGE(TbeGetName(op).c_str(), "the data type of input [counts] should be in [DT_UINT64], but got %d.", counts_type);
    return GRAPH_FAILED;
  }
  if (states_type != DT_UINT64) {
    OP_LOGE(TbeGetName(op).c_str(), "the data type of input [states] should be in [DT_UINT64], but got %d.", states_type);
    return GRAPH_FAILED;
  }

  return GRAPH_SUCCESS;
}

CUST_IMPLEMT_INFERFUNC(Uniform, UniformInfer) {
  DataType x_type = op.GetInputDescByName("x").GetDataType();
  Shape x_shape = op.GetInputDescByName("x").GetShape();
  TensorDesc y_desc = op.GetOutputDescByName("y");

  // set output type
  y_desc.SetDataType(x_type);

  // set output shape
  std::vector<int64_t> y_shape;
  for (uint64_t j = 0; j < x_shape.GetDimNum(); ++j) {
    y_shape.push_back(x_shape.GetDim(j));
  }
  y_desc.SetShape(Shape(y_shape));

  // update output
  if (op.UpdateOutputDesc("y", y_desc) != GRAPH_SUCCESS) {
    OP_LOGE(TbeGetName(op).c_str(), "failed to update output desc");
    return GRAPH_FAILED;
  }

  return GRAPH_SUCCESS;
}

CUST_VERIFY_FUNC_REG(Uniform, UniformVerify);
CUST_INFER_FUNC_REG(Uniform, UniformInfer);
// ---------------Uniform End---------------


// ---------------UniformInt-------------------
CUST_IMPLEMT_VERIFIER(UniformInt, UniformIntVerify) {
  DataType shape_type = op.GetInputDescByName("shape").GetDataType();
  DataType minval_type = op.GetInputDescByName("minval").GetDataType();
  DataType maxval_type = op.GetInputDescByName("maxval").GetDataType();
  DataType counts_type = op.GetInputDescByName("counts").GetDataType();
  DataType states_type = op.GetInputDescByName("states").GetDataType();

  // verify input type
  if (shape_type != DT_INT32) {
    OP_LOGE(TbeGetName(op).c_str(), "the data type of input [shape] should be in [DT_INT32].");
    return GRAPH_FAILED;
  }
  if (minval_type != DT_INT32) {
    OP_LOGE(TbeGetName(op).c_str(), "the data type of input [minval] should be in [DT_INT32].");
    return GRAPH_FAILED;
  }
  if (maxval_type != DT_INT32) {
    OP_LOGE(TbeGetName(op).c_str(), "the data type of input [maxval] should be in [DT_INT32].");
    return GRAPH_FAILED;
  }
  if (counts_type != DT_UINT64) {
    OP_LOGE(TbeGetName(op).c_str(), "the data type of input [counts] should be in [DT_UINT64], but got %d.", counts_type);
    return GRAPH_FAILED;
  }
  if (states_type != DT_UINT64) {
    OP_LOGE(TbeGetName(op).c_str(), "the data type of input [states] should be in [DT_UINT64], but got %d.", states_type);
    return GRAPH_FAILED;
  }

  return GRAPH_SUCCESS;
}

CUST_IMPLEMT_INFERFUNC(UniformInt, UniformIntInfer) {
  Shape shape_shape = op.GetInputDescByName("shape").GetShape();
  TensorDesc output_desc = op.GetOutputDescByName("output");

  // set output type
  output_desc.SetDataType(DT_INT32);

  // set output shape
  Tensor shape_tensor;
  if (op.GetInputConstData("shape", shape_tensor) != GRAPH_SUCCESS) {
    OP_LOGE(TbeGetName(op).c_str(), "failed to get the tensor of input [shape]");
    return GRAPH_FAILED;
  }
  int64_t *shape_data = reinterpret_cast<int64_t *>(shape_tensor.GetData());
  if (shape_data == nullptr) {
    OP_LOGE(TbeGetName(op).c_str(), "failed to get the data of input [shape]");
    return GRAPH_FAILED;
  }
  auto shape_data_num = shape_shape.GetDim(0);
  std::vector<int64_t> output_shape;
  for (int64_t i = 0; i < shape_data_num; ++i) {
    output_shape.push_back(shape_data[i]);
  }
  output_desc.SetShape(Shape(output_shape));

  // update output
  if (op.UpdateOutputDesc("output", output_desc) != GRAPH_SUCCESS) {
    OP_LOGE(TbeGetName(op).c_str(), "failed to update output desc");
    return GRAPH_FAILED;
  }

  return GRAPH_SUCCESS;
}

CUST_VERIFY_FUNC_REG(UniformInt, UniformIntVerify);
CUST_INFER_FUNC_REG(UniformInt, UniformIntInfer);
// ---------------UniformInt End---------------


// ---------------UniformReal-------------------
CUST_IMPLEMT_VERIFIER(UniformReal, UniformRealVerify) {
  DataType shape_type = op.GetInputDescByName("shape").GetDataType();
  DataType counts_type = op.GetInputDescByName("counts").GetDataType();
  DataType states_type = op.GetInputDescByName("states").GetDataType();

  // verify input type
  if (shape_type != DT_INT32) {
    OP_LOGE(TbeGetName(op).c_str(), "the data type of input [shape] should be in [DT_INT32].");
    return GRAPH_FAILED;
  }
  if (counts_type != DT_UINT64) {
    OP_LOGE(TbeGetName(op).c_str(), "the data type of input [counts] should be in [DT_UINT64], but got %d.", counts_type);
    return GRAPH_FAILED;
  }
  if (states_type != DT_UINT64) {
    OP_LOGE(TbeGetName(op).c_str(), "the data type of input [states] should be in [DT_UINT64], but got %d.", states_type);
    return GRAPH_FAILED;
  }

  return GRAPH_SUCCESS;
}

CUST_IMPLEMT_INFERFUNC(UniformReal, UniformRealInfer) {
  Shape shape_shape = op.GetInputDescByName("shape").GetShape();
  TensorDesc output_desc = op.GetOutputDescByName("output");

  // set output type
  output_desc.SetDataType(DT_INT32);

  // set output shape
  Tensor shape_tensor;
  if (op.GetInputConstData("shape", shape_tensor) != GRAPH_SUCCESS) {
    OP_LOGE(TbeGetName(op).c_str(), "failed to get the tensor of input [shape]");
    return GRAPH_FAILED;
  }
  int64_t *shape_data = reinterpret_cast<int64_t *>(shape_tensor.GetData());
  if (shape_data == nullptr) {
    OP_LOGE(TbeGetName(op).c_str(), "failed to get the data of input [shape]");
    return GRAPH_FAILED;
  }
  auto shape_data_num = shape_shape.GetDim(0);
  std::vector<int64_t> output_shape;
  for (int64_t i = 0; i < shape_data_num; ++i) {
    output_shape.push_back(shape_data[i]);
  }
  output_desc.SetShape(Shape(output_shape));

  // update output
  if (op.UpdateOutputDesc("output", output_desc) != GRAPH_SUCCESS) {
    OP_LOGE(TbeGetName(op).c_str(), "failed to update output desc");
    return GRAPH_FAILED;
  }

  return GRAPH_SUCCESS;
}

CUST_VERIFY_FUNC_REG(UniformReal, UniformRealVerify);
CUST_INFER_FUNC_REG(UniformReal, UniformRealInfer);
// ---------------UniformReal End---------------


// ---------------LogUniformCandidateSampler-------------------
CUST_IMPLEMT_VERIFIER(LogUniformCandidateSampler, LogUniformCandidateSamplerVerify) {
  DataType true_classes_type = op.GetInputDescByName("true_classes").GetDataType();
  DataType counts_type = op.GetInputDescByName("counts").GetDataType();
  DataType states_type = op.GetInputDescByName("states").GetDataType();
  Shape true_classes_shape = op.GetInputDescByName("true_classes").GetShape();

  // verify input type
  if (true_classes_type != DT_INT64) {
    OP_LOGE(TbeGetName(op).c_str(), "the data type of input [true_classes] should be in [DT_INT64].");
    return GRAPH_FAILED;
  }
  if (counts_type != DT_UINT64) {
    OP_LOGE(TbeGetName(op).c_str(), "the data type of input [counts] should be in [DT_UINT64], but got %d.", counts_type);
    return GRAPH_FAILED;
  }
  if (states_type != DT_UINT64) {
    OP_LOGE(TbeGetName(op).c_str(), "the data type of input [states] should be in [DT_UINT64], but got %d.", states_type);
    return GRAPH_FAILED;
  }

  // verify input shape
  if (true_classes_shape.GetDimNum() != 2) {
    OP_LOGE(TbeGetName(op).c_str(), "the dimensions of input [true_classes] should be 2-D, but got %lu-D.",
            true_classes_shape.GetDimNum());
    return GRAPH_FAILED;
  }

  return GRAPH_SUCCESS;
}

CUST_IMPLEMT_INFERFUNC(LogUniformCandidateSampler, LogUniformCandidateSamplerInfer) {
  Shape true_classes_shape = op.GetInputDescByName("true_classes").GetShape();
  TensorDesc sampled_candidates_desc = op.GetOutputDescByName("sampled_candidates");
  TensorDesc true_expected_count_desc = op.GetOutputDescByName("true_expected_count");
  TensorDesc sampled_expected_count_desc = op.GetOutputDescByName("sampled_expected_count");

  // set output type
  sampled_candidates_desc.SetDataType(DT_INT64);
  true_expected_count_desc.SetDataType(DT_FLOAT);
  sampled_expected_count_desc.SetDataType(DT_FLOAT);

  // set output shape
  std::vector<int64_t> true_expected_count_shape;
  for (uint64_t j = 0; j < true_classes_shape.GetDimNum(); ++j) {
    true_expected_count_shape.push_back(true_classes_shape.GetDim(j));
  }
  true_expected_count_desc.SetShape(Shape(true_expected_count_shape));

  int64_t num_sampled;
  if (op.GetAttr("num_sampled", num_sampled) != GRAPH_SUCCESS) {
    OP_LOGW(TbeGetName(op).c_str(), "get attr [num_sampled] failed.");
    num_sampled = 5;
  }  

  std::vector<int64_t> sampled_shape;
  sampled_shape.push_back(num_sampled);
  sampled_candidates_desc.SetShape(Shape(sampled_shape));
  sampled_expected_count_desc.SetShape(Shape(sampled_shape));

  // update output
  if (op.UpdateOutputDesc("sampled_candidates", sampled_candidates_desc) != GRAPH_SUCCESS) {
    OP_LOGE(TbeGetName(op).c_str(), "failed to update output [sampled_candidates] desc");
    return GRAPH_FAILED;
  }
  if (op.UpdateOutputDesc("true_expected_count", true_expected_count_desc) != GRAPH_SUCCESS) {
    OP_LOGE(TbeGetName(op).c_str(), "failed to update output [true_expected_count] desc");
    return GRAPH_FAILED;
  }
  if (op.UpdateOutputDesc("sampled_expected_count", sampled_expected_count_desc) != GRAPH_SUCCESS) {
    OP_LOGE(TbeGetName(op).c_str(), "failed to update output [sampled_expected_count] desc");
    return GRAPH_FAILED;
  }

  return GRAPH_SUCCESS;
}

CUST_VERIFY_FUNC_REG(LogUniformCandidateSampler, LogUniformCandidateSamplerVerify);
CUST_INFER_FUNC_REG(LogUniformCandidateSampler, LogUniformCandidateSamplerInfer);
// ---------------LogUniformCandidateSampler End---------------


// ---------------UniformCandidateSampler-------------------
CUST_IMPLEMT_VERIFIER(UniformCandidateSampler, UniformCandidateSamplerVerify) {
  DataType true_classes_type = op.GetInputDescByName("true_classes").GetDataType();
  DataType counts_type = op.GetInputDescByName("counts").GetDataType();
  DataType states_type = op.GetInputDescByName("states").GetDataType();
  Shape true_classes_shape = op.GetInputDescByName("true_classes").GetShape();

  // verify input type
  if ((true_classes_type != DT_INT32) && (true_classes_type != DT_INT64)) {
    OP_LOGE(TbeGetName(op).c_str(), "the data type of input [true_classes] should be in [DT_INT32, DT_INT64].");
    return GRAPH_FAILED;
  }
  if (counts_type != DT_UINT64) {
    OP_LOGE(TbeGetName(op).c_str(), "the data type of input [counts] should be in [DT_UINT64], but got %d.", counts_type);
    return GRAPH_FAILED;
  }
  if (states_type != DT_UINT64) {
    OP_LOGE(TbeGetName(op).c_str(), "the data type of input [states] should be in [DT_UINT64], but got %d.", states_type);
    return GRAPH_FAILED;
  }

  // verify input shape
  if (true_classes_shape.GetDimNum() != 2) {
    OP_LOGE(TbeGetName(op).c_str(), "the dimensions of input [true_classes] should be 2-D, but got %lu-D.",
            true_classes_shape.GetDimNum());
    return GRAPH_FAILED;
  }

  return GRAPH_SUCCESS;
}

CUST_IMPLEMT_INFERFUNC(UniformCandidateSampler, UniformCandidateSamplerInfer) {
  Shape true_classes_shape = op.GetInputDescByName("true_classes").GetShape();
  TensorDesc sampled_candidates_desc = op.GetOutputDescByName("sampled_candidates");
  TensorDesc true_expected_count_desc = op.GetOutputDescByName("true_expected_count");
  TensorDesc sampled_expected_count_desc = op.GetOutputDescByName("sampled_expected_count");

  // set output type
  sampled_candidates_desc.SetDataType(DT_INT64);
  true_expected_count_desc.SetDataType(DT_FLOAT);
  sampled_expected_count_desc.SetDataType(DT_FLOAT);

  // set output shape
  std::vector<int64_t> true_expected_count_shape;
  for (uint64_t j = 0; j < true_classes_shape.GetDimNum(); ++j) {
    true_expected_count_shape.push_back(true_classes_shape.GetDim(j));
  }
  true_expected_count_desc.SetShape(Shape(true_expected_count_shape));

  int64_t num_sampled;
  if (op.GetAttr("num_sampled", num_sampled) != GRAPH_SUCCESS) {
    OP_LOGW(TbeGetName(op).c_str(), "get attr [num_sampled] failed.");
    num_sampled = 5;
  }  

  std::vector<int64_t> sampled_shape;
  sampled_shape.push_back(num_sampled);
  sampled_candidates_desc.SetShape(Shape(sampled_shape));
  sampled_expected_count_desc.SetShape(Shape(sampled_shape));

  // update output
  if (op.UpdateOutputDesc("sampled_candidates", sampled_candidates_desc) != GRAPH_SUCCESS) {
    OP_LOGE(TbeGetName(op).c_str(), "failed to update output [sampled_candidates] desc");
    return GRAPH_FAILED;
  }
  if (op.UpdateOutputDesc("true_expected_count", true_expected_count_desc) != GRAPH_SUCCESS) {
    OP_LOGE(TbeGetName(op).c_str(), "failed to update output [true_expected_count] desc");
    return GRAPH_FAILED;
  }
  if (op.UpdateOutputDesc("sampled_expected_count", sampled_expected_count_desc) != GRAPH_SUCCESS) {
    OP_LOGE(TbeGetName(op).c_str(), "failed to update output [sampled_expected_count] desc");
    return GRAPH_FAILED;
  }

  return GRAPH_SUCCESS;
}

CUST_VERIFY_FUNC_REG(UniformCandidateSampler, UniformCandidateSamplerVerify);
CUST_INFER_FUNC_REG(UniformCandidateSampler, UniformCandidateSamplerInfer);
// ---------------UniformCandidateSampler End---------------
}  // namespace ge
