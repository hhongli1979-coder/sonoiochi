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

#ifndef MINDSPORE_CCSRC_GRAPH_IR_CUSTOM_OP_PROTO_CUST_RANDOM_OPS_H_
#define MINDSPORE_CCSRC_GRAPH_IR_CUSTOM_OP_PROTO_CUST_RANDOM_OPS_H_

#include "graph/operator.h"
#include "graph/operator_reg.h"
#include "transform/graph_ir/custom_op_proto/op_proto_macro.h"

/* clang-format off */

namespace ge {
REG_CUST_OP(LogNormalReverse)
  .INPUT(input, TensorType({DT_FLOAT, DT_FLOAT16}))
  .OUTPUT(output, TensorType({DT_FLOAT, DT_FLOAT16}))
  .REQUIRED_ATTR(mean, Float)
  .REQUIRED_ATTR(std, Float)
  .CUST_OP_END_FACTORY_REG(LogNormalReverse)

REG_CUST_OP(Dropout2D)
  .INPUT(x, TensorType({DT_BOOL, DT_DOUBLE, DT_FLOAT, DT_FLOAT16, DT_INT16, DT_INT32, DT_INT64, DT_INT8,
                        DT_UINT16, DT_UINT32, DT_UINT64, DT_UINT8}))
  .OUTPUT(y, TensorType({DT_BOOL, DT_DOUBLE, DT_FLOAT, DT_FLOAT16, DT_INT16, DT_INT32, DT_INT64, DT_INT8,
                         DT_UINT16, DT_UINT32, DT_UINT64, DT_UINT8}))
  .OUTPUT(mask, TensorType({DT_BOOL}))
  .REQUIRED_ATTR(keep_prob, Float)
  .CUST_OP_END_FACTORY_REG(Dropout2D)

REG_CUST_OP(DropoutGenMask)
  .INPUT(shape, TensorType({DT_INT32, DT_INT64}))
  .INPUT(prob, TensorType({DT_FLOAT16, DT_FLOAT}))
  .INPUT(offset1, TensorType({DT_UINT64}))
  .INPUT(offset2, TensorType({DT_UINT64}))
  .ATTR(seed, Int, 0)
  .ATTR(seed2, Int, 0)
  .OUTPUT(y, TensorType({DT_UINT8}))
  .CUST_OP_END_FACTORY_REG(DropoutGenMask)

REG_CUST_OP(Multinomial)
  .INPUT(x, TensorType({DT_FLOAT16, DT_FLOAT, DT_DOUBLE}))
  .INPUT(num_samples, TensorType({DT_INT32}))
  .INPUT(counts, TensorType({DT_UINT64}))
  .INPUT(states, TensorType({DT_UINT64}))
  .ATTR(dtype, Type, DT_INT64)
  .ATTR(seed, Int, 0)
  .ATTR(seed2, Int, 0)
  .OUTPUT(output, TensorType({DT_INT32, DT_INT64}))
  .CUST_OP_END_FACTORY_REG(Multinomial)

REG_CUST_OP(ParameterizedTruncatedNormal)
  .INPUT(shape, TensorType({DT_INT32, DT_INT64}))
  .INPUT(mean, TensorType({DT_FLOAT16, DT_FLOAT, DT_DOUBLE}))
  .INPUT(stdevs, TensorType({DT_FLOAT16, DT_FLOAT, DT_DOUBLE}))
  .INPUT(min, TensorType({DT_FLOAT16, DT_FLOAT, DT_DOUBLE}))
  .INPUT(max, TensorType({DT_FLOAT16, DT_FLOAT, DT_DOUBLE}))
  .INPUT(counts, TensorType({DT_UINT64}))
  .INPUT(states, TensorType({DT_UINT64}))
  .ATTR(seed, Int, 0)
  .ATTR(seed2, Int, 0)
  .OUTPUT(y, TensorType({DT_FLOAT16, DT_FLOAT, DT_DOUBLE}))
  .CUST_OP_END_FACTORY_REG(ParameterizedTruncatedNormal)

REG_CUST_OP(RandomCategorical)
  .INPUT(logits, TensorType({DT_FLOAT16, DT_FLOAT, DT_DOUBLE}))
  .INPUT(num_sample, TensorType({DT_INT32, DT_INT64}))
  .INPUT(seed, TensorType({DT_INT32, DT_INT64}))
  .INPUT(counts, TensorType({DT_UINT64}))
  .INPUT(states, TensorType({DT_UINT64}))
  .ATTR(dtype, Type, DT_INT64)
  .OUTPUT(output, TensorType({DT_INT16, DT_INT32, DT_INT64}))
  .CUST_OP_END_FACTORY_REG(RandomCategorical)

REG_CUST_OP(RandomChoiceWithMask)
  .INPUT(x, TensorType({DT_BOOL}))
  .INPUT(counts, TensorType({DT_UINT64}))
  .INPUT(states, TensorType({DT_UINT64}))
  .ATTR(count, Int, 0)
  .ATTR(seed, Int, 0)
  .ATTR(seed2, Int, 0)
  .OUTPUT(index, TensorType({DT_INT32}))
  .OUTPUT(mask, TensorType({DT_BOOL}))
  .CUST_OP_END_FACTORY_REG(RandomChoiceWithMask)

REG_CUST_OP(RandomPoisson)
  .INPUT(shape, TensorType({DT_INT32, DT_INT64}))
  .INPUT(rate, TensorType({DT_FLOAT16, DT_FLOAT, DT_DOUBLE, DT_INT32, DT_INT64}))
  .INPUT(counts, TensorType({DT_UINT64}))
  .INPUT(states, TensorType({DT_UINT64}))
  .ATTR(dtype, Type, DT_INT64)
  .ATTR(seed, Int, 0)
  .ATTR(seed2, Int, 0)
  .OUTPUT(output, TensorType({DT_FLOAT16, DT_FLOAT, DT_DOUBLE, DT_INT32, DT_INT64}))
  .CUST_OP_END_FACTORY_REG(RandomPoisson)

REG_CUST_OP(RandomShuffle)
  .INPUT(x, TensorType({DT_BOOL, DT_INT8, DT_INT16, DT_INT32, DT_INT64, DT_UINT8, DT_UINT16, DT_UINT32, DT_UINT64, \
                        DT_FLOAT16, DT_FLOAT, DT_DOUBLE, DT_COMPLEX64, DT_COMPLEX128}))
  .INPUT(counts, TensorType({DT_UINT64}))
  .INPUT(states, TensorType({DT_UINT64}))
  .ATTR(seed, Int, 0)
  .ATTR(seed2, Int, 0)
  .OUTPUT(y, TensorType({DT_BOOL, DT_INT8, DT_INT16, DT_INT32, DT_INT64, DT_UINT8, DT_UINT16, DT_UINT32, DT_UINT64, \
                         DT_FLOAT16, DT_FLOAT, DT_DOUBLE, DT_COMPLEX64, DT_COMPLEX128}))
  .CUST_OP_END_FACTORY_REG(RandomShuffle)

REG_CUST_OP(StandardLaplace)
  .INPUT(shape, TensorType({DT_INT32, DT_INT64}))
  .INPUT(counts, TensorType({DT_UINT64}))
  .INPUT(states, TensorType({DT_UINT64}))
  .ATTR(seed, Int, 0)
  .ATTR(seed2, Int, 0)
  .OUTPUT(output, TensorType({DT_FLOAT}))
  .CUST_OP_END_FACTORY_REG(StandardLaplace)

REG_CUST_OP(StandardNormal)
  .INPUT(shape, TensorType({DT_INT32, DT_INT64}))
  .INPUT(counts, TensorType({DT_UINT64}))
  .INPUT(states, TensorType({DT_UINT64}))
  .ATTR(seed, Int, 0)
  .ATTR(seed2, Int, 0)
  .OUTPUT(output, TensorType({DT_FLOAT}))
  .CUST_OP_END_FACTORY_REG(StandardNormal)

REG_CUST_OP(TruncatedNormal)
  .INPUT(shape, TensorType({DT_INT32, DT_INT64}))
  .INPUT(counts, TensorType({DT_UINT64}))
  .INPUT(states, TensorType({DT_UINT64}))
  .ATTR(seed, Int, 0)
  .ATTR(seed2, Int, 0)
  .OUTPUT(output, TensorType({DT_FLOAT16, DT_FLOAT, DT_DOUBLE}))
  .CUST_OP_END_FACTORY_REG(TruncatedNormal)

REG_CUST_OP(Uniform)
  .INPUT(x, TensorType({DT_FLOAT, DT_DOUBLE}))
  .INPUT(counts, TensorType({DT_UINT64}))
  .INPUT(states, TensorType({DT_UINT64}))
  .ATTR(from, Float, 0.0)
  .ATTR(to, Float, 0.0)
  .ATTR(seed, Int, 0)
  .ATTR(offset, Int, 0)
  .OUTPUT(y, TensorType({DT_FLOAT, DT_DOUBLE}))
  .CUST_OP_END_FACTORY_REG(Uniform)

REG_CUST_OP(UniformInt)
  .INPUT(shape, TensorType({DT_INT32}))
  .INPUT(minval, TensorType({DT_INT32}))
  .INPUT(maxval, TensorType({DT_INT32}))
  .INPUT(counts, TensorType({DT_UINT64}))
  .INPUT(states, TensorType({DT_UINT64}))
  .ATTR(seed, Int, 0)
  .ATTR(seed2, Int, 0)
  .OUTPUT(output, TensorType({DT_INT32}))
  .CUST_OP_END_FACTORY_REG(UniformInt)

REG_CUST_OP(UniformReal)
  .INPUT(shape, TensorType({DT_INT32}))
  .INPUT(counts, TensorType({DT_UINT64}))
  .INPUT(states, TensorType({DT_UINT64}))
  .ATTR(seed, Int, 0)
  .ATTR(seed2, Int, 0)
  .OUTPUT(output, TensorType({DT_FLOAT}))
  .CUST_OP_END_FACTORY_REG(UniformReal)

REG_CUST_OP(LogUniformCandidateSampler)
  .INPUT(true_classes, TensorType({DT_INT64}))
  .INPUT(counts, TensorType({DT_UINT64}))
  .INPUT(states, TensorType({DT_UINT64}))
  .ATTR(num_true, Int, 0)
  .ATTR(num_sampled, Int, 0)
  .ATTR(unique, Bool, false)
  .ATTR(range_max, Int, 0)
  .ATTR(seed, Int, 0)
  .OUTPUT(sampled_candidates, TensorType({DT_INT64}))
  .OUTPUT(true_expected_count, TensorType({DT_FLOAT}))
  .OUTPUT(sampled_expected_count, TensorType({DT_FLOAT}))
  .CUST_OP_END_FACTORY_REG(LogUniformCandidateSampler)

REG_CUST_OP(UniformCandidateSampler)
  .INPUT(true_classes, TensorType({DT_INT32, DT_INT64}))
  .INPUT(counts, TensorType({DT_UINT64}))
  .INPUT(states, TensorType({DT_UINT64}))
  .ATTR(num_true, Int, 0)
  .ATTR(num_sampled, Int, 0)
  .ATTR(unique, Bool, false)
  .ATTR(range_max, Int, 0)
  .ATTR(seed, Int, 0)
  .OUTPUT(sampled_candidates, TensorType({DT_INT32, DT_INT64}))
  .OUTPUT(true_expected_count, TensorType({DT_FLOAT}))
  .OUTPUT(sampled_expected_count, TensorType({DT_FLOAT}))
  .CUST_OP_END_FACTORY_REG(UniformCandidateSampler)
}  // namespace ge
#endif  // MINDSPORE_CCSRC_GRAPH_IR_CUSTOM_OP_PROTO_CUST_RANDOM_OPS_H_
