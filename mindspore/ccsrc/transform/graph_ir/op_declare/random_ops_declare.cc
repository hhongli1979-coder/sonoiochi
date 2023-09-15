/**
 * Copyright 2019-2022 Huawei Technologies Co., Ltd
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

#include "transform/graph_ir/op_declare/random_ops_declare.h"

#include "ops/math_op_name.h"
#include "ops/nn_op_name.h"
#include "ops/random_ops.h"
#include "mindspore/core/ops/nn_ops.h"
#include "mindspore/core/ops/random_ops.h"

namespace mindspore::transform {
// DropOutGenMaskV4
INPUT_MAP(DropOutGenMaskV4) = {{1, INPUT_DESC(shape)}, {2, INPUT_DESC(prob)}};
ATTR_MAP(DropOutGenMaskV4) = {{"Seed0", ATTR_DESC(seed, AnyTraits<int64_t>())},
                              {"Seed1", ATTR_DESC(seed2, AnyTraits<int64_t>())},
                              {"dtype", ATTR_DESC(dtype, AnyTraits<GEType>())}};
OUTPUT_MAP(DropOutGenMaskV4) = {{0, OUTPUT_DESC(y)}};
REG_ADPT_DESC(DropOutGenMaskV4, kNameDropOutGenMaskV4, ADPT_DESC(DropOutGenMaskV4))

// StatelessDropOutGenMask
INPUT_MAP(StatelessDropOutGenMask) = {{1, INPUT_DESC(shape)},
                                      {2, INPUT_DESC(prob)},
                                      {3, INPUT_DESC(seed)},
                                      {4, INPUT_DESC(seed1)},
                                      {5, INPUT_DESC(offset)}};
ATTR_MAP(StatelessDropOutGenMask) = EMPTY_ATTR_MAP;
OUTPUT_MAP(StatelessDropOutGenMask) = {{0, OUTPUT_DESC(y)}};
REG_ADPT_DESC(StatelessDropOutGenMask, kStatelessDropOutGenMaskOpName, ADPT_DESC(StatelessDropOutGenMask))

// LinSpace
INPUT_MAP(LinSpace) = {{1, INPUT_DESC(start)}, {2, INPUT_DESC(stop)}, {3, INPUT_DESC(num)}};
ATTR_MAP(LinSpace) = EMPTY_ATTR_MAP;
OUTPUT_MAP(LinSpace) = {{0, OUTPUT_DESC(output)}};
REG_ADPT_DESC(LinSpace, kNameLinSpace, ADPT_DESC(LinSpace))
REG_ADPT_DESC(LinSpaceD, kLinSpaceDOpName, ADPT_DESC(LinSpace))

// RandomStandardNormal
INPUT_MAP(RandomStandardNormal) = {{1, INPUT_DESC(shape)}};
ATTR_MAP(RandomStandardNormal) = {{"dtype", ATTR_DESC(dtype, AnyTraits<GEType>())},
                                  {"seed", ATTR_DESC(seed, AnyTraits<int64_t>())},
                                  {"seed2", ATTR_DESC(seed2, AnyTraits<int64_t>())}};
OUTPUT_MAP(RandomStandardNormal) = {{0, OUTPUT_DESC(y)}};
REG_ADPT_DESC(RandomStandardNormal, kNameStandardNormal, ADPT_DESC(RandomStandardNormal))

// Dropout
INPUT_MAP(Dropout) = {{1, INPUT_DESC(x)}};
ATTR_MAP(Dropout) = {{"dropout_ratio", ATTR_DESC(dropout_ratio, AnyTraits<float>())}};
OUTPUT_MAP(Dropout) = {{0, OUTPUT_DESC(y)}};
REG_ADPT_DESC(Dropout, kDropoutOpName, ADPT_DESC(Dropout))

// RandomUniformInt
INPUT_MAP(RandomUniformInt) = {{1, INPUT_DESC(shape)}, {2, INPUT_DESC(min)}, {3, INPUT_DESC(max)}};
ATTR_MAP(RandomUniformInt) = {{"seed", ATTR_DESC(seed, AnyTraits<int64_t>())},
                              {"seed2", ATTR_DESC(seed2, AnyTraits<int64_t>())}};
OUTPUT_MAP(RandomUniformInt) = {{0, OUTPUT_DESC(y)}};
REG_ADPT_DESC(RandomUniformInt, kUniformIntOpName, ADPT_DESC(RandomUniformInt))

// RandomUniform
INPUT_MAP(RandomUniform) = {{1, INPUT_DESC(shape)}};
ATTR_MAP(RandomUniform) = {{"dtype", ATTR_DESC(dtype, AnyTraits<GEType>())},
                           {"seed", ATTR_DESC(seed, AnyTraits<int64_t>())},
                           {"seed2", ATTR_DESC(seed2, AnyTraits<int64_t>())}};
OUTPUT_MAP(RandomUniform) = {{0, OUTPUT_DESC(y)}};

// LogNormalReverse
CUST_INPUT_MAP(LogNormalReverse) = {{1, INPUT_DESC(input)}};
CUST_ATTR_MAP(LogNormalReverse) = {{"mean", ATTR_DESC(mean, AnyTraits<float>())},
                                   {"std", ATTR_DESC(std, AnyTraits<float>())}};
CUST_OUTPUT_MAP(LogNormalReverse) = {{0, OUTPUT_DESC(output)}};
REG_ADPT_DESC(LogNormalReverse, kNameLogNormalReverse, CUST_ADPT_DESC(LogNormalReverse));

// Dropout2D
CUST_INPUT_MAP(Dropout2D) = {{1, INPUT_DESC(x)}};
CUST_ATTR_MAP(Dropout2D) = {{"keep_prob", ATTR_DESC(keep_prob, AnyTraits<float>())}};
CUST_OUTPUT_MAP(Dropout2D) = {{0, OUTPUT_DESC(y)}, {1, OUTPUT_DESC(mask)}};
REG_ADPT_DESC(Dropout2D, kNameDropout2D, CUST_ADPT_DESC(Dropout2D))

// DropoutGenMask
CUST_INPUT_MAP(DropoutGenMask) = {
  {1, INPUT_DESC(shape)}, {2, INPUT_DESC(prob)}, {3, INPUT_DESC(offset1)}, {4, INPUT_DESC(offset2)}};
CUST_ATTR_MAP(DropoutGenMask) = {{"Seed0", ATTR_DESC(seed, AnyTraits<int64_t>())},
                                 {"Seed1", ATTR_DESC(seed2, AnyTraits<int64_t>())}};
CUST_OUTPUT_MAP(DropoutGenMask) = {{0, OUTPUT_DESC(y)}};
REG_ADPT_DESC(DropoutGenMask, kDropoutGenMaskOpName, CUST_ADPT_DESC(DropoutGenMask))

// Multinomial
CUST_INPUT_MAP(Multinomial) = {
  {1, INPUT_DESC(x)}, {2, INPUT_DESC(num_samples)}, {3, INPUT_DESC(counts)}, {4, INPUT_DESC(states)}};
CUST_ATTR_MAP(Multinomial) = {{"dtype", ATTR_DESC(dtype, AnyTraits<GEType>())},
                              {"seed", ATTR_DESC(seed, AnyTraits<int64_t>())},
                              {"seed2", ATTR_DESC(seed2, AnyTraits<int64_t>())}};
CUST_OUTPUT_MAP(Multinomial) = {{0, OUTPUT_DESC(output)}};
REG_ADPT_DESC(Multinomial, kMultinomialOpName, CUST_ADPT_DESC(Multinomial))

// ParameterizedTruncatedNormal
CUST_INPUT_MAP(ParameterizedTruncatedNormal) = {
  {1, INPUT_DESC(shape)}, {2, INPUT_DESC(mean)},   {3, INPUT_DESC(stdevs)}, {4, INPUT_DESC(min)},
  {5, INPUT_DESC(max)},   {6, INPUT_DESC(counts)}, {7, INPUT_DESC(states)},
};
CUST_ATTR_MAP(ParameterizedTruncatedNormal) = {{"seed", ATTR_DESC(seed, AnyTraits<int64_t>())},
                                               {"seed2", ATTR_DESC(seed2, AnyTraits<int64_t>())}};
CUST_OUTPUT_MAP(ParameterizedTruncatedNormal) = {{0, OUTPUT_DESC(y)}};
REG_ADPT_DESC(ParameterizedTruncatedNormal, kParameterizedTruncatedNormalOpName,
              CUST_ADPT_DESC(ParameterizedTruncatedNormal))

// RandomCategorical
CUST_INPUT_MAP(RandomCategorical) = {{1, INPUT_DESC(logits)},
                                     {2, INPUT_DESC(num_sample)},
                                     {3, INPUT_DESC(seed)},
                                     {4, INPUT_DESC(counts)},
                                     {5, INPUT_DESC(states)}};
CUST_ATTR_MAP(RandomCategorical) = {{"dtype", ATTR_DESC(dtype, AnyTraits<GEType>())}};
CUST_OUTPUT_MAP(RandomCategorical) = {{0, OUTPUT_DESC(output)}};
REG_ADPT_DESC(RandomCategorical, kRandomCategoricalOpName, CUST_ADPT_DESC(RandomCategorical))

// RandomChoiceWithMask
CUST_INPUT_MAP(RandomChoiceWithMask) = {{1, INPUT_DESC(x)}, {2, INPUT_DESC(counts)}, {3, INPUT_DESC(states)}};
CUST_ATTR_MAP(RandomChoiceWithMask) = {{"count", ATTR_DESC(count, AnyTraits<int64_t>())},
                                       {"seed", ATTR_DESC(seed, AnyTraits<int64_t>())},
                                       {"seed2", ATTR_DESC(seed2, AnyTraits<int64_t>())}};
CUST_OUTPUT_MAP(RandomChoiceWithMask) = {{0, OUTPUT_DESC(index)}, {1, OUTPUT_DESC(mask)}};
REG_ADPT_DESC(RandomChoiceWithMask, kRandomChoiceWithMaskOpName, CUST_ADPT_DESC(RandomChoiceWithMask))

// RandomPoisson
CUST_INPUT_MAP(RandomPoisson) = {
  {1, INPUT_DESC(shape)}, {2, INPUT_DESC(rate)}, {3, INPUT_DESC(counts)}, {4, INPUT_DESC(states)}};
CUST_ATTR_MAP(RandomPoisson) = {{"dtype", ATTR_DESC(dtype, AnyTraits<GEType>())},
                                {"seed", ATTR_DESC(seed, AnyTraits<int64_t>())},
                                {"seed2", ATTR_DESC(seed2, AnyTraits<int64_t>())}};
CUST_OUTPUT_MAP(RandomPoisson) = {{0, OUTPUT_DESC(output)}};
REG_ADPT_DESC(RandomPoisson, kRandomPoissonOpName, CUST_ADPT_DESC(RandomPoisson))

// RandomShuffle
CUST_INPUT_MAP(RandomShuffle) = {{1, INPUT_DESC(x)}, {2, INPUT_DESC(counts)}, {3, INPUT_DESC(states)}};
CUST_ATTR_MAP(RandomShuffle) = {{"seed", ATTR_DESC(seed, AnyTraits<int64_t>())},
                                {"seed2", ATTR_DESC(seed2, AnyTraits<int64_t>())}};
CUST_OUTPUT_MAP(RandomShuffle) = {{0, OUTPUT_DESC(y)}};
REG_ADPT_DESC(RandomShuffle, kRandomShuffleOpName, CUST_ADPT_DESC(RandomShuffle))

// StandardLaplace
CUST_INPUT_MAP(StandardLaplace) = {{1, INPUT_DESC(shape)}, {2, INPUT_DESC(counts)}, {3, INPUT_DESC(states)}};
CUST_ATTR_MAP(StandardLaplace) = {{"seed", ATTR_DESC(seed, AnyTraits<int64_t>())},
                                  {"seed2", ATTR_DESC(seed2, AnyTraits<int64_t>())}};
CUST_OUTPUT_MAP(StandardLaplace) = {{0, OUTPUT_DESC(output)}};
REG_ADPT_DESC(StandardLaplace, kStandardLaplaceOpName, CUST_ADPT_DESC(StandardLaplace))

// StandardNormal
CUST_INPUT_MAP(StandardNormal) = {{1, INPUT_DESC(shape)}, {2, INPUT_DESC(counts)}, {3, INPUT_DESC(states)}};
CUST_ATTR_MAP(StandardNormal) = {{"seed", ATTR_DESC(seed, AnyTraits<int64_t>())},
                                 {"seed2", ATTR_DESC(seed2, AnyTraits<int64_t>())}};
CUST_OUTPUT_MAP(StandardNormal) = {{0, OUTPUT_DESC(output)}};
REG_ADPT_DESC(StandardNormal, kStandardNormalOpName, CUST_ADPT_DESC(StandardNormal))

// TruncatedNormal
CUST_INPUT_MAP(TruncatedNormal) = {{1, INPUT_DESC(shape)}, {2, INPUT_DESC(counts)}, {3, INPUT_DESC(states)}};
CUST_ATTR_MAP(TruncatedNormal) = {{"seed", ATTR_DESC(seed, AnyTraits<int64_t>())},
                                  {"seed2", ATTR_DESC(seed2, AnyTraits<int64_t>())}};
CUST_OUTPUT_MAP(TruncatedNormal) = {{0, OUTPUT_DESC(output)}};
REG_ADPT_DESC(TruncatedNormal, kTruncatedNormalOpName, CUST_ADPT_DESC(TruncatedNormal))

// Uniform
CUST_INPUT_MAP(Uniform) = {{1, INPUT_DESC(x)}, {2, INPUT_DESC(counts)}, {3, INPUT_DESC(states)}};
CUST_ATTR_MAP(Uniform) = {{"from", ATTR_DESC(from, AnyTraits<float>())},
                          {"to", ATTR_DESC(to, AnyTraits<float>())},
                          {"seed", ATTR_DESC(seed, AnyTraits<int64_t>())},
                          {"offset", ATTR_DESC(offset, AnyTraits<int64_t>())}};
CUST_OUTPUT_MAP(Uniform) = {{0, OUTPUT_DESC(y)}};
REG_ADPT_DESC(Uniform, kUniformOpName, CUST_ADPT_DESC(Uniform))

// UniformInt
CUST_INPUT_MAP(UniformInt) = {{1, INPUT_DESC(shape)},
                              {2, INPUT_DESC(minval)},
                              {3, INPUT_DESC(maxval)},
                              {4, INPUT_DESC(counts)},
                              {5, INPUT_DESC(states)}};
CUST_ATTR_MAP(UniformInt) = {{"seed", ATTR_DESC(seed, AnyTraits<int64_t>())},
                             {"seed2", ATTR_DESC(seed2, AnyTraits<int64_t>())}};
CUST_OUTPUT_MAP(UniformInt) = {{0, OUTPUT_DESC(output)}};
REG_ADPT_DESC(UniformInt, kUniformIntOpName, CUST_ADPT_DESC(UniformInt))

// UniformReal
CUST_INPUT_MAP(UniformReal) = {{1, INPUT_DESC(shape)}, {2, INPUT_DESC(counts)}, {3, INPUT_DESC(states)}};
CUST_ATTR_MAP(UniformReal) = {{"seed", ATTR_DESC(seed, AnyTraits<int64_t>())},
                              {"seed2", ATTR_DESC(seed2, AnyTraits<int64_t>())}};
CUST_OUTPUT_MAP(UniformReal) = {{0, OUTPUT_DESC(output)}};
REG_ADPT_DESC(UniformReal, kUniformRealOpName, CUST_ADPT_DESC(UniformReal))

// LogUniformCandidateSampler
CUST_INPUT_MAP(LogUniformCandidateSampler) = {
  {1, INPUT_DESC(true_classes)}, {2, INPUT_DESC(counts)}, {3, INPUT_DESC(states)}};
CUST_ATTR_MAP(LogUniformCandidateSampler) = {{"num_true", ATTR_DESC(num_true, AnyTraits<int64_t>())},
                                             {"num_sampled", ATTR_DESC(num_sampled, AnyTraits<int64_t>())},
                                             {"unique", ATTR_DESC(unique, AnyTraits<bool>())},
                                             {"range_max", ATTR_DESC(range_max, AnyTraits<int64_t>())},
                                             {"seed", ATTR_DESC(seed, AnyTraits<int64_t>())}};
CUST_OUTPUT_MAP(LogUniformCandidateSampler) = {{0, OUTPUT_DESC(sampled_candidates)},
                                               {1, OUTPUT_DESC(true_expected_count)},
                                               {2, OUTPUT_DESC(sampled_expected_count)}};
REG_ADPT_DESC(LogUniformCandidateSampler, kLogUniformCandidateSamplerOpName, CUST_ADPT_DESC(LogUniformCandidateSampler))

// UniformCandidateSampler
CUST_INPUT_MAP(UniformCandidateSampler) = {
  {1, INPUT_DESC(true_classes)}, {2, INPUT_DESC(counts)}, {3, INPUT_DESC(states)}};
CUST_ATTR_MAP(UniformCandidateSampler) = {{"num_true", ATTR_DESC(num_true, AnyTraits<int64_t>())},
                                          {"num_sampled", ATTR_DESC(num_sampled, AnyTraits<int64_t>())},
                                          {"unique", ATTR_DESC(unique, AnyTraits<bool>())},
                                          {"range_max", ATTR_DESC(range_max, AnyTraits<int64_t>())},
                                          {"seed", ATTR_DESC(seed, AnyTraits<int64_t>())}};
CUST_OUTPUT_MAP(UniformCandidateSampler) = {{0, OUTPUT_DESC(sampled_candidates)},
                                            {1, OUTPUT_DESC(true_expected_count)},
                                            {2, OUTPUT_DESC(sampled_expected_count)}};
REG_ADPT_DESC(UniformCandidateSampler, kUniformCandidateSamplerOpName, CUST_ADPT_DESC(UniformCandidateSampler))
}  // namespace mindspore::transform
