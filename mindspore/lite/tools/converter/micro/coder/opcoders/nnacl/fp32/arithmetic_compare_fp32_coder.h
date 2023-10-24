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

#ifndef MINDSPORE_LITE_TOOLS_CONVERTER_MICRO_CODER_OPCODERS_NNACL_FP32_ARITHMETIC_COMPARE_FP32_CODER_H_
#define MINDSPORE_LITE_TOOLS_CONVERTER_MICRO_CODER_OPCODERS_NNACL_FP32_ARITHMETIC_COMPARE_FP32_CODER_H_

#include <vector>
#include <string>
#include "coder/opcoders/nnacl/fp32/arithmetic_fp32_coder.h"
#include "nnacl/fp32/arithmetic_fp32.h"
#include "coder/opcoders/serializers/nnacl_serializer/nnacl_fp32_serializer.h"
#include "wrapper/fp32/arithmetic_fp32_wrapper.h"
namespace mindspore::lite::micro::nnacl {
using mindspore::schema::PrimitiveType_Equal;
using mindspore::schema::PrimitiveType_Greater;
using mindspore::schema::PrimitiveType_GreaterEqual;
using mindspore::schema::PrimitiveType_Less;
using mindspore::schema::PrimitiveType_LessEqual;
using mindspore::schema::PrimitiveType_NotEqual;

class ArithmeticCompareFP32Coder : public ArithmeticFP32Coder {
  typedef struct {
    int primitive_type_;
    std::string func_;
    std::string int_func_;
    std::string opt_func_;
    std::string opt_int_func_;
    std::string int64_func_;
    std::string opt_int64_func_;
  } ARITHMETIC_COMEPARE_FUNC_INFO_FP32;

 public:
  ArithmeticCompareFP32Coder(const std::vector<Tensor *> &in_tensors, const std::vector<Tensor *> &out_tensors,
                             const LiteGraph::Node *node, size_t node_index, Target target)
      : ArithmeticFP32Coder(in_tensors, out_tensors, node, node_index, target) {}

  ~ArithmeticCompareFP32Coder() override = default;

 private:
  void InitFunTable() override;
  void InitRunFunction(int primitive_type) override;
  int ExecuteCode(const std::string &input0, const std::string &input1, const std::string &output, int size,
                  bool is_opt, CoderContext *const context, NNaclFp32Serializer *const code) override;
  void CollectFilesForFunc(CoderContext *const context) override;

 private:
  std::vector<ARITHMETIC_COMEPARE_FUNC_INFO_FP32> compare_fun_table_;
  ArithmeticFuncType arithmetic_func_type_{kArithmeticFuncUnknow};
  std::string arithmetic_run_int64_;
  std::string arithmetic_opt_run_int64_;
};
}  // namespace mindspore::lite::micro::nnacl
#endif  // MINDSPORE_LITE_TOOLS_CONVERTER_MICRO_CODER_OPCODERS_NNACL_FP32_ARITHMETIC_COMPARE_FP32_CODER_H_
