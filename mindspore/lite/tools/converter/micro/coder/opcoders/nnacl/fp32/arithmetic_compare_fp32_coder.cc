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
#include "coder/opcoders/nnacl/fp32/arithmetic_compare_fp32_coder.h"
#include <string>
#include "coder/opcoders/file_collector.h"
#include "coder/opcoders/parallel.h"
#include "coder/log.h"

namespace mindspore::lite::micro::nnacl {
void ArithmeticCompareFP32Coder::InitFunTable() {
  compare_fun_table_ = {
    {PrimitiveType_Equal, "ElementEqualFp32", "ElementEqualInt32", "ElementOptEqualFp32", "ElementOptEqualInt32", "",
     ""},
    {PrimitiveType_NotEqual, "ElementNotEqualFp32", "ElementNotEqualInt32", "ElementOptNotEqualFp32",
     "ElementOptNotEqualInt32", "ElementNotEqualInt64", "ElementOptNotEqualInt64"},
    {PrimitiveType_Less, "ElementLessFp32", "ElementLessInt32", "ElementOptLessFp32", "ElementOptLessInt32", "", ""},
    {PrimitiveType_LessEqual, "ElementLessEqualFp32", "ElementLessEqualInt32", "ElementOptLessEqualFp32",
     "ElementOptLessEqualInt32", "", ""},
    {PrimitiveType_Greater, "ElementGreaterFp32", "ElementGreaterInt32", "ElementOptGreaterFp32",
     "ElementOptGreaterInt32", "", ""},
    {PrimitiveType_GreaterEqual, "ElementGreaterEqualFp32", "ElementGreaterEqualInt32", "ElementOptGreaterEqualFp32",
     "ElementOptGreaterEqualInt32", "", ""}};
}

void ArithmeticCompareFP32Coder::InitRunFunction(int primitive_type) {
  InitFunTable();
  for (size_t i = 0; i < compare_fun_table_.size(); i++) {
    if (compare_fun_table_[i].primitive_type_ == primitive_type) {
      arithmetic_run_ = compare_fun_table_[i].func_;
      arithmetic_run_int_ = compare_fun_table_[i].int_func_;
      arithmetic_opt_run_ = compare_fun_table_[i].opt_func_;
      arithmetic_run_int64_ = compare_fun_table_[i].int64_func_;
      arithmetic_opt_run_int64_ = compare_fun_table_[i].opt_int64_func_;
    }
  }
  TypeId input_type_id = input_tensor_->data_type();
  data_type_len_ = lite::DataTypeSize(input_tensor_->data_type());
  if (input_type_id == kNumberTypeFloat32 || input_type_id == kNumberTypeFloat) {
    arithmetic_func_type_ = kArithmeticFuncFloat;
  } else if (input_type_id == kNumberTypeBool) {
    arithmetic_func_type_ = kArithmeticFuncBool;
  } else if (input_type_id == kNumberTypeInt || input_type_id == kNumberTypeInt32) {
    arithmetic_func_type_ = kArithmeticFuncInt;
  } else if (input_type_id == kNumberTypeInt64) {
    arithmetic_func_type_ = kArithmeticFuncInt64;
  } else {
    arithmetic_func_type_ = kArithmeticFuncUnknow;
  }
}

void ArithmeticCompareFP32Coder::CollectFilesForFunc(CoderContext *const context) {
  //  collect wrapper files
  Collect(context,
          {
            "wrapper/fp32/arithmetic_fp32_wrapper.h",
            "nnacl/fp32/arithmetic_compare_fp32.h",
          },
          {
            "arithmetic_fp32_wrapper.c",
            "arithmetic_compare_fp32.c",
          });
}

int ArithmeticCompareFP32Coder::ExecuteCode(const std::string &input0, const std::string &input1,
                                            const std::string &output, int size, bool is_opt,
                                            CoderContext *const context, NNaclFp32Serializer *const code) {
  if (arithmetic_func_str_.empty()) {
    return RET_ERROR;
  }
  code->CodeStruct("arithmetic_parameter", *arithmetic_parameter_);
  if (support_parallel_) {
    code->CodeBaseStruct("ArithmeticFp32Args", kRunArgs, input0, input1, output, size, is_opt, arithmetic_func_type_,
                         arithmetic_func_str_, "&arithmetic_parameter", gThreadNum);
    code->CodeFunction(kParallelLaunch, "ArithmeticFp32Run", kRunArgsAddr, gThreadNum);
  } else {
    code->CodeFunction("ArithmeticExecute", input0, input1, output, size, is_opt, arithmetic_func_type_,
                       arithmetic_func_str_, "&arithmetic_parameter");
  }
  context->AppendCode(code->str());
  return RET_OK;
}

REG_OPERATOR_CODER(kAllTargets, kNumberTypeFloat32, PrimitiveType_Equal, CPUOpCoderCreator<ArithmeticCompareFP32Coder>)
REG_OPERATOR_CODER(kAllTargets, kNumberTypeInt32, PrimitiveType_Equal, CPUOpCoderCreator<ArithmeticCompareFP32Coder>)
REG_OPERATOR_CODER(kAllTargets, kNumberTypeFloat32, PrimitiveType_NotEqual,
                   CPUOpCoderCreator<ArithmeticCompareFP32Coder>)
REG_OPERATOR_CODER(kAllTargets, kNumberTypeInt32, PrimitiveType_NotEqual, CPUOpCoderCreator<ArithmeticCompareFP32Coder>)
REG_OPERATOR_CODER(kAllTargets, kNumberTypeInt64, PrimitiveType_NotEqual, CPUOpCoderCreator<ArithmeticCompareFP32Coder>)
REG_OPERATOR_CODER(kAllTargets, kNumberTypeFloat32, PrimitiveType_Less, CPUOpCoderCreator<ArithmeticCompareFP32Coder>)
REG_OPERATOR_CODER(kAllTargets, kNumberTypeInt32, PrimitiveType_Less, CPUOpCoderCreator<ArithmeticCompareFP32Coder>)
REG_OPERATOR_CODER(kAllTargets, kNumberTypeFloat32, PrimitiveType_LessEqual,
                   CPUOpCoderCreator<ArithmeticCompareFP32Coder>)
REG_OPERATOR_CODER(kAllTargets, kNumberTypeInt32, PrimitiveType_LessEqual,
                   CPUOpCoderCreator<ArithmeticCompareFP32Coder>)
REG_OPERATOR_CODER(kAllTargets, kNumberTypeFloat32, PrimitiveType_Greater,
                   CPUOpCoderCreator<ArithmeticCompareFP32Coder>)
REG_OPERATOR_CODER(kAllTargets, kNumberTypeInt32, PrimitiveType_Greater, CPUOpCoderCreator<ArithmeticCompareFP32Coder>)
REG_OPERATOR_CODER(kAllTargets, kNumberTypeFloat32, PrimitiveType_GreaterEqual,
                   CPUOpCoderCreator<ArithmeticCompareFP32Coder>)
REG_OPERATOR_CODER(kAllTargets, kNumberTypeInt32, PrimitiveType_GreaterEqual,
                   CPUOpCoderCreator<ArithmeticCompareFP32Coder>)
}  // namespace mindspore::lite::micro::nnacl
