/**
 * Copyright 2020 Huawei Technologies Co., Ltd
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
#ifndef DATASET_TEXT_KERNELS_BASIC_TOKENIZER_OP_H_
#define DATASET_TEXT_KERNELS_BASIC_TOKENIZER_OP_H_
#include <memory>

#include "dataset/core/tensor.h"
#include "dataset/kernels/tensor_op.h"
#include "dataset/text/kernels/normalize_utf8_op.h"
#include "dataset/util/status.h"

namespace mindspore {
namespace dataset {

class BasicTokenizerOp : public TensorOp {
 public:
  explicit BasicTokenizerOp(bool lower_case, bool keep_whitespace, NormalizeForm normalization_form,
                            bool preserve_unused_token)
      : lower_case_(lower_case),
        keep_whitespace_(keep_whitespace),
        normalization_form_(normalization_form),
        preserve_unused_token_(preserve_unused_token) {
    std::cout << "BasicTokenizerOp para is : lower_case:" << lower_case << ", keep_whitespace:" << keep_whitespace
              << ", normalization_form:" << normalization_form << ", preserve_unused_token:" << preserve_unused_token
              << std::endl;
    delim_pattern_ = "\\s+|" + kCommonPattern;
    if (keep_whitespace_) {
      keep_delim_pattern_ = delim_pattern_;
    } else {
      keep_delim_pattern_ = kCommonPattern;
    }
    if (preserve_unused_token_) {
      keep_delim_pattern_ = "\\[unused\\d+\\]|" + keep_delim_pattern_;
      delim_pattern_ = "\\[unused\\d+\\]|" + delim_pattern_;
    }
  }

  ~BasicTokenizerOp() override = default;

  void Print(std::ostream &out) const override { out << "BasicTokenizerOp"; }

  Status Compute(const std::shared_ptr<Tensor> &input, std::shared_ptr<Tensor> *output) override;

 private:
  static const std::string kCommonPattern;
  bool lower_case_;
  bool keep_whitespace_;
  NormalizeForm normalization_form_;
  bool preserve_unused_token_;
  std::string delim_pattern_;
  std::string keep_delim_pattern_;
};
}  // namespace dataset
}  // namespace mindspore
#endif  // DATASET_TEXT_KERNELS_BASIC_TOKENIZER_OP_H_
