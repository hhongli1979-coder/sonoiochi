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
#include "dataset/text/kernels/basic_tokenizer_op.h"
#include <memory>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

#include "dataset/text/kernels/case_fold_op.h"
#include "dataset/text/kernels/normalize_utf8_op.h"
#include "dataset/text/kernels/regex_replace_op.h"
#include "dataset/text/kernels/regex_tokenizer_op.h"

namespace mindspore {
namespace dataset {
const std::string BasicTokenizerOp::kCommonPattern(
  "[!-/]"
  "|[:-@]"
  "|[\\[-`]"
  "|[{-~]"
  "|[\\p{P}]"
  "|[\\x{4E00}-\\x{9FFF}]"
  "|[\\x{3400}-\\x{4DBF}]"
  "|[\\x{20000}-\\x{2A6DF}]"
  "|[\\x{2A700}-\\x{2B73F}]"
  "|[\\x{2B740}-\\x{2B81F}]"
  "|[\\x{2B820}-\\x{2CEAF}]"
  "|[\\x{F900}-\\x{FAFF}]"
  "|[\\x{2F800}-\\x{2FA1F}]");
Status BasicTokenizerOp::Compute(const std::shared_ptr<Tensor> &input, std::shared_ptr<Tensor> *output) {
#ifdef ENABLE_ICU4C
  if (input->Rank() != 0 || input->type() != DataType::DE_STRING) {
    RETURN_STATUS_UNEXPECTED("The input tensor should be scalar string tensor");
  }
  std::cout << "BasicTokenizerOp::Compute para:\n delim_pattern_:" << delim_pattern_
            << "\nkeep_delim_pattern_:" << keep_delim_pattern_ << std::endl;
  std::unique_ptr<CaseFoldOp> case_fold(new CaseFoldOp());
  std::unique_ptr<NormalizeUTF8Op> normalize(new NormalizeUTF8Op(NormalizeForm::kNfd));
  std::unique_ptr<RegexReplaceOp> regex_replace(new RegexReplaceOp("\\p{Mn}", ""));
  std::unique_ptr<RegexTokenizerOp> regex_tokenizer(new RegexTokenizerOp(delim_pattern_, keep_delim_pattern_));

  std::shared_ptr<Tensor> cur_input;
  std::shared_ptr<Tensor> processed_tensor;
  if (lower_case_) {
    RETURN_IF_NOT_OK(case_fold->Compute(input, &processed_tensor));
    cur_input = processed_tensor;
    RETURN_IF_NOT_OK(normalize->Compute(cur_input, &processed_tensor));
    cur_input = processed_tensor;
    RETURN_IF_NOT_OK(regex_replace->Compute(cur_input, &processed_tensor));
  } else {
    normalize.reset(new NormalizeUTF8Op(normalization_form_));
    RETURN_IF_NOT_OK(normalize->Compute(input, &processed_tensor));
  }
  regex_replace.reset(new RegexReplaceOp("\\p{Cc}|\\p{Cf}", " "));
  cur_input = processed_tensor;
  RETURN_IF_NOT_OK(regex_replace->Compute(cur_input, &processed_tensor));
  return regex_tokenizer->Compute(processed_tensor, output);
#else
  RETURN_STATUS_UNEXPECTED("BasicTokenizerOp do not support on windows system temporarily");
#endif
}
}  // namespace dataset
}  // namespace mindspore
