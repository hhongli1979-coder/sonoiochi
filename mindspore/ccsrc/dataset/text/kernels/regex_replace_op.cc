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
#include "dataset/text/kernels/regex_replace_op.h"
#include <memory>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

namespace mindspore {
namespace dataset {
Status RegexReplaceOp::Compute(const std::shared_ptr<Tensor> &input, std::shared_ptr<Tensor> *output) {
#ifdef ENABLE_ICU4C
  UErrorCode icu_error = U_ZERO_ERROR;
  icu::RegexMatcher matcher(pattern_, 0, icu_error);
  CHECK_FAIL_RETURN_UNEXPECTED(U_SUCCESS(icu_error), "Create icu RegexMatcher failed, you may input one error pattern");
  auto regex_replace = [&](const std::string_view &text, std::string &out) {
    icu::UnicodeString unicode_text = icu::UnicodeString::fromUTF8(text);
    matcher.reset(unicode_text);
    icu::UnicodeString unicode_out;
    if (replace_all_) {
      unicode_out = matcher.replaceAll(replace_, icu_error);
    } else {
      unicode_out = matcher.replaceFirst(replace_, icu_error);
    }
    CHECK_FAIL_RETURN_UNEXPECTED(U_SUCCESS(icu_error), "RegexRepalce failed");
    unicode_out.toUTF8String(out);
    return Status::OK();
  };
  std::vector<std::string> strs(input->Size());
  int i = 0;
  for (auto iter = input->begin<std::string_view>(); iter != input->end<std::string_view>(); iter++) {
    RETURN_IF_NOT_OK(regex_replace(*iter, strs[i]));
  }
  *output = std::make_shared<Tensor>(std::move(strs), input->shape());
  return Status::OK();
#else
  RETURN_STATUS_UNEXPECTED("RegexReplaceOp do not support on windows system temporarily");
#endif
}
}  // namespace dataset
}  // namespace mindspore
