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

#include "c_ops/skip_gram.h"

namespace mindspore {
void SkipGram::set_include_all_grams(const bool &include_all_grams) {
  AddAttr(kIncludeALLGrams, MakeValue(include_all_grams));
}
bool SkipGram::get_include_all_grams() const {
  auto value_ptr = this->GetAttr(kIncludeALLGrams);
  return GetValue<bool>(value_ptr);
}
void SkipGram::set_max_skip_size(const int64_t &max_skip_size) { AddAttr(kMaxSkipSize, MakeValue(max_skip_size)); }
int64_t SkipGram::get_max_skip_size() const {
  auto value_ptr = this->GetAttr(kMaxSkipSize);
  return GetValue<int64_t>(value_ptr);
}
void SkipGram::set_ngram_size(const int64_t &ngram_size) { AddAttr(kNgramSize, MakeValue(ngram_size)); }
int64_t SkipGram::get_ngram_size() const {
  auto value_ptr = this->GetAttr(kNgramSize);
  return GetValue<int64_t>(value_ptr);
}
void SkipGram::Init(const bool &include_all_grams, const int64_t &max_skip_size, const int64_t &ngram_size) {
  this->set_include_all_grams(include_all_grams);
  this->set_max_skip_size(max_skip_size);
  this->set_ngram_size(ngram_size);
}
REGISTER_PRIMITIVE_C(kNameSkipGram, SkipGram);
}  // namespace mindspore
