/**
 * Copyright 2019-2020 Huawei Technologies Co., Ltd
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

#include "src/ops/skip_gram.h"

#ifndef PRIMITIVE_WRITEABLE
#include "src/ops/ops_register.h"
#endif

namespace mindspore {
namespace lite {
#ifdef PRIMITIVE_WRITEABLE
int SkipGram::GetNgramSize() const { return 0; }
int SkipGram::GetMaxSkipSize() const { return 0; }
bool SkipGram::GetIncludeAllNgrams() const { return false; }

void SkipGram::SetNgramSize(int ngram_size) {}
void SkipGram::SetMaxSkipSize(int max_skip_size) {}
void SkipGram::SetIncludeAllNgrams(bool include_all_ngrams) {}

#else
int SkipGram::UnPackToFlatBuilder(const schema::Primitive *primitive, flatbuffers::FlatBufferBuilder *fbb) {
  MS_ASSERT(nullptr != primitive);
  MS_ASSERT(nullptr != fbb);
  return RET_OK;
}

int SkipGram::GetNgramSize() const { return 0; }
int SkipGram::GetMaxSkipSize() const { return 0; }
bool SkipGram::GetIncludeAllNgrams() const { return false; }

#endif

int SkipGram::InferShape(std::vector<Tensor *> inputs_, std::vector<Tensor *> outputs_) { return RET_OK; }
}  // namespace lite
}  // namespace mindspore
