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

#include "src/ops/strided_slice.h"
#include "src/ops/populate/strided_slice_populate.h"
#include <algorithm>

#ifndef PRIMITIVE_WRITEABLE
#include "src/ops/ops_register.h"
#endif

namespace mindspore {
namespace lite {
#ifdef PRIMITIVE_WRITEABLE
int StridedSlice::GetBeginMask() const { return 0; }
int StridedSlice::GetEndMask() const { return 0; }
int StridedSlice::GetEllipsisMask() const { return 0; }
int StridedSlice::GetNewAxisMask() const { return 0; }
int StridedSlice::GetShrinkAxisMask() const { return 0; }
std::vector<int> StridedSlice::GetBegin() const { return std::vector<int>(); }
std::vector<int> StridedSlice::GetEnd() const { return std::vector<int>(); }
std::vector<int> StridedSlice::GetStride() const { return std::vector<int>(); }
std::vector<int> StridedSlice::GetIsScale() const { return std::vector<int>(); }

void StridedSlice::SetBeginMask(int begin_mask) {}
void StridedSlice::SetEndMask(int end_mask) {}
void StridedSlice::SetEllipsisMask(int ellipsis_mask) {}
void StridedSlice::SetNewAxisMask(int new_axis_mask) {}
void StridedSlice::SetShrinkAxisMask(int shrink_axis_mask) {}
void StridedSlice::SetBegin(const std::vector<int> &begin) {}
void StridedSlice::SetEnd(const std::vector<int> &end) {}
void StridedSlice::SetStride(const std::vector<int> &stride) {}
void StridedSlice::SetIsScale(const std::vector<int> &is_scale) {}

int StridedSlice::UnPackAttr(const Primitive &prim, const std::vector<AnfNodePtr> &inputs) { return RET_OK; }

#else

int StridedSlice::GetBeginMask() const { return 0; }
int StridedSlice::GetEndMask() const { return 0; }
int StridedSlice::GetEllipsisMask() const { return 0; }
int StridedSlice::GetNewAxisMask() const { return 0; }
int StridedSlice::GetShrinkAxisMask() const { return 0; }
std::vector<int> StridedSlice::GetBegin() const { return std::vector<int>(); }
std::vector<int> StridedSlice::GetEnd() const { return std::vector<int>(); }
std::vector<int> StridedSlice::GetStride() const { return std::vector<int>(); }
std::vector<int> StridedSlice::GetIsScale() const { return std::vector<int>(); }
int StridedSlice::UnPackToFlatBuilder(const schema::Primitive *primitive, flatbuffers::FlatBufferBuilder *fbb) {
  MS_ASSERT(nullptr != primitive);
  MS_ASSERT(nullptr != fbb);
  return RET_OK;
}

#endif
void StridedSlice::ApplyNewAxisMask() {}

std::vector<int> StridedSlice::ApplyShrinkMask(std::vector<int> out_shape) { return std::vector<int>(); }

/*only one bit will be used if multiple bits are true.*/
void StridedSlice::ApplyEllipsisMask() {}

void StridedSlice::ApplyBeginMask() {}

void StridedSlice::ApplyEndMask() {}

void StridedSlice::TransIndexToPositive() {}

int StridedSlice::HandleAxesInputExist(const std::vector<lite::Tensor *> &inputs) { return RET_OK; }

// note: begin, end, stride length are equal, but may less than rank of input
int StridedSlice::InferShape(std::vector<lite::Tensor *> inputs, std::vector<lite::Tensor *> out) { return RET_OK; }
}  // namespace lite
}  // namespace mindspore
