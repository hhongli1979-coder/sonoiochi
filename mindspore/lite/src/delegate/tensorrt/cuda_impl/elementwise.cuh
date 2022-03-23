/**
 * Copyright 2022 Huawei Technologies Co., Ltd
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

#ifndef MINDSPORE_LITE_SRC_DELEGATE_TENSORRT_CDUA_IMPL_ELEMENTWISE_H_
#define MINDSPORE_LITE_SRC_DELEGATE_TENSORRT_CDUA_IMPL_ELEMENTWISE_H_

template <typename T, typename S, typename R>
void Mul(const T *input1, const S *input2, R *output, size_t element_cnt, cudaStream_t stream);

// input2 broadcast to input1 at axis
template <typename T, typename S, typename R>
void BroadcastMul(const T *input1, const S *input2, R *output, size_t dims_before_axis, size_t dims_at_axis,
                  size_t dims_after_axis, cudaStream_t stream);

#endif  // MINDSPORE_LITE_SRC_DELEGATE_TENSORRT_CDUA_IMPL_ELEMENTWISE_H_
