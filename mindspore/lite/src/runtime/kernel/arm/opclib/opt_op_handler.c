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

#include <stdlib.h>

// todo
// extern {
//  void IndirectGemmFp16_16x8(float16_t * output, float16_t * input, float16_t * weight, float16_t * bias, size_t step,
//                             size_t ic4, size_t oc8, size_t offset, size_t mode, size_t writeC4, size_t relu,
//                             size_t relu6);
//
//  void IndirectGemmInt8_24x4_dp(uint8_t * dst, const int8_t *src, const int8_t *weight, const int32_t *bias,
//                                size_t ksize, size_t ic4, size_t output_channel, size_t offset,
//                                const int32_t *input_sum, size_t act_min, size_t act_max, size_t out_zp,
//                                size_t out_multiplier, size_t shift_before, size_t shift_after);
//}
//
void IndirectGemmInt8_optimize_handler(uint8_t *dst, const int8_t *src, const int8_t *weight, const int32_t *bias,
                                       size_t ksize, size_t ic4, size_t output_channel, size_t offset,
                                       const int32_t *input_sum, size_t act_min, size_t act_max, size_t out_zp,
                                       size_t out_multiplier, size_t shift_before, size_t shift_after) {
//  return IndirectGemmInt8_24x4_dp(uint8_t * dst, const int8_t *src, const int8_t *weight, const int32_t *bias,
//                                  size_t ksize, size_t ic4, size_t output_channel, size_t offset,
//                                  const int32_t *input_sum, size_t act_min, size_t act_max, size_t out_zp,
//                                  size_t out_multiplier, size_t shift_before, size_t shift_after);
}

void IndirectGemmFp16_16x8_handler(float16_t *output, float16_t *input, float16_t *weight, float16_t *bias, size_t step,
                                   size_t ic4, size_t oc8, size_t offset, size_t mode, size_t writeC4, size_t relu,
                                   size_t relu6) {
// return IndirectGemmFp16_16x8(float16_t * output, float16_t * input, float16_t * weight, float16_t * bias, size_t step,
//                               size_t ic4, size_t oc8, size_t offset, size_t mode, size_t writeC4, size_t relu,
//                               size_t relu6);
}
