/**
 * Copyright 2019 Huawei Technologies Co., Ltd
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

#ifndef PREDICT_SRC_OPERATOR_CPU_INCLUDE_OP_FLOAT4_H_
#define PREDICT_SRC_OPERATOR_CPU_INCLUDE_OP_FLOAT4_H_

#include <utility>
#include "csrc/op_common.h"
#ifdef MS_USE_NEON
#include <arm_neon.h>
#endif

namespace mindspore {
namespace predict_c {
#ifdef MS_USE_NEON
struct Float4 {
  float32x4_t value;
  Float4() { value = vdupq_n_f32(0); }
  Float4(const float v) { value = vdupq_n_f32(v); }
  Float4(const Float4 &rhs) { value = rhs.value; }
  Float4(const Float4 &&rhs) { value = std::move(rhs.value); }
  float operator[](int i) { return value[i]; }
  static Float4 GetValue(const float *addr) {
    Float4 v;
    v.value = vld1q_f32(addr);
    return v;
  }
  static void SetValue(float *addr, const Float4 &v) { vst1q_f32(addr, v.value); }
  static Float4 Max(const Float4 &v1, const Float4 &v2) {
    Float4 dst;
    dst.value = vmaxq_f32(v1.value, v2.value);
    return dst;
  }
  Float4 operator+(const Float4 &rhs) {
    Float4 dst;
    dst.value = value + rhs.value;
    return dst;
  }
  Float4 operator-(const Float4 &rhs) {
    Float4 dst;
    dst.value = value - rhs.value;
    return dst;
  }
  Float4 operator*(float lr) {
    Float4 dst;
    dst.value = vmulq_n_f32(value, lr);
    return dst;
  }
  Float4 operator*(const Float4 &rhs) {
    Float4 dst;
    dst.value = value * rhs.value;
    return dst;
  }
  Float4 &operator=(const Float4 &rhs) {
    value = rhs.value;
    return *this;
  }
  Float4 &operator=(const Float4 &&lr) {
    value = std::move(lr.value);
    return *this;
  }
  Float4 operator-() {
    Float4 dst;
    dst.value = -value;
    return dst;
  }
};
#else

struct Float4 {
  float value[4];
  Float4() {}
  Float4(const float v) {
    for (int i = 0; i < 4; i++) {
      value[i] = v;
    }
  }
  Float4(const Float4& rhs) {
    for (int i = 0; i < 4; i++) {
      value[i] = rhs.value[i];
    }
  }
  static Float4 GetValue(const float* addr) {
    Float4 v;
    for (int i = 0; i < 4; i++) {
      v.value[i] = addr[i];
    }
    return v;
  }
  static void SetValue(float* addr, const Float4& v) {
    for (int i = 0; i < 4; i++) {
      addr[i] = v.value[i];
    }
  }

  Float4 operator+(const Float4& rhs) {
    Float4 dst;
    for (int i = 0; i < 4; i++) {
      dst.value[i] = value[i] + rhs.value[i];
    }
    return dst;
  }
  Float4 operator-(const Float4& rhs) {
    Float4 dst;
    for (int i = 0; i < 4; i++) {
      dst.value[i] = value[i] - rhs.value[i];
    }
    return dst;
  }
  Float4 operator*(const Float4& rhs) {
    Float4 dst;
    for (int i = 0; i < 4; i++) {
      dst.value[i] = value[i] * rhs.value[i];
    }
    return dst;
  }

  Float4 operator*(float rhs) {
    Float4 dst;
    for (int i = 0; i < 4; ++i) {
      dst.value[i] = value[i] * rhs;
    }
    return dst;
  }

  Float4& operator=(const Float4& rhs) {
    for (int i = 0; i < 4; ++i) {
      value[i] = rhs.value[i];
    }
    return *this;
  }
  Float4 operator-() {
    Float4 dst;
    for (int i = 0; i < 4; ++i) {
      dst.value[i] = -value[i];
    }
    return dst;
  }
  float operator[](int i) { return value[i]; }

  static Float4 Max(const Float4& v1, const Float4& v2) {
    Float4 dst;
    for (int i = 0; i < 4; ++i) {
      dst.value[i] = std::max(v1.value[i], v2.value[i]);
    }
    return dst;
  }
};

#endif
}  // namespace predict_c
}  // namespace mindspore

#endif  // PREDICT_SRC_OPERATOR_CPU_INCLUDE_OP_FLOAT4_H_
