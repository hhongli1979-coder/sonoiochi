/**
 * Copyright 2024 Huawei Technologies Co., Ltd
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
#ifndef MINDSPORE_CORE_BASE_FLOAT8_H_
#define MINDSPORE_CORE_BASE_FLOAT8_H_

#include <type_traits>
#include <cmath>
#include <climits>
#include <cstdint>
#include <cstring>
#include <ostream>
#include <limits>
#include <functional>
#include "third_party/securec/include/securec.h"

// Implement Float8 for mindspore, inspired by Eigen::half.
namespace mindspore {
class Float8 {
 public:
  static constexpr uint16_t value_mask = 0x7fff;
  static constexpr uint16_t inf_value = 0x7f80;
  static constexpr uint16_t nan_value = 0x7fc0;
  static constexpr uint16_t true_value = 0x3c00;
  static constexpr uint32_t f32_inf_value = 0x7f800000;

  Float8() = default;
  ~Float8() = default;

  Float8(const Float8 &other) noexcept = default;
  Float8(Float8 &&other) noexcept = default;

  Float8 &operator=(const Float8 &other) noexcept = default;
  Float8 &operator=(Float8 &&other) noexcept = default;

  static Float8 FromRaw(uint8_t v) {
    Float8 f{};
    f.value_ = v;
    return f;
  }

  explicit Float8(float f) : value_(FromFloat32(f)) {}
//  explicit Float8(bool b) : value_(b ? true_value : 0) {}
  template <typename T>
  explicit Float8(const T &v) : value_(FromFloat32(static_cast<float>(v))) {}

  uint8_t value() const { return value_; }

  template <typename T>
  explicit operator T() const {
    return static_cast<T>(ToFloat32(*this));
  }

  explicit operator bool() const { return (value_ & value_mask) != 0; }
  explicit operator float() const { return ToFloat32(*this); }

  Float8 &operator+=(const Float8 &b) {
    value_ = FromFloat32(ToFloat32(*this) + ToFloat32(b));
    return *this;
  }

  Float8 &operator-=(const Float8 &b) {
    value_ = FromFloat32(ToFloat32(*this) - ToFloat32(b));
    return *this;
  }

  Float8 &operator*=(const Float8 &b) {
    value_ = FromFloat32(ToFloat32(*this) * ToFloat32(b));
    return *this;
  }

  Float8 &operator/=(const Float8 &b) {
    value_ = FromFloat32(ToFloat32(*this) / ToFloat32(b));
    return *this;
  }

  static float ToFloat32(const Float8 &bf16) {
    // We should use memcpy in order to respect the strict aliasing rule.
    float f32 = 0;
    uint32_t f32_tmp = bf16.value();
    f32_tmp <<= 16;
    auto ret_code = memcpy_s(&f32, sizeof(f32), &f32_tmp, sizeof(f32_tmp));
    if (ret_code != 0) {
      return f32_inf_value;
    }
    return f32;
  }

 private:
  static uint8_t FromFloat32(float f32, bool saturate=false) {
    uint32_t b;
    std::memcpy(&b, &f32, sizeof(b));
    uint8_t val;
    val = static_cast<uint8_t>((b & 0x80000000) >> 24);  // sign
    if ((b & 0x7fffffff) == 0x7f800000) {                // infinity
      if (saturate) {
        val |= 126;
      } else {
        val |= 0x7f;
      }
    } else if ((b & 0x7F800000) == 0x7F800000) {  // NaN
      val |= 0x7f;
    } else {
      auto e = static_cast<uint8_t>((b & 0x7F800000) >> 23);  // exponent
      auto m = static_cast<uint32_t>(b & 0x007FFFFF);         // mantissa
      if (e != 0) {
        if (e < 117) {
        } else if (e < 121) {
          // denormalized number
          auto d = 120 - e;
          if (d < 3) {
            val |= 1 << (2 - d);
            val |= m >> (21 + d);
          } else if (m > 0) {
            val |= 1;
          }
          auto mask = 1 << (20 + d);
          if ((m & mask) &&
              ((val & 1) || ((m & (mask - 1)) > 0) || ((m & mask) && (m & (mask << 1)) && ((m & (mask - 1)) == 0)))) {
            // rounding
            val += 1;
          }
        } else if (e < 136) {
          // normalized number
          auto ex = e - 120;
          if (ex == 0) {
            val |= 0x4;
            val |= m >> 21;
          } else {
            val |= ex << 3;
            val |= m >> 20;
            if ((val & 0x7F) == 0x7F) {
              val &= 0xFE;
            }
          }
          if ((m & 0x80000) && ((m & 0x100000) || (m & 0x7FFFF))) {
            if ((val & 0x7F) < 0x7E) {
              // rounding
              val += 1;
            } else if (!saturate) {
              val |= 0x7F;
            }
          }
        } else if (saturate) {
          val |= 126;  // 0b01111110
        } else {
          val |= 0x7F;
        }
      }
    }
    return val;
  }

  uint8_t value_;
};

inline Float8 operator+(const Float8 &a, const Float8 &b) {
  return Float8(static_cast<float>(a) + static_cast<float>(b));
}

inline Float8 operator*(const Float8 &a, const Float8 &b) {
  return Float8(static_cast<float>(a) * static_cast<float>(b));
}

inline Float8 operator-(const Float8 &a, const Float8 &b) {
  return Float8(static_cast<float>(a) - static_cast<float>(b));
}

inline Float8 operator/(const Float8 &a, const Float8 &b) {
  return Float8(static_cast<float>(a) / static_cast<float>(b));
}

// Division by an size_t. Do it in full float precision to avoid
// accuracy issues in converting the denominator to float8.
inline Float8 operator/(const Float8 &a, size_t b) { return Float8(static_cast<float>(a) / static_cast<float>(b)); }

inline Float8 operator-(const Float8 &a) {
  constexpr uint8_t sign_mask = 0x80;
  return Float8::FromRaw(a.value() ^ sign_mask);
}

inline bool operator==(const Float8 &a, const Float8 &b) {
  return std::equal_to<float>()(static_cast<float>(a), static_cast<float>(b));
}

inline bool operator!=(const Float8 &a, const Float8 &b) {
  return std::not_equal_to<float>()(static_cast<float>(a), static_cast<float>(b));
}

inline bool operator<(const Float8 &a, const Float8 &b) { return static_cast<float>(a) < static_cast<float>(b); }
inline bool operator<=(const Float8 &a, const Float8 &b) { return static_cast<float>(a) <= static_cast<float>(b); }
inline bool operator>(const Float8 &a, const Float8 &b) { return static_cast<float>(a) > static_cast<float>(b); }
inline bool operator>=(const Float8 &a, const Float8 &b) { return static_cast<float>(a) >= static_cast<float>(b); }

inline std::ostream &operator<<(std::ostream &os, const Float8 &v) { return (os << static_cast<float>(v)); }

}  // namespace mindspore

using float8 = mindspore::Float8;

namespace std {
template <>
struct hash<float8> {
  std::size_t operator()(const float8 &bf16) const noexcept { return static_cast<std::size_t>(bf16.value()); }
};

template <>
struct is_floating_point<float8> : public std::true_type {};

template <>
struct is_signed<float8> : public std::true_type {};

template <>
struct numeric_limits<float8> {
  static constexpr bool is_specialized = true;
  static constexpr bool is_signed = true;
  static constexpr bool is_integer = false;
  static constexpr bool is_exact = false;
  static constexpr bool has_infinity = true;
  static constexpr bool has_quiet_NaN = true;
  static constexpr bool has_signaling_NaN = true;
  static constexpr std::float_denorm_style has_denorm = numeric_limits<float>::has_denorm;
  static constexpr bool has_denorm_loss = numeric_limits<float>::has_denorm_loss;
  static constexpr std::float_round_style round_style = numeric_limits<float>::round_style;
  static constexpr bool is_iec559 = false;
  static constexpr bool is_bounded = true;
  static constexpr bool is_modulo = false;
  static constexpr int digits = 8;
  static constexpr int digits10 = 2;
  static constexpr int max_digits10 = 4;
  static constexpr int radix = 2;
  static constexpr int min_exponent = -125;
  static constexpr int min_exponent10 = -37;
  static constexpr int max_exponent = 128;
  static constexpr int max_exponent10 = 38;
  static constexpr bool traps = numeric_limits<float>::traps;
  static constexpr bool tinyness_before = numeric_limits<float>::tinyness_before;

  static constexpr uint8_t raw_min = 0x0080;
  static constexpr uint8_t raw_max = 0x7f7f;
  static constexpr uint8_t raw_lowest = 0xff7f;
  static constexpr uint8_t raw_epsilon = 0x3c00;
  static constexpr uint8_t raw_round_error = 0x3f00;
  static constexpr uint8_t raw_infinity = 0x7f80;
  static constexpr uint8_t raw_quiet_nan = 0x7fc0;
  static constexpr uint8_t raw_signaling_nan = 0x7f80;
  static constexpr uint8_t raw_denorm_min = 0x0001;

  static float8(min)() noexcept { return float8::FromRaw(raw_min); }
  static float8(max)() noexcept { return float8::FromRaw(raw_max); }
  static float8 lowest() noexcept { return float8::FromRaw(raw_lowest); }
  static float8 epsilon() noexcept { return float8::FromRaw(raw_epsilon); }
  static float8 round_error() noexcept { return float8::FromRaw(raw_round_error); }
  static float8 infinity() noexcept { return float8::FromRaw(raw_infinity); }
  static float8 quiet_NaN() noexcept { return float8::FromRaw(raw_quiet_nan); }
  static float8 signaling_NaN() noexcept { return float8::FromRaw(raw_signaling_nan); }
  static float8 denorm_min() noexcept { return float8::FromRaw(raw_denorm_min); }
};

// If std::numeric_limits<T> is specialized, should also specialize
// std::numeric_limits<const T>, std::numeric_limits<volatile T>, and
// std::numeric_limits<const volatile T>
// https://stackoverflow.com/a/16519653/
template <>
struct numeric_limits<const mindspore::Float8> : private numeric_limits<mindspore::Float8> {};
template <>
struct numeric_limits<volatile mindspore::Float8> : private numeric_limits<mindspore::Float8> {};
template <>
struct numeric_limits<const volatile mindspore::Float8> : private numeric_limits<mindspore::Float8> {};
}  // namespace std

// Implements standard math functions for float8.
inline bool(isinf)(const float8 &a) { return (a.value() & float8::value_mask) == float8::inf_value; }
inline bool(isnan)(const float8 &a) { return (a.value() & float8::value_mask) > float8::inf_value; }
inline bool(isfinite)(const float8 &a) { return !(isinf(a)) && !(isnan(a)); }
inline float8 abs(const float8 &a) { return float8::FromRaw(a.value() & float8::value_mask); }
inline float8 exp(const float8 &a) { return float8(::expf(static_cast<float>(a))); }
inline float8 log(const float8 &a) { return float8(::logf(static_cast<float>(a))); }
inline float8 log1p(const float8 &a) { return float8(::log1pf(static_cast<float>(a))); }
inline float8 log10(const float8 &a) { return float8(::log10f(static_cast<float>(a))); }
inline float8 sqrt(const float8 &a) { return float8(::sqrtf(static_cast<float>(a))); }
inline float8 sin(const float8 &a) { return float8(::sinf(static_cast<float>(a))); }
inline float8 cos(const float8 &a) { return float8(::cosf(static_cast<float>(a))); }
inline float8 tan(const float8 &a) { return float8(::tanf(static_cast<float>(a))); }
inline float8 tanh(const float8 &a) { return float8(::tanhf(static_cast<float>(a))); }
inline float8 floor(const float8 &a) { return float8(::floorf(static_cast<float>(a))); }
inline float8 ceil(const float8 &a) { return float8(::ceilf(static_cast<float>(a))); }
inline float8(min)(const float8 &a, const float8 &b) { return b < a ? b : a; }
inline float8(max)(const float8 &a, const float8 &b) { return a < b ? b : a; }
inline float8 pow(const float8 &a, const float8 &b) {
  return float8(::powf(static_cast<float>(a), static_cast<float>(b)));
}

inline float bfloat_to_float(const float8 &h) { return static_cast<float>(h); }

#endif  // MINDSPORE_CORE_BASE_FLOAT8_H_
