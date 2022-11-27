/**
 * Copyright 2021 Huawei Technologies Co., Ltd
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

#ifndef MINDSPORE_LITE_TOOLS_CONVERTER_QUANTIZER_QUANT_PARAM_UTIL_H_
#define MINDSPORE_LITE_TOOLS_CONVERTER_QUANTIZER_QUANT_PARAM_UTIL_H_

#include <vector>
#include <memory>
#include <map>
#include <string>
#include "ir/tensor.h"
#include "ir/anf.h"
#include "include/errorcode.h"

namespace mindspore::lite::quant {
constexpr auto kAttrScaleName = "scale";
constexpr auto kAttrZeroPointName = "zeroPoint";
constexpr auto kAttrMinName = "min";
constexpr auto kAttrMaxName = "max";
constexpr auto kAttrNarrowRangeName = "narrowRange";
constexpr auto kAttrBitNumberName = "bitNumber";
constexpr auto kAttrInitedName = "inited";
constexpr auto kAttrVarCorrName = "varCorr";
constexpr auto kAttrMeanCorrName = "meanCorr";
constexpr auto kAttrDstDtypeName = "dstDtype";
constexpr auto kAttrRoundTypeName = "roundType";
constexpr auto kAttrMultiplierName = "multiplier";
constexpr auto kAttrQuantTypeName = "quant_type";

struct LinearQuantParam {
  std::vector<double> scale;
  std::vector<int> zeroPoint;
  std::vector<double> min;
  std::vector<double> max;
  bool narrowRange = true;
  int numberBit = 8;
  bool inited = false;
  std::vector<float> varCorr;
  std::vector<float> meanCorr;
  int dstDtype = 32;
  int roundType = 1;
  int multiplier = 1;
};
using QuantParamVector = std::vector<LinearQuantParam>;

class ScaleValue : public Value {
 public:
  explicit ScaleValue(std::vector<double> scales) { scales_.assign(scales.cbegin(), scales.cend()); }
  ~ScaleValue() = default;

  MS_DECLARE_PARENT(ScaleValue, Value);

  bool operator==(const Value &rhs) const override {
    if (rhs.isa<ScaleValue>()) {
      auto other_holder = static_cast<const ScaleValue &>(rhs);
      auto scale_rhs = other_holder.Scale();
      if (scale_rhs.size() != this->scales_.size()) {
        return false;
      }
      auto *params = reinterpret_cast<const int8_t *>(this->scales_.data());
      auto *params_rhs = reinterpret_cast<const int8_t *>(scale_rhs.data());
      for (size_t i = 0; i < scale_rhs.size(); ++i) {
        if (params[i] != params_rhs[i]) {
          return false;
        }
      }
    } else {
      return false;
    }
    return true;
  }

  ScaleValue(const ScaleValue &obj) { scales_ = obj.scales_; }
  std::vector<double> Scale() { return scales_; }

 private:
  std::vector<double> scales_;
};
using ScaleValuePtr = std::shared_ptr<ScaleValue>;

class ZeroPointValue : public Value {
 public:
  explicit ZeroPointValue(std::vector<int> zero_points) {
    zero_points_.assign(zero_points.cbegin(), zero_points.cend());
  }
  ~ZeroPointValue() = default;

  MS_DECLARE_PARENT(ZeroPointValue, Value);

  bool operator==(const Value &rhs) const override {
    if (rhs.isa<ZeroPointValue>()) {
      auto other_holder = static_cast<const ZeroPointValue &>(rhs);
      auto zero_point_rhs = other_holder.ZeroPoint();
      if (zero_point_rhs.size() != this->zero_points_.size()) {
        return false;
      }
      auto *params = reinterpret_cast<const int8_t *>(this->zero_points_.data());
      auto *params_rhs = reinterpret_cast<const int8_t *>(zero_point_rhs.data());
      for (size_t i = 0; i < zero_point_rhs.size(); ++i) {
        if (params[i] != params_rhs[i]) {
          return false;
        }
      }
    } else {
      return false;
    }
    return true;
  }

  ZeroPointValue(const ZeroPointValue &obj) { zero_points_ = obj.zero_points_; }
  std::vector<int> ZeroPoint() { return zero_points_; }

 private:
  std::vector<int> zero_points_;
};
using ZeroPointValuePtr = std::shared_ptr<ZeroPointValue>;

class MinValue : public Value {
 public:
  explicit MinValue(std::vector<double> minmums) { minmums_.assign(minmums.cbegin(), minmums.cend()); }
  ~MinValue() = default;

  MS_DECLARE_PARENT(MinValue, Value);

  bool operator==(const Value &rhs) const override {
    if (rhs.isa<MinValue>()) {
      auto other_holder = static_cast<const MinValue &>(rhs);
      auto min_rhs = other_holder.Min();
      if (min_rhs.size() != this->minmums_.size()) {
        return false;
      }
      auto *params = reinterpret_cast<const int8_t *>(this->minmums_.data());
      auto *params_rhs = reinterpret_cast<const int8_t *>(min_rhs.data());
      for (size_t i = 0; i < min_rhs.size(); ++i) {
        if (params[i] != params_rhs[i]) {
          return false;
        }
      }
    } else {
      return false;
    }
    return true;
  }

  MinValue(const MinValue &obj) { minmums_ = obj.minmums_; }
  std::vector<double> Min() { return minmums_; }

 private:
  std::vector<double> minmums_;
};
using MinValuePtr = std::shared_ptr<MinValue>;

class MaxValue : public Value {
 public:
  explicit MaxValue(std::vector<double> maxmums) { maxmums_.assign(maxmums.cbegin(), maxmums.cend()); }
  ~MaxValue() = default;

  MS_DECLARE_PARENT(MaxValue, Value);

  bool operator==(const Value &rhs) const override {
    if (rhs.isa<MaxValue>()) {
      auto other_holder = static_cast<const MaxValue &>(rhs);
      auto max_rhs = other_holder.Max();
      if (max_rhs.size() != this->maxmums_.size()) {
        return false;
      }
      auto *params = reinterpret_cast<const int8_t *>(this->maxmums_.data());
      auto *params_rhs = reinterpret_cast<const int8_t *>(max_rhs.data());
      for (size_t i = 0; i < max_rhs.size(); ++i) {
        if (params[i] != params_rhs[i]) {
          return false;
        }
      }
    } else {
      return false;
    }
    return true;
  }

  MaxValue(const MaxValue &obj) { maxmums_ = obj.maxmums_; }
  std::vector<double> Max() { return maxmums_; }

 private:
  std::vector<double> maxmums_;
};
using MaxValuePtr = std::shared_ptr<MaxValue>;

class NarrowRangeValue : public Value {
 public:
  explicit NarrowRangeValue(bool narrow_range) { narrow_range_ = narrow_range; }
  ~NarrowRangeValue() = default;

  MS_DECLARE_PARENT(NarrowRangeValue, Value);

  bool operator==(const Value &rhs) const override {
    if (rhs.isa<NarrowRangeValue>()) {
      auto other_holder = static_cast<const NarrowRangeValue &>(rhs);
      auto narrow_range_rhs = other_holder.NarrowRange();
      if (narrow_range_rhs != this->narrow_range_) {
        return false;
      }
    } else {
      return false;
    }
    return true;
  }

  NarrowRangeValue(const NarrowRangeValue &obj) { narrow_range_ = obj.narrow_range_; }
  bool NarrowRange() { return narrow_range_; }

 private:
  bool narrow_range_{true};
};
using NarrowRangeValuePtr = std::shared_ptr<NarrowRangeValue>;

class BitNumberValue : public Value {
 public:
  explicit BitNumberValue(int bit_number) { bit_number_ = bit_number; }
  ~BitNumberValue() = default;

  MS_DECLARE_PARENT(BitNumberValue, Value);

  bool operator==(const Value &rhs) const override {
    if (rhs.isa<BitNumberValue>()) {
      auto other_holder = static_cast<const BitNumberValue &>(rhs);
      auto bit_number_rhs = other_holder.BitNumber();
      if (bit_number_rhs != this->bit_number_) {
        return false;
      }
    } else {
      return false;
    }
    return true;
  }

  BitNumberValue(const BitNumberValue &obj) { bit_number_ = obj.bit_number_; }
  int BitNumber() { return bit_number_; }

 private:
  int bit_number_{8};
};
using BitNumberValuePtr = std::shared_ptr<BitNumberValue>;

class InitedValue : public Value {
 public:
  explicit InitedValue(bool inited) { inited_ = inited; }
  ~InitedValue() = default;

  MS_DECLARE_PARENT(InitedValue, Value);

  bool operator==(const Value &rhs) const override {
    if (rhs.isa<InitedValue>()) {
      auto other_holder = static_cast<const InitedValue &>(rhs);
      auto inited_rhs = other_holder.Inited();
      if (inited_rhs != this->inited_) {
        return false;
      }
    } else {
      return false;
    }
    return true;
  }

  InitedValue(const InitedValue &obj) { inited_ = obj.inited_; }
  bool Inited() { return inited_; }

 private:
  bool inited_{false};
};
using InitedValuePtr = std::shared_ptr<InitedValue>;

class VarCorrValue : public Value {
 public:
  explicit VarCorrValue(std::vector<float> var_corrs) { var_corrs_.assign(var_corrs.cbegin(), var_corrs.cend()); }
  ~VarCorrValue() = default;

  MS_DECLARE_PARENT(VarCorrValue, Value);

  bool operator==(const Value &rhs) const override {
    if (rhs.isa<VarCorrValue>()) {
      auto other_holder = static_cast<const VarCorrValue &>(rhs);
      auto var_corr_rhs = other_holder.VarCorr();
      if (var_corr_rhs.size() != this->var_corrs_.size()) {
        return false;
      }
      auto *params = reinterpret_cast<const int8_t *>(this->var_corrs_.data());
      auto *params_rhs = reinterpret_cast<const int8_t *>(var_corr_rhs.data());
      for (size_t i = 0; i < var_corr_rhs.size(); ++i) {
        if (params[i] != params_rhs[i]) {
          return false;
        }
      }
    } else {
      return false;
    }
    return true;
  }

  VarCorrValue(const VarCorrValue &obj) { var_corrs_ = obj.var_corrs_; }
  std::vector<float> VarCorr() { return var_corrs_; }

 private:
  std::vector<float> var_corrs_;
};
using VarCorrValuePtr = std::shared_ptr<VarCorrValue>;

class MeanCorrValue : public Value {
 public:
  explicit MeanCorrValue(std::vector<float> mean_corrs) { mean_corrs_.assign(mean_corrs.cbegin(), mean_corrs.cend()); }
  ~MeanCorrValue() = default;

  MS_DECLARE_PARENT(MeanCorrValue, Value);

  bool operator==(const Value &rhs) const override {
    if (rhs.isa<MeanCorrValue>()) {
      auto other_holder = static_cast<const MeanCorrValue &>(rhs);
      auto mean_corr_rhs = other_holder.MeanCorr();
      if (mean_corr_rhs.size() != this->mean_corrs_.size()) {
        return false;
      }
      auto *params = reinterpret_cast<const int8_t *>(this->mean_corrs_.data());
      auto *params_rhs = reinterpret_cast<const int8_t *>(mean_corr_rhs.data());
      for (size_t i = 0; i < mean_corr_rhs.size(); ++i) {
        if (params[i] != params_rhs[i]) {
          return false;
        }
      }
    } else {
      return false;
    }
    return true;
  }

  MeanCorrValue(const MeanCorrValue &obj) { mean_corrs_ = obj.mean_corrs_; }
  std::vector<float> MeanCorr() { return mean_corrs_; }

 private:
  std::vector<float> mean_corrs_;
};
using MeanCorrValuePtr = std::shared_ptr<MeanCorrValue>;

class DstDtypeValue : public Value {
 public:
  explicit DstDtypeValue(int dst_dtype) { dst_dtype_ = dst_dtype; }
  ~DstDtypeValue() = default;

  MS_DECLARE_PARENT(DstDtypeValue, Value);

  bool operator==(const Value &rhs) const override {
    if (rhs.isa<DstDtypeValue>()) {
      auto other_holder = static_cast<const DstDtypeValue &>(rhs);
      auto dst_dtype_rhs = other_holder.DstDtype();
      if (dst_dtype_rhs != this->dst_dtype_) {
        return false;
      }
    } else {
      return false;
    }
    return true;
  }

  DstDtypeValue(const DstDtypeValue &obj) { dst_dtype_ = obj.dst_dtype_; }
  int DstDtype() { return dst_dtype_; }

 private:
  int dst_dtype_{32};
};
using DstDtypeValuePtr = std::shared_ptr<DstDtypeValue>;

class RoundTypeValue : public Value {
 public:
  explicit RoundTypeValue(int round_type) { round_type_ = round_type; }
  ~RoundTypeValue() = default;

  MS_DECLARE_PARENT(RoundTypeValue, Value);

  bool operator==(const Value &rhs) const override {
    if (rhs.isa<RoundTypeValue>()) {
      auto other_holder = static_cast<const RoundTypeValue &>(rhs);
      auto round_type_rhs = other_holder.RoundType();
      if (round_type_rhs != this->round_type_) {
        return false;
      }
    } else {
      return false;
    }
    return true;
  }

  RoundTypeValue(const RoundTypeValue &obj) { round_type_ = obj.round_type_; }
  int RoundType() { return round_type_; }

 private:
  int round_type_{1};
};
using RoundTypeValuePtr = std::shared_ptr<RoundTypeValue>;

class MultiplierValue : public Value {
 public:
  explicit MultiplierValue(int multiplier) { multiplier_ = multiplier; }
  ~MultiplierValue() = default;

  MS_DECLARE_PARENT(RoundTypeValue, Value);

  bool operator==(const Value &rhs) const override {
    if (rhs.isa<MultiplierValue>()) {
      auto other_holder = static_cast<const MultiplierValue &>(rhs);
      auto multiplier_rhs = other_holder.Multiplier();
      if (multiplier_rhs != this->multiplier_) {
        return false;
      }
    } else {
      return false;
    }
    return true;
  }

  MultiplierValue(const MultiplierValue &obj) { multiplier_ = obj.multiplier_; }
  int Multiplier() { return multiplier_; }

 private:
  int multiplier_{1};
};
using MultiplierValuePtr = std::shared_ptr<MultiplierValue>;

class QuantTypeValue : public Value {
 public:
  explicit QuantTypeValue(int quant_type) { quant_type_ = quant_type; }
  ~QuantTypeValue() = default;

  MS_DECLARE_PARENT(QuantTypeValue, Value);

  bool operator==(const Value &rhs) const override {
    if (rhs.isa<QuantTypeValue>()) {
      auto other_holder = static_cast<const QuantTypeValue &>(rhs);
      auto quant_type_rhs = other_holder.QuantType();
      if (quant_type_rhs != this->quant_type_) {
        return false;
      }
    } else {
      return false;
    }
    return true;
  }

  QuantTypeValue(const QuantTypeValue &obj) { quant_type_ = obj.quant_type_; }
  int QuantType() { return quant_type_; }

 private:
  int quant_type_{0};
};
using QuantTypeValuePtr = std::shared_ptr<QuantTypeValue>;

QuantParamVector GetQuantParam(const tensor::TensorPtr &tensor);

int SetQuantParam(tensor::TensorPtr tensor, const std::vector<LinearQuantParam> &quant_params);
}  // namespace mindspore::lite::quant
#endif  // MINDSPORE_LITE_TOOLS_CONVERTER_QUANTIZER_QUANT_PARAM_UTIL_H_
