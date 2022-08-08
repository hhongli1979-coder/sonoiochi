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

#include "plugin/device/ascend/optimizer/ffts_plus/modify/infer_shape/shape_transform.h"
#include <cmath>
#include <numeric>
#include <utility>
#include "include/common/utils/utils.h"

namespace mindspore {
namespace opt {
namespace {
constexpr int64_t kStrategySingleDim = 1;
constexpr int64_t kStrategyDoubleDim = 2;
constexpr char kToConnect[] = "_2_";

const QueryParam NCHW_1D{kOpFormat_NCHW, 1};
const QueryParam NHWC_1D{kOpFormat_NHWC, 1};
const QueryParam NCHW_4D{kOpFormat_NCHW, 4};
const QueryParam NHWC_4D{kOpFormat_NHWC, 4};
const QueryParam CHWN_4D{kOpFormat_CHWN, 4};
const QueryParam HWCN_4D{kOpFormat_HWCN, 4};
const QueryParam NC1HWC0_5D{kOpFormat_NC1HWC0, 5};
const QueryParam NC1HWC0_C04_5D{kOpFormat_NC1HWC0_C04, 5};
const QueryParam ND_2D{kOpFormat_ND, 2};
const QueryParam FRAC_NZ_4D{kOpFormat_FRAC_NZ, 4};
const QueryParam FRAC_NZ_6D{kOpFormat_FRAC_NZ, 6};
const QueryParam FRACTAL_Z_4D{kOpFormat_FRACTAL_Z, 4};

const std::map<QueryParam, std::vector<std::string>> kFormatToIndexMap = {{NCHW_1D, {"N"}},
                                                                          {NHWC_1D, {"N"}},
                                                                          {NCHW_4D, {"N", "C", "H", "W"}},
                                                                          {NHWC_4D, {"N", "H", "W", "C"}},
                                                                          {CHWN_4D, {"C", "H", "W", "N"}},
                                                                          {HWCN_4D, {"H", "W", "C", "N"}},
                                                                          {NC1HWC0_5D, {"N", "C1", "H", "W", "C0"}},
                                                                          {NC1HWC0_C04_5D, {"N", "C1", "H", "W", "C0"}},
                                                                          {ND_2D, {"M", "N"}},
                                                                          {FRAC_NZ_4D, {"N1", "M1", "M0", "N0"}},
                                                                          {FRAC_NZ_6D, {"a", "b", "c", "d", "e", "f"}},
                                                                          {FRACTAL_Z_4D, {"C1HW", "N1", "N0", "C0"}}};

std::string TransDefaultFormat(const std::string &orig_format, size_t shape_size) {
  if (orig_format != kOpFormat_DEFAULT) {
    return orig_format;
  }
  std::string ret_format = shape_size == kNCHWShapeSize ? kOpFormat_NCHW : kOpFormat_ND;
  return ret_format;
}
}  // namespace

TuneShapeTransform &TuneShapeTransform::GetInstance() {
  static TuneShapeTransform instance;
  return instance;
}

TuneShapeTransform::TuneShapeTransform() { Init(); }

TuneShapeTransform::~TuneShapeTransform() { Delete(); }

void TuneShapeTransform::Init() {
  std::lock_guard<std::mutex> _(mutex_);
  RegistMapping();
}

void TuneShapeTransform::Delete() {
  std::lock_guard<std::mutex> _(mutex_);
  shape_conversion_map_.clear();
}

void TuneShapeTransform::RegistMapping() {
  // {Src QueryParam, Dst QueryParam}, TransformFunc
  const std::map<std::pair<std::vector<QueryParam>, std::vector<QueryParam>>, TransformFunc> kRegistMap = {
    {{{NC1HWC0_5D, NC1HWC0_C04_5D}, {NCHW_4D, NHWC_4D, CHWN_4D, HWCN_4D}},
     std::bind(&TuneShapeTransform::Trans5hdTo4d, this, std::placeholders::_1)},
    {{{NCHW_4D, NHWC_4D}, {NC1HWC0_5D, NC1HWC0_C04_5D}},
     std::bind(&TuneShapeTransform::Trans4dTo5hd, this, std::placeholders::_1)},
    {{{NCHW_4D}, {NHWC_4D}}, std::bind(&TuneShapeTransform::Trans4dTo4d, this, std::placeholders::_1)},
    {{{NC1HWC0_5D, NC1HWC0_C04_5D}, {NCHW_1D, NHWC_1D}},
     std::bind(&TuneShapeTransform::Trans5hdToSpecial4d, this, std::placeholders::_1)},
    {{{FRAC_NZ_6D}, {NCHW_4D, NHWC_4D}}, std::bind(&TuneShapeTransform::TransNzToNchw, this, std::placeholders::_1)}};

  for (const auto &iter : kRegistMap) {
    const auto &src_param = iter.first.first;
    const auto &dst_param = iter.first.second;
    RegistMapTabel(src_param, dst_param, iter.second);
  }
}

void TuneShapeTransform::RegistMapTabel(const std::vector<QueryParam> &src_param,
                                        const std::vector<QueryParam> &dst_param, const TransformFunc &func) {
  for (const auto &src_iter : src_param) {
    for (const auto &dst_iter : dst_param) {
      shape_conversion_map_.emplace(
        GenSearchKey(src_iter.format, src_iter.dimension, dst_iter.format, dst_iter.dimension), func);
    }
  }
}

std::string TuneShapeTransform::GenSearchKey(const std::string &src_format, const size_t src_dimention,
                                             const std::string &dst_format, const size_t dst_dimention) {
  std::stringstream ss;
  ss << src_format << src_dimention << kToConnect << dst_format << dst_dimention;
  std::string gen_search_key = ss.str();
  return gen_search_key;
}

bool TuneShapeTransform::GeneralTransform(ShapeTransform *transform_params, const MapStrategy &map_strategy) {
  std::vector<FormatAxisMap> format_axis_list;
  bool ret = CreateMap(*transform_params, map_strategy, &format_axis_list);
  if (!ret) {
    MS_LOG(ERROR) << "CreateMap Failed!";
    return false;
  }

  std::map<std::string, int64_t> res;
  ret = MapRun(format_axis_list, &res);
  if (!ret) {
    MS_LOG(ERROR) << "MapRun Failed!";
    return false;
  }

  transform_params->dst_shape = InorderByFormat(transform_params->dst_format, transform_params->dst_shape, res);
  return true;
}

std::vector<int64_t> TuneShapeTransform::InorderByFormat(const std::string &input_format,
                                                         const std::vector<int64_t> &input_shape,
                                                         const std::map<std::string, int64_t> &res_map) {
  std::vector<int64_t> res;
  QueryParam in_param{input_format, input_shape.size()};
  auto src_iter = kFormatToIndexMap.find(in_param);
  if (src_iter == kFormatToIndexMap.end()) {
    MS_LOG(ERROR) << "Current format" << in_param.format << " and " << in_param.dimension << " is invalid.";
    return res;
  }
  for (const auto &iter_axis : src_iter->second) {
    auto iter_axis_value = res_map.find(iter_axis);
    if (iter_axis_value == res_map.end()) {
      auto index = std::find(src_iter->second.begin(), src_iter->second.end(), iter_axis);
      if (index == src_iter->second.end()) {
        return res;
      }
      auto pos = index - src_iter->second.begin();
      (void)res.emplace_back(input_shape.at(pos));
    } else {
      (void)res.emplace_back(iter_axis_value->second);
    }
  }
  return res;
}

bool TuneShapeTransform::CreateMap(const ShapeTransform &transform_params, const MapStrategy &map_strategy,
                                   std::vector<FormatAxisMap> *format_axis_list) {
  QueryParam in_param{transform_params.src_format, transform_params.src_shape.size()};
  auto src_iter = kFormatToIndexMap.find(in_param);
  if (src_iter == kFormatToIndexMap.end()) {
    MS_LOG(ERROR) << "Current format" << in_param.format << " and " << in_param.dimension << " is invalid.";
    return false;
  }
  QueryParam out_param{transform_params.dst_format, transform_params.dst_shape.size()};
  auto dst_iter = kFormatToIndexMap.find(out_param);
  if (dst_iter == kFormatToIndexMap.end()) {
    MS_LOG(ERROR) << "Current format" << out_param.format << " and " << out_param.dimension << " is invalid.";
    return false;
  }

  for (auto &map_iter : map_strategy) {
    FormatAxisMap format_axis = {};
    for (const auto &axis_iter : map_iter.second) {
      auto index = std::find(dst_iter->second.begin(), dst_iter->second.end(), axis_iter);
      if (index == dst_iter->second.end()) {
        return false;
      }
      auto pos = index - dst_iter->second.begin();
      (void)format_axis.dst_axis_value.emplace_back(transform_params.dst_shape.at(pos));
      (void)format_axis.dst_axis_name.emplace_back(axis_iter);
    }

    for (const auto &axis_iter : map_iter.first) {
      auto index = std::find(src_iter->second.begin(), src_iter->second.end(), axis_iter);
      if (index == src_iter->second.end()) {
        return false;
      }
      auto pos = index - src_iter->second.begin();
      (void)format_axis.src_axis_value.emplace_back(transform_params.src_shape.at(pos));
    }

    format_axis.strategy = GenStrategy(map_iter.first.size(), map_iter.second.size());
    (void)format_axis_list->emplace_back(format_axis);
  }
  return true;
}

bool TuneShapeTransform::MapRun(const std::vector<FormatAxisMap> &format_axis_list,
                                std::map<std::string, int64_t> *res) {
  for (const auto &iter : format_axis_list) {
    switch (iter.strategy) {
      case TransformStrategy::ONEAXIS_TO_ONEAXIS: {
        if (iter.dst_axis_name.empty() || iter.src_axis_value.empty()) {
          return false;
        }
        res->emplace(std::make_pair(iter.dst_axis_name[0], iter.src_axis_value[0]));
        break;
      }
      case TransformStrategy::TWOAXIS_TO_ONEAXIS: {
        if (iter.dst_axis_name.empty() || iter.dst_axis_value.empty() || iter.src_axis_value.size() < 2) {
          return false;
        }
        int64_t slices = iter.src_axis_value[0] * iter.src_axis_value[1];
        if (iter.dst_axis_value[0] < slices) {
          res->emplace(std::make_pair(iter.dst_axis_name[0], iter.dst_axis_value[0]));
        } else {
          res->emplace(std::make_pair(iter.dst_axis_name[0], slices));
        }
        break;
      }
      case TransformStrategy::ONEAXIS_TO_TWOAXIS: {
        if (iter.src_axis_value.empty() || iter.dst_axis_value.size() < 2 || iter.dst_axis_name.size() < 2) {
          return false;
        }
        if (iter.dst_axis_value[1] == 0) {
          return false;
        }
        int64_t slices = std::ceil(iter.src_axis_value[0] * 1.0 / iter.dst_axis_value[1]);
        if (iter.dst_axis_value[0] < slices) {
          res->emplace(std::make_pair(iter.dst_axis_name[0], iter.dst_axis_value[0]));
        } else {
          res->emplace(std::make_pair(iter.dst_axis_name[0], slices));
        }
        break;
      }
      default: {
        MS_LOG(ERROR) << "Strategy is not supported!";
        return false;
      }
    }
  }
  return true;
}

TransformStrategy TuneShapeTransform::GenStrategy(const int64_t src_dim, const int64_t dst_dim) {
  if (src_dim == kStrategySingleDim && dst_dim == kStrategySingleDim) {
    return TransformStrategy::ONEAXIS_TO_ONEAXIS;
  }
  if (src_dim == kStrategySingleDim && dst_dim == kStrategyDoubleDim) {
    return TransformStrategy::ONEAXIS_TO_TWOAXIS;
  }
  if (src_dim == kStrategyDoubleDim && dst_dim == kStrategySingleDim) {
    return TransformStrategy::TWOAXIS_TO_ONEAXIS;
  }
  return TransformStrategy::TRANSFORM_STRATEGY_MAX;
}

bool TuneShapeTransform::Trans5hdTo4d(ShapeTransform *transform_params) {
  const MapStrategy map_strategy = {
    {{"N"}, {"N"}},
    {{"C1", "C0"}, {"C"}},
    {{"H"}, {"H"}},
    {{"W"}, {"W"}},
  };

  bool ret = GeneralTransform(transform_params, map_strategy);
  if (!ret) {
    MS_LOG(ERROR) << "Transform NC1HWC0 to 4D failed!";
  }
  return ret;
}

bool TuneShapeTransform::Trans4dTo4d(ShapeTransform *transform_params) {
  const MapStrategy map_strategy = {
    {{"N"}, {"N"}},
    {{"C"}, {"C"}},
    {{"H"}, {"H"}},
    {{"W"}, {"W"}},
  };

  bool ret = GeneralTransform(transform_params, map_strategy);
  if (!ret) {
    MS_LOG(ERROR) << "Transform 4D to 4D failed!";
  }
  return ret;
}

bool TuneShapeTransform::Trans4dTo5hd(ShapeTransform *transform_params) {
  const MapStrategy map_strategy = {
    {{"N"}, {"N"}},
    {{"C"}, {"C1", "C0"}},
    {{"H"}, {"H"}},
    {{"W"}, {"W"}},
  };

  bool ret = GeneralTransform(transform_params, map_strategy);
  if (!ret) {
    MS_LOG(ERROR) << "Transform 4D to NC1HWC0 failed!";
  }
  return ret;
}

bool TuneShapeTransform::Trans5hdToSpecial4d(ShapeTransform *transform_params) {
  std::vector<int64_t> shape = {std::accumulate(transform_params->src_shape.begin(), transform_params->src_shape.end(),
                                                1, std::multiplies<int64_t>())};
  transform_params->dst_shape = shape;
  return true;
}

bool TuneShapeTransform::TransNzToNchw(ShapeTransform *transform_params) {
  const MapStrategy map_strategy = {
    {{"a"}, {"N"}},
    {{"b"}, {"C"}},
    {{"d", "e"}, {"H"}},
    {{"c", "f"}, {"W"}},
  };

  bool ret = GeneralTransform(transform_params, map_strategy);
  if (!ret) {
    MS_LOG(ERROR) << "Transform 4D to NC1HWC0 failed!";
  }
  return ret;
}

bool TuneShapeTransform::Progress(ShapeTransform *transform_params) {
  if (transform_params->dst_format == transform_params->src_format) {
    transform_params->dst_shape = transform_params->src_shape;
    return true;
  }

  transform_params->src_format = TransDefaultFormat(transform_params->src_format, transform_params->src_shape.size());
  transform_params->dst_format = TransDefaultFormat(transform_params->dst_format, transform_params->dst_shape.size());
  const auto &search_key = GenSearchKey(transform_params->src_format, transform_params->src_shape.size(),
                                        transform_params->dst_format, transform_params->dst_shape.size());

  std::lock_guard<std::mutex> _(mutex_);
  auto iter_function = shape_conversion_map_.find(search_key);
  if (iter_function == shape_conversion_map_.end()) {
    MS_LOG(ERROR) << "Unsupported shape and format transform! Search key: " << search_key;
    return false;
  }
  bool ret = (iter_function->second)(transform_params);
  if (!ret) {
    MS_LOG(ERROR) << "Transform failed!";
    return false;
  }
  return true;
}

bool TuneShapeTransform::CheckParamValid(const QueryParam &param) {
  auto iter = kFormatToIndexMap.find(param);
  if (iter == kFormatToIndexMap.end()) {
    return false;
  }
  return true;
}

bool TuneShapeTransform::CheckSupportFormatMap(QueryParam src_param, QueryParam dst_param) {
  std::lock_guard<std::mutex> _(mutex_);
  src_param.format = TransDefaultFormat(src_param.format, src_param.dimension);
  dst_param.format = TransDefaultFormat(dst_param.format, dst_param.dimension);
  if (!CheckParamValid(src_param) || !CheckParamValid(dst_param)) {
    return false;
  }
  const auto &search_key = GenSearchKey(src_param.format, src_param.dimension, dst_param.format, dst_param.dimension);
  auto iter = shape_conversion_map_.find(search_key);
  if (iter == shape_conversion_map_.end()) {
    return false;
  }
  return true;
}

}  // namespace opt
}  // namespace mindspore
