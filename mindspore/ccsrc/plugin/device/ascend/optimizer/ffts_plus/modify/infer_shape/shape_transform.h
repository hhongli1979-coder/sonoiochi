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

#ifndef MINDSPORE_CCSRC_PLUGIN_DEVICE_ASCEND_OPTIMIZER_FFTSPLUS_SHAPE_TRANSFORM_H_
#define MINDSPORE_CCSRC_PLUGIN_DEVICE_ASCEND_OPTIMIZER_FFTSPLUS_SHAPE_TRANSFORM_H_
#include <vector>
#include <string>
#include <mutex>
#include <functional>
#include <map>

namespace mindspore {
namespace opt {
struct ShapeTransform {
  std::string src_format;
  std::string dst_format;
  std::vector<int64_t> src_shape;
  std::vector<int64_t> dst_shape;
};

using TransformFunc = std::function<bool(ShapeTransform *)>;
using MapStrategy = std::map<std::vector<std::string>, std::vector<std::string>>;

struct QueryParam {
  std::string format;
  size_t dimension;
  bool operator<(const QueryParam &param) const {
    return format < param.format || (format == param.format && dimension < param.dimension);
  }
};

enum class TransformStrategy { ONEAXIS_TO_ONEAXIS = 0, TWOAXIS_TO_ONEAXIS, ONEAXIS_TO_TWOAXIS, TRANSFORM_STRATEGY_MAX };

struct FormatAxisMap {
  std::vector<int64_t> src_axis_value;
  std::vector<int64_t> dst_axis_value;
  std::vector<int64_t> slices;
  std::vector<std::string> dst_axis_name;
  TransformStrategy strategy{TransformStrategy::ONEAXIS_TO_ONEAXIS};
};

class TuneShapeTransform {
 public:
  static TuneShapeTransform &GetInstance();
  bool CheckSupportFormatMap(const QueryParam &src_param, const QueryParam &dst_param);

  bool Trans5hdTo4d(ShapeTransform *transform_params);
  bool Trans4dTo5hd(ShapeTransform *transform_params);
  bool Trans4dTo4d(ShapeTransform *transform_params);
  bool Trans5hdToSpecial4d(ShapeTransform *transform_params);
  bool TransNzToNchw(ShapeTransform *transform_params);

  bool Progress(ShapeTransform *transform_params);

 private:
  TuneShapeTransform();
  ~TuneShapeTransform();
  void Init();
  void Delete();

  void RegistMapping();
  void RegistMapTabel(const std::vector<QueryParam> &src_param, const std::vector<QueryParam> &dst_param,
                      const TransformFunc &func);

  std::string GenSearchKey(const std::string &src_format, const size_t src_dimention, const std::string &dst_format,
                           const size_t dst_dimention);
  bool GeneralTransform(ShapeTransform *transform_params, const MapStrategy &map_strategy);
  bool CreateMap(const ShapeTransform &transform_params, const MapStrategy &map_strategy,
                 std::vector<FormatAxisMap> *format_axis_list);
  bool MapRun(const std::vector<FormatAxisMap> &format_axis_list, std::map<std::string, int64_t> *res);
  TransformStrategy GenStrategy(const int64_t src_dim, const int64_t dst_dim);
  bool CheckParamValid(const QueryParam &param);

  std::vector<int64_t> InorderByFormat(const std::string &input_format, const std::vector<int64_t> &input_shape,
                                       const std::map<std::string, int64_t> &res_map);

  std::mutex mutex_;
  std::map<std::string, TransformFunc> shape_conversion_map_;
};
}  // namespace opt
}  // namespace mindspore
#endif  // MINDSPORE_CCSRC_PLUGIN_DEVICE_ASCEND_OPTIMIZER_FFTSPLUS_SHAPE_TRANSFORM_H_
