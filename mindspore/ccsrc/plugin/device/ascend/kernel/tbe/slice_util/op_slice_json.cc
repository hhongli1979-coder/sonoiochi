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

#include "plugin/device/ascend/kernel/tbe/slice_util/op_slice_json.h"
#include <string>
#include <vector>
#include <memory>
#include "utils/log_adapter.h"
#include "include/common/utils/utils.h"

namespace fe {
namespace {
constexpr auto kOpCalcInfoSplitMaps = "splitMaps";
constexpr auto kOpCalcInfoReduceMaps = "reduceMaps";
constexpr auto kOpCalcInfoL1FusionEnable = "l1FusionEnable";
constexpr auto kOpCalcInfoMinTbeL1Space = "minTbeL1Space";

constexpr auto kAxisSplitMapInputList = "inputList";
constexpr auto kAxisSplitMapOutputList = "outputList";

constexpr auto kAxisReduceMapInputList = "inputList";
constexpr auto kAxisReduceMapOutputList = "outputList";

constexpr auto kInputSplitInfoIdx = "idx";
constexpr auto kInputSplitInfoAxis = "axis";
constexpr auto kInputSplitInfoHeadOverLap = "headOverLap";
constexpr auto kInputSplitInfoTailOverLap = "tailOverLap";

constexpr auto kOutputSplitInfoIdx = "idx";
constexpr auto kOutputSplitInfoAxis = "axis";

constexpr auto kInputReduceInfoIdx = "idx";
constexpr auto kInputReduceInfoAxis = "axis";

constexpr auto kOutputReduceInfoIdx = "idx";
constexpr auto kOutputReduceInfoReduceType = "reduceType";
constexpr auto kOutputReduceInfoIsAtomic = "isAtomic";
}  // namespace

void to_json(nlohmann::json &json, const OpCalcInfo &op_calc_info) {
  json = nlohmann::json{{kOpCalcInfoSplitMaps, op_calc_info.GetAxisSplitMapVec()},
                        {kOpCalcInfoReduceMaps, op_calc_info.GetAxisReduceMapVec()},
                        {kOpCalcInfoL1FusionEnable, op_calc_info.GetL1FusionEnable()},
                        {kOpCalcInfoMinTbeL1Space, op_calc_info.GetMinTbeL1Space()}};
}

void from_json(const nlohmann::json &json, OpCalcInfo &op_calc_info) {
  if (op_calc_info.IsPtrNull()) {
    if (!op_calc_info.Initialize()) {
      return;
    }
  }
  auto split_maps = json.at(kOpCalcInfoSplitMaps).get<std::vector<AxisSplitMap>>();
  op_calc_info.SetAxisSplitMaps(split_maps);
  auto reduce_maps = json.at(kOpCalcInfoReduceMaps).get<std::vector<AxisReduceMap>>();
  op_calc_info.SetAxisReduceMaps(reduce_maps);
  const auto l1_fusion_enable = json.at(kOpCalcInfoL1FusionEnable).get<OpL1FusionType>();
  op_calc_info.SetL1FusionEnable(l1_fusion_enable);
  const auto min_tbe_l1_space = json.at(kOpCalcInfoMinTbeL1Space).get<int64_t>();
  op_calc_info.SetMinTbeL1Space(min_tbe_l1_space);
}

void to_json(nlohmann::json &json, const AxisSplitMap &axis_split_map) {
  json = nlohmann::json{{kAxisSplitMapInputList, axis_split_map.GetInputSplitInfoVec()},
                        {kAxisSplitMapOutputList, axis_split_map.GetOutputSplitInfoVec()}};
}

void from_json(const nlohmann::json &json, AxisSplitMap &axis_split_map) {
  if (axis_split_map.IsPtrNull()) {
    if (!axis_split_map.Initialize()) {
      return;
    }
  }
  auto input_split_infos = json.at(kAxisSplitMapInputList).get<std::vector<InputSplitInfo>>();
  axis_split_map.SetInputSplitInfos(input_split_infos);
  auto output_split_infos = json.at(kAxisSplitMapOutputList).get<std::vector<OutputSplitInfo>>();
  axis_split_map.SetOutputSplitInfos(output_split_infos);
}

void to_json(nlohmann::json &json, const AxisReduceMap &axis_reduce_map) {
  json = nlohmann::json{{kAxisReduceMapInputList, axis_reduce_map.GetInputReduceInfoVec()},
                        {kAxisReduceMapOutputList, axis_reduce_map.GetOutputReduceInfoVec()}};
}

void from_json(const nlohmann::json &json, AxisReduceMap &axis_reduce_map) {
  if (axis_reduce_map.IsPtrNull()) {
    if (!axis_reduce_map.Initialize()) {
      return;
    }
  }
  auto input_reduce_infos = json.at(kAxisReduceMapInputList).get<std::vector<InputReduceInfo>>();
  axis_reduce_map.SetInputReduceInfos(input_reduce_infos);
  auto output_reduce_infos = json.at(kAxisReduceMapOutputList).get<std::vector<OutputReduceInfo>>();
  axis_reduce_map.SetOutputReduceInfos(output_reduce_infos);
}

void to_json(nlohmann::json &json, const InputSplitInfo &input_split_info) {
  json = nlohmann::json{{kInputSplitInfoIdx, input_split_info.GetIndex()},
                        {kInputSplitInfoAxis, input_split_info.GetAxis()},
                        {kInputSplitInfoHeadOverLap, input_split_info.GetHeadOverLap()},
                        {kInputSplitInfoTailOverLap, input_split_info.GetTailOverLap()}};
}

void from_json(const nlohmann::json &json, InputSplitInfo &input_split_info) {
  if (input_split_info.IsPtrNull()) {
    if (!input_split_info.Initialize()) {
      return;
    }
  }
  auto idx = json.at(kInputSplitInfoIdx).get<size_t>();
  input_split_info.SetIndex(idx);
  auto axis = json.at(kInputSplitInfoAxis).get<std::vector<int64_t>>();
  input_split_info.SetAxis(axis);
  auto head_over_lap = json.at(kInputSplitInfoHeadOverLap).get<std::vector<int64_t>>();
  input_split_info.SetHeadOverLap(head_over_lap);
  auto tail_over_lap = json.at(kInputSplitInfoTailOverLap).get<std::vector<int64_t>>();
  input_split_info.SetTailOverLap(tail_over_lap);
}

void to_json(nlohmann::json &json, const OutputSplitInfo &output_split_info) {
  json = nlohmann::json{{kOutputSplitInfoIdx, output_split_info.GetIndex()},
                        {kOutputSplitInfoAxis, output_split_info.GetAxis()}};
}

void from_json(const nlohmann::json &json, OutputSplitInfo &output_split_info) {
  if (output_split_info.IsPtrNull()) {
    if (!output_split_info.Initialize()) {
      return;
    }
  }
  auto idx = json.at(kOutputSplitInfoIdx).get<size_t>();
  output_split_info.SetIndex(idx);
  auto axis = json.at(kOutputSplitInfoAxis).get<std::vector<int64_t>>();
  output_split_info.SetAxis(axis);
}

void to_json(nlohmann::json &json, const InputReduceInfo &input_reduce_info) {
  json = nlohmann::json{{kInputReduceInfoIdx, input_reduce_info.GetIndex()},
                        {kInputReduceInfoAxis, input_reduce_info.GetAxis()}};
}

void from_json(const nlohmann::json &json, InputReduceInfo &input_reduce_info) {
  if (input_reduce_info.IsPtrNull()) {
    if (!input_reduce_info.Initialize()) {
      return;
    }
  }
  auto idx = json.at(kInputReduceInfoIdx).get<size_t>();
  input_reduce_info.SetIndex(idx);
  auto axis = json.at(kInputReduceInfoAxis).get<std::vector<int64_t>>();
  input_reduce_info.SetAxis(axis);
}

void to_json(nlohmann::json &json, const OutputReduceInfo &output_reduce_info) {
  json = nlohmann::json{{kOutputReduceInfoIdx, output_reduce_info.GetIndex()},
                        {kOutputReduceInfoReduceType, output_reduce_info.GetReduceType()},
                        {kOutputReduceInfoIsAtomic, output_reduce_info.GetIsAtomic()}};
}

void from_json(const nlohmann::json &json, OutputReduceInfo &output_reduce_info) {
  if (output_reduce_info.IsPtrNull()) {
    if (!output_reduce_info.Initialize()) {
      return;
    }
  }
  auto idx = json.at(kOutputReduceInfoIdx).get<size_t>();
  output_reduce_info.SetIndex(idx);
  auto reduce_type = json.at(kOutputReduceInfoReduceType).get<OpReduceType>();
  output_reduce_info.SetReduceType(reduce_type);
  auto is_atomic = json.at(kOutputReduceInfoIsAtomic).get<bool>();
  output_reduce_info.SetIsAtomic(is_atomic);
}
}  // namespace fe

namespace mindspore::kernel {
std::string OpCalcInfoToJSON(const OpCalcInfo &op_calc_info) {
  MS_LOG(DEBUG) << "Start dump json for OpCalcInfo";
  auto json = nlohmann::json{{kAttrOpSliceInfo, op_calc_info}};
  std::string op_calc_info_str;
  try {
    op_calc_info_str = json.dump();
  } catch (nlohmann::json::type_error &e) {
    MS_LOG(ERROR) << "Dump json for OpCalcInfo failed, original error is: " << e.what();
  }
  MS_LOG(DEBUG) << "End dump json for OpCalcInfo";
  return op_calc_info_str;
}

bool OpCalcInfoFromJSON(const std::string &op_calc_info_str, OpCalcInfo &op_calc_info) {
  MS_LOG(DEBUG) << "Start parse json for OpCalcInfo";
  if (op_calc_info.IsPtrNull() && !op_calc_info.Initialize()) {
    MS_LOG(WARNING) << "op_calc_info initialize failed";
    return false;
  }
  try {
    auto json = nlohmann::json::parse(op_calc_info_str);
    json.at(kAttrOpSliceInfo).get_to(op_calc_info);
  } catch (nlohmann::json::exception &e) {
    MS_LOG(WARNING) << "Parse json for OpCalcInfo failed, input json is \"" << op_calc_info_str
                    << "\"\n    Original error is: " << e.what();
    return false;
  }
  MS_LOG(DEBUG) << "End parse json for OpCalcInfo";
  return true;
}
}  // namespace mindspore::kernel
