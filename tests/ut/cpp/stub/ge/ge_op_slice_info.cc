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

#include "register/graph_optimizer/fusion_common/op_slice_info.h"

namespace fe {
InputSplitInfo::InputSplitInfo() {}

InputSplitInfo::InputSplitInfo(const InputSplitInfo &input_split_info) {}

InputSplitInfo::~InputSplitInfo() {}

InputSplitInfo &InputSplitInfo::operator=(const InputSplitInfo &input_split_info) { return *this; }

bool InputSplitInfo::IsPtrNull() const { return false; }

bool InputSplitInfo::Initialize() { return true; }

size_t InputSplitInfo::GetIndex() const { return 0; }

std::vector<int64_t> InputSplitInfo::GetAxis() const { return {}; }

std::vector<int64_t> InputSplitInfo::GetHeadOverLap() const { return {}; }

std::vector<int64_t> InputSplitInfo::GetTailOverLap() const { return {}; }

void InputSplitInfo::SetIndex(const size_t &idx) { return; }

void InputSplitInfo::SetAxis(std::vector<int64_t> &axis) { return; }

void InputSplitInfo::SetHeadOverLap(std::vector<int64_t> &head_over_lap) { return; }

void InputSplitInfo::SetTailOverLap(std::vector<int64_t> &tail_over_lap) { return; }

OutputSplitInfo::OutputSplitInfo() {}

OutputSplitInfo::OutputSplitInfo(const OutputSplitInfo &output_split_info) {}

OutputSplitInfo::~OutputSplitInfo() {}

OutputSplitInfo &OutputSplitInfo::operator=(const OutputSplitInfo &output_split_info) { return *this; }

bool OutputSplitInfo::IsPtrNull() const { return false; }

bool OutputSplitInfo::Initialize() { return true; }

size_t OutputSplitInfo::GetIndex() const { return 0; }

std::vector<int64_t> OutputSplitInfo::GetAxis() const { return {}; }

void OutputSplitInfo::SetIndex(const size_t &idx) { return; }

void OutputSplitInfo::SetAxis(std::vector<int64_t> &axis) { return; }

InputReduceInfo::InputReduceInfo() {}

InputReduceInfo::InputReduceInfo(const InputReduceInfo &input_reduce_info) {}

InputReduceInfo::~InputReduceInfo() {}

bool InputReduceInfo::IsPtrNull() const { return false; }

bool InputReduceInfo::Initialize() { return true; }

InputReduceInfo &InputReduceInfo::operator=(const InputReduceInfo &input_reduce_info) { return *this; }

size_t InputReduceInfo::GetIndex() const { return 0; }

std::vector<int64_t> InputReduceInfo::GetAxis() const { return {}; }

void InputReduceInfo::SetIndex(const size_t &idx) { return; }

void InputReduceInfo::SetAxis(std::vector<int64_t> &axis) { return; }

OutputReduceInfo::OutputReduceInfo() {}

OutputReduceInfo::OutputReduceInfo(const OutputReduceInfo &output_reduce_info) {}

OutputReduceInfo::~OutputReduceInfo() {}

OutputReduceInfo &OutputReduceInfo::operator=(const OutputReduceInfo &output_reduce_info) { return *this; }

bool OutputReduceInfo::IsPtrNull() const { return false; }

bool OutputReduceInfo::Initialize() { return true; }

size_t OutputReduceInfo::GetIndex() const { return 0; }

OpReduceType OutputReduceInfo::GetReduceType() const { return OpReduceType::REDUCE_MEAN; }

bool OutputReduceInfo::GetIsAtomic() const { return false; }

void OutputReduceInfo::SetIndex(const size_t &idx) { return; }

void OutputReduceInfo::SetReduceType(const OpReduceType &reduce_type) { return; }

void OutputReduceInfo::SetIsAtomic(const bool &is_atomic) { return; }

AxisSplitMap::AxisSplitMap() {}

AxisSplitMap::AxisSplitMap(const AxisSplitMap &axis_split_map) {}

AxisSplitMap::~AxisSplitMap() {}

AxisSplitMap &AxisSplitMap::operator=(const AxisSplitMap &axis_split_map) { return *this; }

bool AxisSplitMap::IsPtrNull() const { return false; }

bool AxisSplitMap::Initialize() { return true; }

std::vector<InputSplitInfoPtr> AxisSplitMap::GetInputSplitInfos() const { return {}; }

std::vector<InputSplitInfo> AxisSplitMap::GetInputSplitInfoVec() const { return {}; }

std::vector<OutputSplitInfoPtr> AxisSplitMap::GetOutputSplitInfos() const { return {}; }

std::vector<OutputSplitInfo> AxisSplitMap::GetOutputSplitInfoVec() const { return {}; }

void AxisSplitMap::AddInputSplitInfo(InputSplitInfo &input_split_info) { return; }

void AxisSplitMap::SetInputSplitInfos(std::vector<InputSplitInfo> &input_split_vec) { return; }

void AxisSplitMap::SetInputSplitInfos(std::vector<InputSplitInfoPtr> &input_split_vec) { return; }

void AxisSplitMap::AddOutputSplitInfo(OutputSplitInfo &output_split_info) { return; }

void AxisSplitMap::SetOutputSplitInfos(std::vector<OutputSplitInfo> &output_split_vec) { return; }

void AxisSplitMap::SetOutputSplitInfos(std::vector<OutputSplitInfoPtr> &output_split_vec) { return; }

AxisReduceMap::AxisReduceMap() {}

AxisReduceMap::AxisReduceMap(const AxisReduceMap &axis_reduce_map) {}

AxisReduceMap::~AxisReduceMap() {}

AxisReduceMap &AxisReduceMap::operator=(const AxisReduceMap &axis_reduce_map) { return *this; }

bool AxisReduceMap::IsPtrNull() const { return false; }

bool AxisReduceMap::Initialize() { return true; }

std::vector<InputReduceInfoPtr> AxisReduceMap::GetInputReduceInfos() const { return {}; }

std::vector<InputReduceInfo> AxisReduceMap::GetInputReduceInfoVec() const { return {}; }

std::vector<OutputReduceInfoPtr> AxisReduceMap::GetOutputReduceInfos() const { return {}; }

std::vector<OutputReduceInfo> AxisReduceMap::GetOutputReduceInfoVec() const { return {}; }

void AxisReduceMap::AddInputReduceInfo(InputReduceInfo &input_reduce_info) { return; }

void AxisReduceMap::SetInputReduceInfos(std::vector<InputReduceInfo> &input_reduce_vec) { return; }

void AxisReduceMap::SetInputReduceInfos(std::vector<InputReduceInfoPtr> &input_reduce_vec) { return; }

void AxisReduceMap::AddOutputReduceInfo(OutputReduceInfo &output_reduce_info) { return; }

void AxisReduceMap::SetOutputReduceInfos(std::vector<OutputReduceInfo> &output_reduce_vec) { return; }

void AxisReduceMap::SetOutputReduceInfos(std::vector<OutputReduceInfoPtr> &output_reduce_vec) { return; }

OpCalcInfo::OpCalcInfo() {}

OpCalcInfo::~OpCalcInfo() {}

bool OpCalcInfo::IsPtrNull() const { return false; }

bool OpCalcInfo::Initialize() { return true; }

std::vector<AxisSplitMapPtr> OpCalcInfo::GetAxisSplitMaps() const { return {}; }

std::vector<AxisReduceMapPtr> OpCalcInfo::GetAxisReduceMaps() const { return {}; }

std::vector<AxisSplitMap> OpCalcInfo::GetAxisSplitMapVec() const { return {}; }

std::vector<AxisReduceMap> OpCalcInfo::GetAxisReduceMapVec() const { return {}; }

OpL1FusionType OpCalcInfo::GetL1FusionEnable() const { return OpL1FusionType::L1FUSION_DISABLE; }

int64_t OpCalcInfo::GetMinTbeL1Space() const { return 0; }

void OpCalcInfo::AddAxisSplitMap(AxisSplitMap &axis_split_map) { return; }

void OpCalcInfo::SetAxisSplitMaps(std::vector<AxisSplitMap> &axis_split_vec) { return; }

void OpCalcInfo::SetAxisSplitMaps(std::vector<AxisSplitMapPtr> &axis_split_vec) { return; }

void OpCalcInfo::AddAxisReduceMap(AxisReduceMap &axis_reduce_map) { return; }

void OpCalcInfo::SetAxisReduceMaps(std::vector<AxisReduceMap> &axis_reduce_vec) { return; }

void OpCalcInfo::SetAxisReduceMaps(std::vector<AxisReduceMapPtr> &axis_reduce_vec) { return; }

void OpCalcInfo::SetL1FusionEnable(const OpL1FusionType &l1_fusion_enable) { return; }

void OpCalcInfo::SetMinTbeL1Space(const int64_t &min_tbe_l1_space) { return; }

void OpCalcInfo::DelAxisSplitMapBaseAxis(std::vector<int64_t> &axis) { return; }

}  // namespace fe