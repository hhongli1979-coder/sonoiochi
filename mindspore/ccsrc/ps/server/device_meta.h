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

#ifndef MINDSPORE_CCSRC_PS_SERVER_DEVICE_META_H_
#define MINDSPORE_CCSRC_PS_SERVER_DEVICE_META_H_

#include <string>

namespace mindspore {
namespace ps {
class CDeviceMeta {
 public:
  CDeviceMeta(const std::string &fl_name, const std::string &fl_id, int data_size, const std::string &timestamp)
      : fl_name_(fl_name), fl_id_(fl_id), data_size_(data_size), timestamp_(timestamp) {}
  ~CDeviceMeta() = default;

  std::string fl_name() const { return fl_name_; }
  std::string fl_id() const { return fl_id_; }
  int data_size() const { return data_size_; }
  std::string timestamp() const { return timestamp_; }

 private:
  std::string fl_name_;
  std::string fl_id_;
  int data_size_;
  std::string timestamp_;
};
}  // namespace ps
}  // namespace mindspore
#endif  // MINDSPORE_CCSRC_PS_SERVER_DEVICE_META_H_
