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

#include "src/runtime/kernel/ascend310/src/acl_options_parser.h"
#include <utility>
#include <vector>
#include "common/log_adapter.h"
#include "src/common/log_util.h"
#include "src/common/string_utils.h"
#include "acl/acl_base.h"
#include "acl/acl_rt.h"

namespace mindspore::kernel {
namespace acl {
constexpr auto kImageHwNum = 2;

STATUS AclOptionsParser::ParseAclOptions(const mindspore::Context *ctx, AclModelOptions *acl_options) {
  CHECK_NULL_RETURN(ctx);
  CHECK_NULL_RETURN(acl_options);

  auto context = const_cast<mindspore::Context *>(ctx);
  auto device_infos = context->MutableDeviceInfo();
  if (device_infos.size() < 1) {
    MS_LOG(WARNING) << "Context is not set device info, please check.";
    return lite::RET_OK;
  }
  CHECK_NULL_RETURN(device_infos[0]);
  const char *soc_name = aclrtGetSocName();
  if (soc_name == nullptr) {
    MS_LOG(WARNING) << "Get soc name failed.";
  }
  std::string device_type = soc_name == nullptr ? "Ascend310" : soc_name;
  if (device_type == "Ascend310") {
    if (Parse310AclOptions(device_infos[0], acl_options) != lite::RET_OK) {
      MS_LOG(ERROR) << "Parse 310 acl options failed.";
      return lite::RET_ERROR;
    }
  }
  return lite::RET_OK;
}

STATUS AclOptionsParser::Parse310AclOptions(const std::shared_ptr<DeviceInfoContext> &device_info,
                                            AclModelOptions *acl_options) {
  auto ascend31o_info = device_info->Cast<Ascend310DeviceInfo>();
  if (ascend31o_info == nullptr) {
    MS_LOG(ERROR) << "There is no ascend310 info.";
    return lite::RET_ERROR;
  }
  int32_t device_id = static_cast<int32_t>(ascend31o_info->GetDeviceID());
  if (CheckAndModifyDeviceId(&device_id) != lite::RET_OK) {
    MS_LOG(ERROR) << "Proc device id failed, device id = " << device_id;
    return lite::RET_ERROR;
  }
  acl_options->device_id = device_id;

  auto batch_size = ascend31o_info->GetDynamicBatchSize();
  if (ParseBatchSize(batch_size, acl_options) != lite::RET_OK) {
    MS_LOG(ERROR) << "Parse batch size failed, batch size = " << batch_size;
    return lite::RET_ERROR;
  }
  auto image_size = ascend31o_info->GetDynamicImageSize();
  if (ParseImageSize(image_size, acl_options) != lite::RET_OK) {
    MS_LOG(ERROR) << "Parse image size failed, image size = " << image_size;
    return lite::RET_ERROR;
  }
  return lite::RET_OK;
}

STATUS AclOptionsParser::CheckAndModifyDeviceId(int32_t *device_id) {
  CHECK_NULL_RETURN(device_id);
  uint32_t device_count;
  if (aclrtGetDeviceCount(&device_count) != ACL_ERROR_NONE) {
    MS_LOG(WARNING) << "Get device count failed.";
    return lite::RET_OK;
  }
  if (*device_id >= static_cast<int32_t>(device_count)) {
    *device_id = 0;
    MS_LOG(WARNING) << "Cur device id " << *device_id << " is larger than max count " << device_count
                    << ", set default device id 0";
  }
  return lite::RET_OK;
}

STATUS AclOptionsParser::ParseBatchSize(const std::string &batch_size, AclModelOptions *options) {
  if (!batch_size.empty()) {
    std::vector<std::string> batch_size_vec = lite::SplitString(batch_size, ',');
    for (const auto &item : batch_size_vec) {
      int32_t val;
      if (lite::ConvertStrToInt(item, &val)) {
        options->batch_size.insert(val);
      } else {
        MS_LOG(ERROR) << "Convert str to num failed, val = " << item;
        return lite::RET_ERROR;
      }
    }
    MS_LOG(DEBUG) << "Batch size of context is " << batch_size;
  }
  return lite::RET_OK;
}

STATUS AclOptionsParser::ParseImageSize(const std::string &image_size, AclModelOptions *options) {
  if (!image_size.empty()) {
    std::vector<std::string> image_size_vec = lite::SplitString(image_size, ';');
    for (const auto &item : image_size_vec) {
      std::vector<uint64_t> real_hw;
      std::vector<std::string> hw_vec = lite::SplitString(item, ',');
      for (const auto &hw : hw_vec) {
        int32_t val;
        if (lite::ConvertStrToInt(hw, &val)) {
          real_hw.push_back(val);
        } else {
          MS_LOG(ERROR) << "Convert str to num failed, val = " << hw;
          return lite::RET_ERROR;
        }
      }
      if (real_hw.size() != kImageHwNum) {
        MS_LOG(ERROR) << "Size of hw should be eaqual " << kImageHwNum << ",real size " << real_hw.size();
        return lite::RET_ERROR;
      }
      options->image_size.insert(std::pair<int32_t, int32_t>(real_hw[0], real_hw[1]));
    }
    MS_LOG(DEBUG) << "Image size of context is " << image_size;
  }
  return lite::RET_OK;
}
}  // namespace acl
}  // namespace mindspore::kernel
