/**
 * Copyright 2025 Huawei Technologies Co., Ltd
 *
 * Licensed under the Apache License, Version 2.0 (the "License");
 * you may not use this file except in compliance with the License.
 * You may obtain a copy of the License at
 *
 * http://www.apache.org/licenses/LICENSE-2.0
 *
 * distributed under the License is distributed on an "AS IS" BASIS,
 * WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
 * See the License for the specific language governing permissions and
 * limitations under the License.
 */
#pragma once

#include <string>
#include <unordered_map>
#include "acl/acl_prof.h"
#include "utils/singleton.h"

namespace mindspore {
namespace profiler {
namespace ascend {

enum class FeatureType {
  FEATURE_MIN = 0,
  FEATURE_ATTR,
  FEATURE_MEMORY_ACCESS,
  FEATURE_MAX,
};

struct FeatureInfo {
  std::string compatibility;
  std::string featureVersion;
  std::string affectedComponent;
  std::string affectedComponentVersion;
  std::string infoLog;

  FeatureInfo() = default;
  FeatureInfo(const std::string &tempCompatibility, const std::string &tempFeatureVersion,
              const std::string &tempAffectedComponent, const std::string &tempAffectedComponentVersion,
              const std::string &tempInfoLog)
      : compatibility(tempCompatibility),
        featureVersion(tempFeatureVersion),
        affectedComponent(tempAffectedComponent),
        affectedComponentVersion(tempAffectedComponentVersion),
        infoLog(tempInfoLog) {}
};

struct FeatureRecord {
  std::string featureName;
  FeatureInfo info;
};

class FeatureMgr : public mindspore::Singleton<FeatureMgr> {
 public:
  void Init();
  bool IsSupportFeature(FeatureType featureName);

 private:
  void FormatFeatureList(size_t size, void *featuresData);
  bool IsTargetComponent(const std::string &component, const std::string &componentVersion);

 private:
  std::unordered_map<FeatureType, FeatureInfo> profFeatures_;
};

}  // namespace ascend
}  // namespace profiler
}  // namespace mindspore