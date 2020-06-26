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
#ifndef DATASET_ENGINE_DATASETOPS_SOURCE_PLUGIN_DATA_ADAPTER_REGISTRY_H_
#define DATASET_ENGINE_DATASETOPS_SOURCE_PLUGIN_DATA_ADAPTER_REGISTRY_H_

#include <memory>
#include <string>
#include <utility>
#include <vector>

#include "dataset/engine/datasetops/source/plugin/data_adapter.h"

namespace mindspore {
namespace dataset {

#define REGISTER_DATA_ADAPTER(data_adapter_name_, create_func_) \
    bool data_adapter_name_ ## _entry = DataAdapterRegistry<DataAdapter>::add(#data_adapter_name_, (create_func_))

template <typename T>
class DataAdapterRegistry {
  public:
    typedef std::function<T*()> FactoryFunction;
    typedef std::unordered_map<std::string, FactoryFunction> FactoryMap;

    static bool add(const std::string& name, FactoryFunction fac) {
      auto map = getFactoryMap();
      if (map.find(name) != map.end()) {
        return false;
      }

      getFactoryMap()[name] = fac;
      return true;
    }

    static T* create(const std::string& name) {
      auto map = getFactoryMap();
      if (map.find(name) == map.end()) {
        return nullptr;
      }

      return map[name]();
    }

  private:
    // Use Meyer's singleton to prevent SIOF
    static FactoryMap& getFactoryMap() {
      static FactoryMap map;
      return map;
    }
};
}  // namespace dataset
}  // namespace mindspore

#endif  // DATASET_ENGINE_DATASETOPS_SOURCE_PLUGIN_DATA_ADAPTER_REGISTRY_H_
