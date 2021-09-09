/*
 * Copyright(C) 2021. Huawei Technologies Co.,Ltd. All rights reserved.
 *
 * Licensed under the Apache License, Version 2.0 (the "License");
 * you may not use this file except in compliance with the License.
 * You may obtain a copy of the License at
 *
 *     http://www.apache.org/licenses/LICENSE-2.0
 *
 * Unless required by applicable law or agreed to in writing, software
 * distributed under the License is distributed on an "AS IS" BASIS,
 * WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
 * See the License for the specific language governing permissions and
 * limitations under the License.
 */
#ifndef RESNET50_POST_PROCESS_H
#define RESNET50_POST_PROCESS_H
#include "MxBase/PostProcessBases/ClassPostProcessBase.h"
#include <map> for map<>
#include <string> for string
#include <vector> for vector<>
#include <memory> for shared_ptr<>

namespace MxBase {
class Resnet50PostProcess : public ClassPostProcessBase {
    public:
    Resnet50PostProcess() = default;

    ~Resnet50PostProcess() = default;

    Resnet50PostProcess(const Resnet50PostProcess &other) = default;

    APP_ERROR Init(const std::map<std::string, std::shared_ptr<void>> &postConfig) override;

    APP_ERROR DeInit() override;

    APP_ERROR Process(const std::vector<TensorBase> &tensors, std::vector<std::vector<ClassInfo>> &classInfos,
                      const std::map<std::string, std::shared_ptr<void>> &configParamMap = {}) override;

    bool IsValidTensors(const std::vector<TensorBase> &tensors) const override;

    Resnet50PostProcess &operator=(const Resnet50PostProcess &other);

    uint64_t GetCurrentVersion() override
    {   return CURRENT_VERSION;
    }

    private:
    const int CURRENT_VERSION = 2000001;
    uint32_t classNum_ = 0;
    bool softmax_ = false;
    uint32_t topK_ = 1;
};

#ifdef ENABLE_POST_PROCESS_INSTANCE
extern "C" {
std::shared_ptr<MxBase::Resnet50PostProcess> GetClassInstance();// namespace MxBase
}
#endif
}
#endif
