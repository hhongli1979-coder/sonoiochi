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
//#include "mindrt/include/actor/actor.h"
#include "src/mindrt_executor.h"

namespace mindspore {
    class KernelActor : public ActorBase {
    public:
        explicit KernelActor(std::string op_name) : ActorBase(op_name) {}

        virtual ~KernelActor() = default;

        virtual void OpRun() {}
    };

class ActorTest {

};

}  // namespace mindspore

int main(int argc, const char **argv) {
  auto ret = mindspore::Initialize("tcp://127.0.0.1:8080", "", "", "", 10);
  std::vector<mindspore::OpDataPtr<int>> inputData;
  auto data = std::make_shared<mindspore::OpData<int>>(opActors_[i]->GetAID(), kernels[i]->in_tensors()[j], static_cast<int>(j));
  inputData.emplace_back(data);
  std::vector<mindspore::OpDataPtr<int>> outputData;
  return MindrtRun<int>(inputData, &outputData, nullptr, nullptr);
}
