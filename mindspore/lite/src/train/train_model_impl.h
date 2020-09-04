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

#ifndef MINDSPORE_LITE_SRC_TRAIN_TRAIN_MODEL_IMPL_H_
#define MINDSPORE_LITE_SRC_TRAIN_TRAIN_MODEL_IMPL_H_

#include <string>
#include <map>
#include <memory>
#include <vector>
#include "src/ops/primitive_c.h"
#include "schema/model_generated.h"
#include "src/model_impl.h"
// #include "src/ops/ops.h"


namespace mindspore::lite {

namespace train {

class TrainModelImpl : public ModelImpl {
 public:
  ~TrainModelImpl() = default;
  TrainModelImpl(const char *model_buf, size_t size) : ModelImpl(model_buf, size) {}

  static TrainModelImpl* Import(const char *model_buf, size_t size);

  virtual void* ExportToBuf(void* buf, size_t* len) const;
//  virtual lite::Primitive *GetOp(const std::string &name) const override ;

 protected:
//  lite::PrimitiveC *CopyPrimitive(const schema::Primitive *srcPrim) override;
 // virtual PrimitiveC *GetOp(const std::string &name) const;
 private:
  std::map<std::string, PrimitiveC *> train_ops_;
};
}  // namespace train
}  // namespace mindspore::lite

#endif  // MINDSPORE_LITE_SRC_TRAIN_TRAIN_MODEL_IMPL_H_
