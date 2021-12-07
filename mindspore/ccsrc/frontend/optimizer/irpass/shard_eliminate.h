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

#ifndef MINDSPORE_SHARD_ELIMINATE_H
#define MINDSPORE_SHARD_ELIMINATE_H

namespace mindspore {
namespace opt {
namespace irpass {
class ExpandShardPrim {
  public:
    ExpandShardPrim() = default;
    virtual ~ExpandShardPrim() = default;
    bool operator()(const FuncGraphPtr &func_graph, const OptimizerPtr &optimizer)；
    void GetShardPrim(const FuncGraphPtr &func_graph);
  private:
    std::vector<CNodePtr> shard_nodes_;
};
}  // namespace irpass
}  // namespace opt
}  // namespace mindspore