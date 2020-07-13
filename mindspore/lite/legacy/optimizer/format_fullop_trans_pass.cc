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

#include "mindspore/lite/tools/converter/optimizer/graph/format_fullop_trans_pass.h"

namespace mindspore {
namespace lite {
/* full op : 1. buildin op support C4 and NHWC
 *           2. only support fp32
 *           3. only support pb model
 * format-trans-op delete when :
 * both inputs and outputs all in format C4
 * run full-op in C4 format by buildin-op
 * */

STATUS FormatFullOpPass::Run(schema::MetaGraphT *graph) {
  if (graph == nullptr) {
    //MS_LOGE("FormatFullOpPass input graph nullptr!");
    return RET_NULL_PTR;
  }

  bool is_model_change = false;
  for (auto &sub_graph : graph->subgraphs) {
    auto &node_list = sub_graph->nodes;
    std::vector<int> delete_node_list;
    for (auto iter = node_list.begin(); iter != node_list.end(); iter++) {
      std::vector<int> delete_node_list;
      if (!IsContain(Getfp32FullOpList(), GetOpType(**iter))) {
        continue;
      }

      auto do_delete_optimize = true;
      std::vector<int> tmp_delete_list;

      auto input_index_list = (*iter)->inputIndex;
      std::queue<int> input_queue;
      for (auto input_index : input_index_list) {
        input_queue.push(input_index);
      }
      auto output_index_list = (*iter)->outputIndex;
      std::queue<int> output_queue;
      for (auto output_index : output_index_list) {
        output_queue.push(output_index);
      }

      /* checkout input and output all C4*/
      while (!input_queue.empty() && !output_queue.empty()) {
        tmp_delete_list.clear();
        if (!input_queue.empty()) {
          auto cur_index = input_queue.front();
          input_queue.pop();
          auto linked_ops = GetLinkedPreIdx(*sub_graph, cur_index);
          for (auto cur_op_index : linked_ops) {
            auto &cur_op = node_list.at(cur_op_index);

            if (IsContain(Getfp32FullOpList(), GetOpType(*cur_op))) {
              auto in_list = (*cur_op).inputIndex;
              for (auto in : in_list) {
                input_queue.push(in);
              }
              auto out_list = (*cur_op).outputIndex;
              std::queue<int> output_queue;
              for (auto out : out_list) {
                output_queue.push(out);
              }
            }
            if (GetOpType(*cur_op) == OpT_Nchw2Nhwc) {
              tmp_delete_list.push_back(cur_op_index);
              continue;
            }
            do_delete_optimize = false;
          }
        } else {
          auto cur_index = output_queue.front();
          output_queue.pop();
          auto linked_ops = GetLinkedPostIdx(*sub_graph, cur_index);
          for (auto cur_op_index : linked_ops) {
            auto &cur_op = node_list.at(cur_op_index);

            if (IsContain(Getfp32FullOpList(), GetOpType(*cur_op))) {
              auto in_list = (*cur_op).inputIndex;
              for (auto in : in_list) {
                input_queue.push(in);
              }
              auto out_list = (*cur_op).outputIndex;
              std::queue<int> output_queue;
              for (auto out : out_list) {
                output_queue.push(out);
              }
            }
            if (GetOpType(*cur_op) == OpT_Nhwc2Nchw) {
              tmp_delete_list.push_back(cur_op_index);
              continue;
            }
            do_delete_optimize = false;
          }
        }

        if (!do_delete_optimize) {
          /* end queue loop */
          break;
        }
      }

      /* add tmp_delete_list to delete_node_list */
      if (do_delete_optimize) {
        delete_node_list.insert(delete_node_list.end(), tmp_delete_list.begin(), tmp_delete_list.end());
      }
    }

    /* delete useless trans node for current subgraph */
    std::sort(delete_node_list.begin(), delete_node_list.end());
    for (auto i = 0; i < delete_node_list.size(); i++) {
      IsolateOneWayNode(sub_graph.get(), delete_node_list[i]);
    }
  }
  return is_model_change ? RET_OK : RET_NO_CHANGE;
}

}  // namespace lite
}  // namespace mindspore
