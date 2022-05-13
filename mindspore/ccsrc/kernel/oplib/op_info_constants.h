/**
* Copyright 2022 Huawei Technologies Co., Ltd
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

#ifndef MINDSPORE_CCSRC_BACKEND_KERNEL_COMPILER_OPLIB_OP_INFO_CONSTANTS_H
#define MINDSPORE_CCSRC_BACKEND_KERNEL_COMPILER_OPLIB_OP_INFO_CONSTANTS_H

namespace mindspore {
namespace kernel {
enum SlicePattern {
  ELEMENT_WISE = 0,
  ELEMENT_WISE_BROADCAST,
  BROADCAST,
  SLIDING_WINDOW,
  SLIDING_WINDOW_DECONV,
  CUBE_MATMUL,
  SLICE_PATTERN_REDUCE,
  SLICE_PATTERN_RESIZE,
  SLICE_PATTERN_SCATTER,
  SLICE_PATTERN_SEGMENT,
  PATTERN_RESERVED
};

std::unordered_map<std::string, SlicePattern> kSlicePatternMap = {{"elemwise", ELEMENT_WISE},
                                                                 {"elemwiseBroadcast", ELEMENT_WISE_BROADCAST},
                                                                 {"broadcast", BROADCAST},
                                                                 {"slidingWindow", SLIDING_WINDOW},
                                                                 {"slidingWindowDeconv", SLIDING_WINDOW_DECONV},
                                                                 {"cubeMatmul", CUBE_MATMUL},
                                                                 {"reduce", SLICE_PATTERN_REDUCE},
                                                                 {"resize", SLICE_PATTERN_RESIZE},
                                                                 {"segment", SLICE_PATTERN_SEGMENT},
                                                                 {"scatter", SLICE_PATTERN_SCATTER}};
}
}

#endif  // MINDSPORE_CCSRC_BACKEND_KERNEL_COMPILER_OPLIB_OP_INFO_CONSTANTS_H
