/**
 * Copyright 2024 Huawei Technologies Co., Ltd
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
#ifndef MOVE_TO_TILING_H
#define MOVE_TO_TILING_H
#include "register/tilingdata_base.h"

namespace optiling
{
  BEGIN_TILING_DATA_DEF(MoveToTilingData)
    TILING_DATA_FIELD_DEF(uint32_t, core_num);
    TILING_DATA_FIELD_DEF(uint64_t, buffer_num);
    TILING_DATA_FIELD_DEF(uint64_t, buffer_size);
    TILING_DATA_FIELD_DEF(uint64_t, big_core_num);
    TILING_DATA_FIELD_DEF(uint64_t, big_core_loop_count);
    TILING_DATA_FIELD_DEF(uint64_t, big_core_copy_len);
    TILING_DATA_FIELD_DEF(uint64_t, big_core_copy_count);
    TILING_DATA_FIELD_DEF(uint64_t, big_core_tail_copy_size);
    TILING_DATA_FIELD_DEF(uint64_t, big_core_tail_copy_len);
    TILING_DATA_FIELD_DEF(uint64_t, big_core_tail_copy_count);
    TILING_DATA_FIELD_DEF(uint64_t, small_core_loop_count);
    TILING_DATA_FIELD_DEF(uint64_t, small_core_copy_len);
    TILING_DATA_FIELD_DEF(uint64_t, small_core_copy_count);
    TILING_DATA_FIELD_DEF(uint64_t, small_core_tail_copy_size);
    TILING_DATA_FIELD_DEF(uint64_t, small_core_tail_copy_len);
    TILING_DATA_FIELD_DEF(uint64_t, small_core_tail_copy_count);
    TILING_DATA_FIELD_DEF(uint64_t, small_core_block_num);
  END_TILING_DATA_DEF;

  REGISTER_TILING_DATA_CLASS(MoveTo, MoveToTilingData);
} // namespace optiling
#endif  // MOVE_TO_TILING_H
