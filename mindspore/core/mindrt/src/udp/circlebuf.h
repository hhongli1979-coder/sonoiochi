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

#ifndef __LITEBUS_CIRCLEBUF_HPP__
#define __LITEBUS_CIRCLEBUF_HPP__

#include <vector>
#include <functional>

namespace mindspore {
constexpr int DEFAULT_ARRAY_SIZE = 3;

template <typename T>
struct CircleArray {
  explicit CircleArray(int size = DEFAULT_ARRAY_SIZE) {
    next_pos = 0;
    max_size = size;

    /* Construct a circle array */
    T *element = nullptr;
    // default size is 3;
    if (size <= 0) {
      size = DEFAULT_ARRAY_SIZE;
    }
    array = new (std::nothrow) T *[size];
    if (array == nullptr) {
      return;
    }
    for (int i = 0; i < size; ++i) {
      element = new (std::nothrow)(T);
      /* Just save the nullptr pointer when OOM, the user need to judge the return value of nextElement */
      array[i] = element;
    }
  }

  CircleArray &operator=(const CircleArray &that) {
    if (&that != this) {
      next_pos = that.next_pos;
      max_size = that.max_size;
      array = that.array;
    }
    return *this;
  }

  CircleArray(const CircleArray &init) : next_pos(init.next_pos), max_size(init.max_size), array(init.array) {}

  ~CircleArray() {
    if (array == nullptr) return;

    for (int i = 0; i < max_size; ++i) delete array[i];

    delete[] array;
  }

  /* The caller MUST judge the return value whether it is a nullptr pointer */
  T *const nextElement() {
    if (array == nullptr) return nullptr;

    if (next_pos == max_size) next_pos = 0;

    return array[next_pos++];
  }

  void traverseElements(const std::function<void(T *)> &function) {
    int pos;
    T *element = nullptr;

    if (array == nullptr) {
      return;
    }
    pos = next_pos;
    while (pos > 0) {
      element = array[--pos];
      if (element != nullptr) function(element);
    }

    pos = max_size - 1;
    while (pos >= next_pos) {
      element = array[pos--];
      if (element != nullptr) function(element);
    }
  }

  int next_pos; /* Next usable element's position */
  int max_size; /* Max elements we can store */
  T **array;    /* Should not use vector since we need to keep the smallest memory size */
};
}  // namespace mindspore

#endif
