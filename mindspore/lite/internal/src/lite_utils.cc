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
#include "internal/include/lite_utils.h"
#include <stdlib.h>
#include <cstring>
#define min(x, y) ((x < y) ? (x) : (y))

Uint32Vector::Uint32Vector() {
  size_ = 0;
  capacity_ = DEFAULT_CAPACITY;
  data_ = nullptr;
}

Uint32Vector::Uint32Vector(int size) {
  size_ = size;
  capacity_ = size;
  data_ = (uint32_t *)malloc(capacity_ * ELEMENT_SIZE);
}

Uint32Vector::Uint32Vector(const Uint32Vector& vec) {
  size_ = vec.size_;
  capacity_ = vec.capacity_;
  data_ = (uint32_t *)malloc(capacity_ * ELEMENT_SIZE);
  memcpy(data_, vec.data_, size_);
}

void Uint32Vector::destroy() {
  if (data_) {
    free(data_);
    data_ = nullptr;
  }
}

void Uint32Vector::push_back(uint32_t elem) {
  if (data_ == nullptr) {
      data_ = (uint32_t *)malloc(capacity_);
  } else if (size_ == capacity_) {
      resize(size_ + 1);
      size_--;
  }
  memcpy(data_ + size_, &elem, ELEMENT_SIZE);
  ++size_;
}

void Uint32Vector::pop_back() {
  if (size_ > 0) {
    --size_;
  } else {
//    MS_LOG(ERROR) << "Index is out of range!";
    abort();
  }
}

void Uint32Vector::insert(uint32_t elem, int index) {
  if (index >= 0 && index <= size_) {
    ++size_;
    if (size_ > capacity_) {
      resize(size_);
    }
    if (index == size_ - 1) {
      push_back(elem);
    } else {
      memmove(data_ + index + 1, data_ + index , (size_ - index - 1) * ELEMENT_SIZE);
      data_[index] = elem;
    }
  } else {
//    MS_LOG(ERROR) << "Input index is out of range!";
    abort();
  }
}

uint32_t Uint32Vector::at(int index) const {
  if (index >= 0 && index < size_) {
    return data_[index];
  }
//  MS_LOG(ERROR) << "Input index is out of range!";
  abort();
}

uint32_t& Uint32Vector::operator[](int index) {
  if (index >= 0 && index < size_) {
      return data_[index];
  }
//  MS_LOG(ERROR) << "Input index is out of range!";
  abort();
}

int Uint32Vector::size() const {
  return size_;
}

void Uint32Vector::resize(int size) {
  if (size > capacity_) {
    capacity_ *= 2;
  }
  uint32_t *tmp = data_;
  data_ = (uint32_t *)malloc(capacity_ * ELEMENT_SIZE);
  memcpy(data_, tmp, min(size, size_) * ELEMENT_SIZE);
  size_ = size;
  free(tmp);
}

void Uint32Vector::reserve(int capacity) {
  if (capacity > capacity_) {
    capacity_ = capacity;
  }
}

