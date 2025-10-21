/**
 * Copyright 2025 Huawei Technologies Co., Ltd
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

#include <string>


namespace mindspore {
namespace device {
namespace cpu {

// std::string NewShareMemoryHandle();

// class MapAllocator{
// public:
//     MapAllocator(const std::string &name, bool create, int fd, size_t size);

//     const char* filename() const {
//         return filename.c_str();
//     }

//     int fd() const {
//         return fd_;
//     }

//     ptrdiff_t size() const {
//         return size_;
//     }

//     virtual void* data() const {
//         return base_ptr_;
//     }

//     int flags() const {
//         return flags_;
//     }

//     virtual void close();

//     virtual ~MapAllocator();

// protected:
//     bool closed_ = false;
//     bool create_;
//     std::string filename_;
//     int flags_ = 0;
//     size_t size_;
//     int fd_ = -1;
//     void* base_ptr_ = nullptr;
// }

}  // namespace cpu
}  // namespace device
}  // namespace mindspore
