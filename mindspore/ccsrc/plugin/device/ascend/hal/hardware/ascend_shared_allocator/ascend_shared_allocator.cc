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

#include "plugin/device/ascend/hal/hardware/ascend_shared_allocator/ascend_shared_allocator.h"
#undef ACL_EVENT_DEFAULT

#include "acl/acl_rt.h"
#include "runtime/hardware/device_context_manager.h"
#include "plugin/device/ascend/hal/hardware/ascend_device_res_manager.h"
#include "plugin/res_manager/ascend/event/ascend_event.h"

namespace mindspore {
AscendSharedAllocator &AscendSharedAllocator::getInstance() {
  static AscendSharedAllocator instance;
  return instance;
}

void AscendSharedAllocator::Init() {
  if (initialized_) {
    return;
  }
  auto ms_context = MsContext::GetInstance();
  auto device_id = ms_context->get_param<uint32_t>(MS_CTX_DEVICE_ID);
  const auto &device_name = ms_context->get_param<std::string>(MS_CTX_DEVICE_TARGET);
  device::ResKey res_key{device::GetDeviceTypeByName(device_name), device_id};
  auto res_manager_ = device::HalResManager::GetInstance().GetOrCreateResManager(res_key);
  device_context_ = device::DeviceContextManager::GetInstance().GetOrCreateDeviceContext({kAscendDevice, device_id});
  mem_manager_ = res_manager_->mem_manager();
  MS_LOG(WARNING) << "res manager : " << res_manager_;

  event_pool_ = ObjectPool<DeviceEvent>::Create([]() -> DeviceEvent * {
      // Event in pool need to do synchronization between streams, need to enable blocking.
      MS_LOG(WARNING) << "start create event : ";
      return new device::ascend::AscendEvent(ACL_EVENT_CAPTURE_STREAM_PROGRESS);
      // return res_manager->CreateRuntimeEvent(false, true);
    });
  initialized_ = true;
}

void *AscendSharedAllocator::Malloc(size_t size) {
  Init();

  // Process events.
  for (auto iter = dispatched_events_.begin(); iter != dispatched_events_.end(); ) {
    auto &deque = iter->second;
    while (!deque.empty()) {
      auto &event = deque.front().first;
      MS_LOG(WARNING) << "Process event : " << event;
      if (!event->QueryEvent()) { 
        MS_LOG(WARNING) << "skip event : " << event;
        break;
      }
      auto block = deque.front().second;
      block->event_count_--;
      MS_LOG(WARNING) << "block : " << block << ", event count : " << block->event_count_;
      if (block->event_count_ == 0) {
        DoFree(block);
      }
      deque.pop_front();
    }
    if (deque.empty()) {
      iter = dispatched_events_.erase(iter);
    } else {
      iter++;
    }
  }

  auto mem_manager = mem_manager_.lock();
  if (mem_manager == nullptr) {
    MS_LOG(EXCEPTION) << "Memory manager has been released.";
  }
  auto ptr = mem_manager->MallocMemFromMemPool(size, false, false);
  auto block = new SharedBlock(ptr);
  allocated_blocks_.emplace(ptr, block);
  MS_LOG(WARNING) << "alloc ptr : " << ptr << ", size : " << size << ", block : " << block;
  return ptr;
}

void AscendSharedAllocator::Free(void *ptr) {
  Init();
  auto iter = allocated_blocks_.find(ptr);
  if (iter != allocated_blocks_.end()) {
    auto block = iter->second;
    MS_LOG(WARNING) << "Try to free block : " << block;
    if (!block->stream_records_.empty()) {
      // insert events
      MS_LOG(WARNING) << "record events";
      for (auto stream: block->stream_records_) {
        MS_LOG(WARNING) << "record stream : " << stream.stream();
        auto event = event_pool_->Acquire();
        event->set_record_stream(stream.stream());
        event->RecordEvent();
        block->event_count_++;
        MS_LOG(WARNING) << "block : " << block << ", event count : " << block->event_count_;
        dispatched_events_[stream].emplace_back(event, block);
      }
    } else {
      DoFree(block);
    }
  }
}

void AscendSharedAllocator::DoFree(const SharedBlock *block) {
  MS_LOG(WARNING) << "Do free : " << block->ptr_;
  auto mem_manager = mem_manager_.lock();
  if (mem_manager == nullptr) {
    MS_LOG(WARNING) << "Memory manager has been released.";
    return;
  }
  mem_manager->FreeMemFromMemPool(block->ptr_);
  MS_LOG(WARNING) << "free ptr : " << block->ptr_;
  allocated_blocks_.erase(block->ptr_);
  delete block;
}

void AscendSharedAllocator::RecordStream(void *ptr, c10_npu::NPUStream stream) {
  MS_LOG(WARNING) << "Record stream : " << stream.stream();
  auto iter = allocated_blocks_.find(ptr);
  if (iter != allocated_blocks_.end()) {
    auto block = iter->second;
    block->stream_records_.insert(stream);
  }
}
 
void AscendSharedAllocator::EraseStream(void *ptr, c10_npu::NPUStream stream) {
  MS_LOG(WARNING) << "Erase stream";
  auto iter = allocated_blocks_.find(ptr);
  if (iter != allocated_blocks_.end()) {
    auto block = iter->second;
    block->stream_records_.erase(stream);

    auto &queue = dispatched_events_[stream];
    for (auto it = queue.begin(); it != queue.end();) {
      if (block != it->second) {
        it++;
        continue;
      }
      it = queue.erase(it);
      block->event_count_--;
      MS_LOG(WARNING) << "block : " << block << ", event count : " << block->event_count_;
      if (block->event_count_ == 0) {
        DoFree(block);
        break;
      }
    }
  }

}

void AscendSharedAllocator::CheckStream(aclrtStream stream) {
  static aclrtStream stream_ = nullptr;
  if (stream_ == nullptr) {
    stream_ = stream;
  } else if (stream_ != stream) {
    MS_LOG(WARNING) << "Shared allocator only supports sharing to one stream.";
  }
}
}  // namespace mindspore

extern "C" {
void *Alloc(ssize_t size, int device, aclrtStream stream) {
  if (size == 0) {
    return nullptr;
  }
  mindspore::ContextGuard guard;
  mindspore::AscendSharedAllocator::getInstance().CheckStream(stream);
  auto ms_context = mindspore::MsContext::GetInstance();
  MS_EXCEPTION_IF_NULL(ms_context);
  auto device_id = ms_context->get_param<uint32_t>(mindspore::MS_CTX_DEVICE_ID);
  if (device_id != static_cast<uint32_t>(device)) {
    MS_LOG(EXCEPTION) << "Shared allocator device id is not equal to MS current device id, shared device id:" << device
                      << ", current device id:" << device_id;
  }
  auto ret = mindspore::AscendSharedAllocator::getInstance().Malloc(size);
  MS_LOG(WARNING) << "Alloc size : " << size << ", stream : " << stream << ", ptr : " << ret;
  return ret;
}

void Free(void *ptr, ssize_t size, int device, aclrtStream stream) {
  mindspore::ContextGuard guard;
  mindspore::AscendSharedAllocator::getInstance().CheckStream(stream);
  auto ms_context = mindspore::MsContext::GetInstance();
  MS_EXCEPTION_IF_NULL(ms_context);
  auto device_id = ms_context->get_param<uint32_t>(mindspore::MS_CTX_DEVICE_ID);
  if (device_id != static_cast<uint32_t>(device)) {
    MS_LOG(EXCEPTION) << "Shared allocator device id is not equal to MS current device id, shared device id:" << device
                      << ", current device id:" << device_id;
  }
  MS_LOG(WARNING) << "Free stream : " << stream << ", ptr : " << ptr;
  mindspore::AscendSharedAllocator::getInstance().Free(ptr);
}

void RecordStream(void *ptr, c10_npu::NPUStream stream) {
  mindspore::ContextGuard guard;
  MS_LOG(WARNING) << "RecordStream for ptr : " << ptr;
  mindspore::AscendSharedAllocator::getInstance().RecordStream(ptr, stream); 
}

void EraseStream(void *ptr, c10_npu::NPUStream stream) {
  mindspore::ContextGuard guard;
  MS_LOG(WARNING) << "EraseStream for ptr : " << ptr;
  mindspore::AscendSharedAllocator::getInstance().EraseStream(ptr, stream);
}

c10_npu::NPUCachingAllocator::DeviceStats GetStats(int device) {
  mindspore::ContextGuard guard;
  static c10_npu::NPUCachingAllocator::DeviceStats stat;
  MS_LOG(WARNING) << "Return stats " << device;
  return stat;
}
}