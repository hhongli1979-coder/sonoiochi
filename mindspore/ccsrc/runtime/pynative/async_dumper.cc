//
// Created by jojo on 24-7-26.
//

#include "async_dumper.h"
#include "include/backend/debug/data_dump/dump_json_parser.h"
#include "backend/common/session/session_basic.h"
#include "include/backend/debug/data_dump/dump_utils.h"

namespace mindspore {
namespace pynative {
constexpr size_t kHostBufByteSize = 16;
constexpr size_t kHostBufByteSizeHalf = 8;

uint64_t GetClockTimeNs() {
  auto ts = std::chrono::system_clock::now();
  int64_t system_t = std::chrono::duration_cast<std::chrono::nanoseconds>(ts.time_since_epoch()).count();
  return static_cast<uint64_t>(system_t);
}

static uint64_t MakeAclnnId() {
  // Use atomic to make id generator thread safe.
  static std::atomic<uint64_t> last_id{1};
  return last_id.fetch_add(1, std::memory_order_relaxed);
}

static uint64_t MakeKernelExecutorId() {
  // Use atomic to make id generator thread safe.
  static std::atomic<uint64_t> last_id{1};
  return last_id.fetch_add(1, std::memory_order_relaxed);
}

static uint64_t MakePreLaunchId() {
  // Use atomic to make id generator thread safe.
  static std::atomic<uint64_t> last_id{1};
  return last_id.fetch_add(1, std::memory_order_relaxed);
}

AsyncDumper &AsyncDumper::Get() {
  static AsyncDumper instance;
  return instance;
}

struct DumpAddrInfo {
  ShapeVector shape;
  TypeId type_id;
  void *dev_ptr{nullptr};
  size_t size;
};

DumpAddrInfo g_watch_dump_info;

std::string GetRealDumpPath() {
  static uint32_t rank_id = GetRankId();
  std::string dump_path = GenerateDumpPath(0, rank_id);
  static auto prefix = common::GetEnv("MS_PYNATIVE_ASYNC_DUMP_PATH");
  return prefix + dump_path;
}

uint64_t GetDumpStart() {
  auto start_str = common::GetEnv("MS_PYNATIVE_DUMP_START");
  if (start_str.empty()) {
    return 0;
  }
  return std::stoull(start_str);
}

uint64_t GetDumpEnd() {
  auto end_str = common::GetEnv("MS_PYNATIVE_DUMP_END");
  if (end_str.empty()) {
    return SIZE_MAX;
  }
  return std::stoull(end_str);
}

uint64_t GetMemsetOpId() {
  auto memset_id = common::GetEnv("MS_PYNATIVE_MEMSET_ID");
  if (memset_id.empty()) {
    return SIZE_MAX;
  }
  return std::stoull(memset_id);
}

uint64_t WatchOpId() {
  auto watch_op_str = common::GetEnv("MS_PYNATIVE_WATCH_OP");
  if (watch_op_str.empty()) {
    return SIZE_MAX;
  }
  return std::stoull(watch_op_str);
}

uint64_t WatchOpInnerId() {
  auto op_inner_id_str = common::GetEnv("MS_PYNATIVE_WATCH_OP_INNER_ID");
  if (op_inner_id_str.empty()) {
    return SIZE_MAX;
  }
  return std::stoull(op_inner_id_str);
}

bool DumpDatas(const device::DeviceContext *device_context, const DumpAddrInfo &dump_info, const std::string &dump_path,
               const std::string &name, uint64_t op_id, uint64_t idx) {
  auto tmp_tensor = std::make_shared<tensor::Tensor>(dump_info.type_id, dump_info.shape);
  auto host_tensor_size = LongToSize(tmp_tensor->data().nbytes());
  if (host_tensor_size != dump_info.size) {
    MS_LOG(ERROR) << name << " op_id " << op_id << " idx " << idx << " size not equal, host_tensor_size "
                  << host_tensor_size << " dump_info.size " << dump_info.size;
    return false;
  }

  auto mem_cpy_ret = device_context->GetKernelExecutor(false)->CallAclrtMemcpy(tmp_tensor->data_c(), host_tensor_size,
                                                                               dump_info.dev_ptr, host_tensor_size);
  if (!mem_cpy_ret) {
    MS_LOG(ERROR) << "Callback aclrtmemcpy for " << name << ". result is: " << mem_cpy_ret;
    return false;
  }
  MS_LOG(WARNING) << "Dump op " << name << " id " << op_id << " dev ptr " << dump_info.dev_ptr << " size "
                  << dump_info.size << " shape " << dump_info.shape;

  tensor::TensorPtr dump_tensor = nullptr;
  if (dump_info.type_id == TypeId::kNumberTypeBFloat16) {
    dump_tensor = std::make_shared<tensor::Tensor>(*tmp_tensor, kNumberTypeFloat32);
    host_tensor_size = LongToSize(dump_tensor->data().nbytes());
  } else {
    dump_tensor = tmp_tensor;
  }

  auto file_name = std::to_string(GetClockTimeNs()) + "_" + std::to_string(op_id);
  file_name += "_";
  file_name += name;
  file_name += "_";
  file_name += std::to_string(idx);
  DumpJsonParser::DumpToFile(dump_path + file_name, dump_tensor->data_c(), host_tensor_size, dump_info.shape, dump_tensor->data_type());
  return true;
}

void AsyncDumper::Watch(const device::DeviceContext *device_context, size_t stream_id, const std::string &name) {
  auto callback = [device_context, name]() {
    if (g_watch_dump_info.dev_ptr != nullptr) {
      auto watch_id = MakePreLaunchId();
      auto dump_path = GetRealDumpPath();
      DumpDatas(device_context, g_watch_dump_info, dump_path, "watch_pre_" + name, watch_id, 0);
    }
  };
  device_context->GetKernelExecutor(false)->LaunchCallback(callback, stream_id, true);
}

uint64_t AsyncDumper::Dump(const device::DeviceContext *device_context, size_t stream_id,
                           const std::string &name,
                           const std::vector<tensor::BaseTensorPtr> &tensors) {
  std::vector<DumpAddrInfo> dump_addr_infos;
  for (const auto &tensor : tensors) {
    auto address = std::static_pointer_cast<device::DeviceAddress>(tensor->device_address());
    const auto &addr_info = address->address_common();
    auto storage = address->GetTensorStorageInfo();

    DumpAddrInfo
        dump_addr_info =
        {storage == nullptr ? addr_info->shape_vector_ : storage->ori_shape, addr_info->dtype_id_, addr_info->pointer_ref_count_->ptr(), addr_info->size_};
    dump_addr_infos.emplace_back(std::move(dump_addr_info));
  }
  auto op_id = MakeAclnnId();

  auto callback = [dump_addr_infos, name, device_context, op_id]() {
    static auto memset_id = GetMemsetOpId();
    if (memset_id == op_id) {
      if (g_watch_dump_info.dev_ptr == nullptr) {
        MS_LOG(ERROR) << "memset id " << memset_id << " but not watched";
      } else {
        device_context->GetKernelExecutor(false)->DoMemset(g_watch_dump_info.dev_ptr, g_watch_dump_info.size, 1);
      }
    }

    if (name == "aclnnInplaceCopy") {
      for (auto &dump_addr_info : dump_addr_infos) {
        MS_LOG(WARNING) << "Skip dump aclnnInplaceCopy " << dump_addr_info.dev_ptr << " size " << dump_addr_info.size
                        << " shape " << dump_addr_info.shape;
      }

      if (g_watch_dump_info.dev_ptr == nullptr) {
        return;
      }
    }

    auto device_id = MsContext::GetInstance()->get_param<uint32_t>(MS_CTX_DEVICE_ID);
    if (device_id != 0) {
      return;
    }

    uint64_t idx = 0;
    auto dump_path = GetRealDumpPath();

    if (g_watch_dump_info.dev_ptr != nullptr) {
      DumpDatas(device_context, g_watch_dump_info, dump_path, "watch_" + name, op_id, idx);
    }

    for (const auto &dump_info : dump_addr_infos) {
      static auto watch_id = WatchOpId();
      static auto watch_op_inner_id = WatchOpInnerId();
      if (watch_id == op_id && watch_op_inner_id == idx) {
        g_watch_dump_info.shape = dump_info.shape;
        g_watch_dump_info.type_id = dump_info.type_id;
        g_watch_dump_info.dev_ptr = dump_info.dev_ptr;
        g_watch_dump_info.size = dump_info.size;
      }
      static auto start_id = GetDumpStart();
      static auto end_id = GetDumpEnd();
      if (op_id < start_id || op_id > end_id) {
        idx++;
        continue;
      }

      DumpDatas(device_context, dump_info, dump_path, name, op_id, idx);
      idx++;
    }
  };
  device_context->GetKernelExecutor(false)->LaunchCallback(callback, stream_id, true);
  MS_LOG(WARNING) << "Disp " << op_id << " name " << name;
  return op_id;
}

void AsyncDumper::DumpKernelTensors(const device::DeviceContext *device_context,
                                   size_t stream_id,
                                   const std::string &name,
                                   const vector<device::KernelTensor *> &kts) {
  std::vector<DumpAddrInfo> dump_addr_infos;
  for (const auto &kt : kts) {
    const auto &addr_info = kt->address_common();
    DumpAddrInfo
        dump_addr_info =
        {addr_info->shape_vector_, addr_info->dtype_id_, addr_info->pointer_ref_count_->ptr(), addr_info->size_};
    dump_addr_infos.emplace_back(std::move(dump_addr_info));
  }
  auto callback = [dump_addr_infos, name, device_context]() {
    int idx = 0;
    auto op_id = MakeKernelExecutorId();
    if (g_watch_dump_info.dev_ptr != nullptr) {
      auto dump_path = GetRealDumpPath();
      DumpDatas(device_context, g_watch_dump_info, dump_path, "watch_" + std::to_string(op_id), op_id, idx);
    }

    for (const auto &dump_info : dump_addr_infos) {
      char host_buf[kHostBufByteSize] = {0};
      auto real_copy_size = std::min(kHostBufByteSize, dump_info.size);

      auto mem_cpy_ret = device_context->GetKernelExecutor(false)->CallAclrtMemcpy(host_buf, real_copy_size,
                                                                                   dump_info.dev_ptr, real_copy_size);
      if (!mem_cpy_ret) {
        MS_LOG(ERROR) << "Callback aclrtmemcpy for " << name << ". result is: " << mem_cpy_ret;
        idx++;
        continue;
      }
      MS_LOG(WARNING)
      << "Dump op " << name << " kernel id " << op_id << " dev ptr " << dump_info.dev_ptr << " data 0 " << *(reinterpret_cast<size_t *>(host_buf))
      << " 1 " << *(reinterpret_cast<size_t *>(host_buf + kHostBufByteSizeHalf));
      idx++;
    }
  };
  device_context->GetKernelExecutor(false)->LaunchCallback(callback, stream_id, true);
}
}
}