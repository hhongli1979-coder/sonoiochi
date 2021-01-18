//
// Created by jojo on 1/18/21.
//

#include "gpu_stream_event_mgr.h"

namespace mindspore {
namespace device {
namespace gpu {
GPUStreamEventMgr &GPUStreamEventMgr::GetInstance() {
  static GPUStreamEventMgr instance;
  return instance;
}
}  // namespace gpu
}  // namespace device
}  // namespace mindspore
