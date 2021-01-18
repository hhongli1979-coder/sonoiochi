//
// Created by jojo on 1/18/21.
//

#ifndef MINDSPORE_MINDSPORE_CCSRC_RUNTIME_DEVICE_GPU_GPU_STREAM_EVENT_MGR_H_
#define MINDSPORE_MINDSPORE_CCSRC_RUNTIME_DEVICE_GPU_GPU_STREAM_EVENT_MGR_H_

namespace mindspore {
namespace device {
namespace gpu {
class GPUStreamEventMgr {
 public:
  static GPUStreamEventMgr &GetInstance();

 private:
  GPUStreamEventMgr() = default;
  ~GPUStreamEventMgr() = default;

};
}  // namespace gpu
}  // namespace device
}  // namespace mindspore
#endif //MINDSPORE_MINDSPORE_CCSRC_RUNTIME_DEVICE_GPU_GPU_STREAM_EVENT_MGR_H_
