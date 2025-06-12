#include "plugin/res_manager/ascend/mind_graph/ascend_mind_graph.h"
#include "plugin/res_manager/ascend/stream_manager/ascend_stream_manager.h"
#include "plugin/res_manager/ascend/symbol_interface/acl_mdl_symbol.h"
#include "plugin/res_manager/ascend/symbol_interface/acl_rt_symbol.h"

#include "plugin/res_manager/ascend/event/ascend_event.h"
#include <cstdint>
#include <string>

#include "utils/log_adapter.h"
#include "plugin/res_manager/ascend/symbol_interface/symbol_utils.h"
#include "include/backend/mem_reuse/mem_tracker.h"

namespace mindspore::device::ascend {
AscendMindGraph::~AscendMindGraph() {
  if (finish_capture_graph_ && model_ri_) {
    auto ret = CALL_ASCEND_API(aclmdlRIDestroy, model_ri_);
    if (ret != ACL_ERROR_NONE) {
      MS_LOG(WARNING) << "aclmdlRIDestroy failed, ret:" << ret;
    }
  }
}

void AscendMindGraph::CaptureBegin(uint32_t stream_id) {
  if (finish_capture_graph_) {
    MS_LOG(EXCEPTION) << "Already capture a graph.";
  }

  capture_stream_ = AscendStreamMng::GetInstance().GetStream(stream_id);
  auto ret = CALL_ASCEND_API(aclmdlRICaptureBegin, capture_stream_, mode_);
  if (ret != ACL_ERROR_NONE) {
    MS_LOG(EXCEPTION) << "aclmdlRICaptureBegin failed, ret:" << ret;
  }

  CaptureGetInfo(stream_id);
}

void AscendMindGraph::CaptureGetInfo(uint32_t stream_id) {
  auto current_stream = AscendStreamMng::GetInstance().GetStream(stream_id);
  MS_EXCEPTION_IF_NULL(current_stream);
  MS_EXCEPTION_IF_NULL(capture_stream_);
  if (current_stream != capture_stream_) {
    MS_LOG(EXCEPTION) << "The current stream is not in capture status.";
  }
  aclmdlRICaptureStatus status;
  auto ret = CALL_ASCEND_API(aclmdlRICaptureGetInfo, capture_stream_, &status, &model_ri_);
  if (ret != ACL_ERROR_NONE) {
    MS_LOG(EXCEPTION) << "aclmdlRICaptureGetInfo failed, ret:" << ret;
  }
  if (status != aclmdlRICaptureStatus::ACL_MODEL_RI_CAPTURE_STATUS_ACTIVE) {
    MS_LOG(EXCEPTION) << "aclmdlRICaptureGetInfo got wrong status: " << status;
  }
}

void AscendMindGraph::CaptureEnd(uint32_t stream_id) {
  auto current_stream = AscendStreamMng::GetInstance().GetStream(stream_id);
  MS_EXCEPTION_IF_NULL(current_stream);
  MS_EXCEPTION_IF_NULL(capture_stream_);
  if (current_stream != capture_stream_) {
    MS_LOG(EXCEPTION) << "The current stream is not in capture status.";
  }

  auto ret = CALL_ASCEND_API(aclmdlRICaptureEnd, capture_stream_, &model_ri_);
  if (ret != ACL_ERROR_NONE) {
    MS_LOG(EXCEPTION) << "aclmdlRICaptureEnd failed, ret:" << ret;
  }

  finish_capture_graph_ = true;
}

void AscendMindGraph::ExecuteCaptureGraph(uint32_t stream_id) {
  auto stream = AscendStreamMng::GetInstance().GetStream(stream_id);
  MS_EXCEPTION_IF_NULL(stream);
  MS_EXCEPTION_IF_NULL(model_ri_);

  auto ret = CALL_ASCEND_API(aclmdlRIExecuteAsync, model_ri_, stream);
  if (ret != ACL_ERROR_NONE) {
    MS_LOG(EXCEPTION) << "aclmdlRIExecuteAsync failed, ret:" << ret;
  }
}
bool AscendMindGraph::HasCapturedGraph() const { return finish_capture_graph_; }
}  // namespace mindspore::device::ascend
