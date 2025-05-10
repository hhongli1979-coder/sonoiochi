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
void AscendMindGraph::CaptureBegin(uint32_t stream_id) {
  auto current_stream_ = AscendStreamMng::GetInstance().GetStream(stream_id);
  auto ret = CALL_ASCEND_API(aclmdlRICaptureBegin, current_stream_, mode);
  if (ret != ACL_ERROR_NONE) {
    MS_LOG(EXCEPTION) << "aclmdlRICaptureBegin failed, ret:" << ret;
  }
}

void AscendMindGraph::CaptureGetInfo(uint32_t stream_id) {
  auto current_stream_ = AscendStreamMng::GetInstance().GetStream(stream_id);
  auto ret = CALL_ASCEND_API(aclmdlRICaptureGetInfo, current_stream_, status, modelRI);
  if (ret != ACL_ERROR_NONE) {
    MS_LOG(EXCEPTION) << "aclmdlRICaptureGetInfo failed, ret:" << ret;
  }
}

void AscendMindGraph::CaptureEnd(uint32_t stream_id) {
  auto current_stream_ = AscendStreamMng::GetInstance().GetStream(stream_id);
//   aclmdlRI model_ri;
  auto ret = CALL_ASCEND_API(aclmdlRICaptureEnd, current_stream_, modelRI);
  if (ret != ACL_ERROR_NONE) {
    MS_LOG(EXCEPTION) << "aclmdlRICaptureEnd failed, ret:" << ret;
  }
}

void AscendMindGraph::ExecuteCaptureGraph(uint32_t stream_id) {
  auto current_stream_ = AscendStreamMng::GetInstance().GetStream(stream_id);
//   aclmdlRI model_ri;
  auto ret = CALL_ASCEND_API(aclmdlRIExecuteAsync, modelRI, current_stream_);
  if (ret != ACL_ERROR_NONE) {
    MS_LOG(EXCEPTION) << "aclmdlRIExecuteAsync failed, ret:" << ret;
  }
}
}  // namespace mindspore::device::ascend