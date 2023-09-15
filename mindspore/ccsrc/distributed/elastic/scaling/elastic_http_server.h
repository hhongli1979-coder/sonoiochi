#include "ps/core/communicator/http_message_handler.h"

// Indicates the state of compute graph node.
enum class ElasticState {
  // There are no scale request, keep training.
  kNoscale = 0,

  // There are scale request and the cluster need to be restart.
  kScaled
};

RequestProcessResult CheckAndSetLocalNodeNum(std::string host, int32_t scale_num, bool &host_existed);

RequestProcessResult GetLocalNodeNum(std::string host, size_t &local_node_num);

void ProcessScalePost(const std::shared_ptr<HttpMessageHandler> &resp);

void ProcessScaleGet(const std::shared_ptr<HttpMessageHandler> &resp);