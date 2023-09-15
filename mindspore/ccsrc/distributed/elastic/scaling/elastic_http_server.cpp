#include "elastic_http_server.h"
#include <string>
#include <unordered_map>
namespace mindspore {
namespace distributed {
namespace elastic {
namespace scaling {

using ps::core::RequestProcessResult;
using ps::core::RequestProcessResultCode;

RequestProcessResult CheckAndSetLocalNodeNum(std::string host, int32_t scale_num, bool &host_existed,
                                             std::unordered_map<std::string, uint32_t> &each_host_node_num) {
  RequestProcessResult result(RequestProcessResultCode::kSuccess);
  if (each_host_node_num.find(host) != each_host_node_num.end()) {
    host_existed = true;
    if ((each_host_node_num[host] + scale_num) < 0) {
      ERROR_STATUS(result, RequestProcessResultCode::kInvalidInputs, "Host existed, but illegal scale_num value.");
      return result;
    }
    each_host_node_num[host] += scale_num;
  } else {  //  分开处理，避免新增负数机器情况下在map中新建key-value
    host_existed = false;
    if (scale_num < 0) {
      ERROR_STATUS(result, RequestProcessResultCode::kInvalidInputs, "New host, but illegal scale_num value.");
      return result;
    }
    each_host_node_num[host] = scale_num;
  }
  return result;
}

RequestProcessResult GetLocalNodeNum(std::string host, size_t &local_node_num,
                                     std::unordered_map<std::string, uint32_t> &each_host_node_num) {
  RequestProcessResult result(RequestProcessResultCode::kSuccess);
  if (each_host_node_num.find(host) == each_host_node_num.end()) {
    ERROR_STATUS(result, RequestProcessResultCode::kInvalidInputs, "Host existed, but illegal scale_num value.");
    return result;
  }
  local_node_num = each_host_node_num[host];
  return result;
}
}  // namespace scaling
}  // namespace elastic
}  // namespace distributed
}  // namespace mindspore