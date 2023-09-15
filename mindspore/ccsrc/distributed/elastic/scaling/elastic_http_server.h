#include "ps/core/communicator/http_request_handler.h"
#include "ps/core/communicator/http_server.h"

namespace mindspore {
namespace distributed {
namespace elastic {
namespace scaling{

using ps::core::RequestProcessResult;
using ps::core::RequestProcessResultCode;

RequestProcessResult CheckAndSetLocalNodeNum(std::string host, int32_t scale_num, bool &host_existed, std::unordered_map<std::string, uint32_t> &each_host_node_num);

RequestProcessResult GetLocalNodeNum(std::string host, size_t &local_node_num, std::unordered_map<std::string, uint32_t> &each_host_node_num);

}
}
}
}