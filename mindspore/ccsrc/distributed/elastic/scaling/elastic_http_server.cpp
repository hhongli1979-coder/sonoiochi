#include "elastic_http_server.h"
#include <string>
#include <unordered_map>

RequestProcessResult CheckAndSetLocalNodeNum(std::string host, int_32t scale_num, bool &host_existed) {
  RequestProcessResult result(RequestProcessResultCode::kSuccess);
  if (each_host_node_num.find(host) != each_host_node_num.end()) {
    host_existed = true;
    if ((each_host_node_num[host] + scale_num) < 0) {
      ERROR_STATUS(result, RequestProcessResultCode::kInvalidInputs, "Host existed, but illegal scale_num value.")
      return result;
    }
    each_host_node_num[host] += scale_num;
  } else {  //  分开处理，避免新增负数机器情况下在map中新建key-value
    host_existed = false;
    if (scale_num < 0) {
      ERROR_STATUS(result, RequestProcessResultCode::kInvalidInputs, "New host, but illegal scale_num value.")
      return result;
    }
    each_host_node_num[host] = scale_num;
  }
  return result;
}

RequestProcessResult GetLocalNodeNum(std::string host, size_t &local_node_num) {
  RequestProcessResult result(RequestProcessResultCode::kSuccess);
  if (each_host_node_num.find(host) == each_host_node_num.end()) {
    ERROR_STATUS(result, RequestProcessResultCode::kInvalidInputs, "Host existed, but illegal scale_num value.")
    return result;
  }
  local_node_num = each_host_node_num[host];
  return result;
}

void ProcessScalePost(const std::shared_ptr<HttpMessageHandler> &resp) {
  MS_EXCEPTION_IF_NULL(resp);
  RequestProcessResult status(RequestProcessResultCode::kSuccess);
  status = resp->ParsePostMessageToJson();
  if (status != RequestProcessResultCode::kSuccess) {
    resp->ErrorResponse(HTTP_BADREQUEST, status);
    return;
  }

  int32_t scale_num = 0;
  status = resp->ParseValueFromKey(kScaleNum, &scale_num);
  if (status != RequestProcessResultCode::kSuccess) {
    resp->ErrorResponse(HTTP_BADREQUEST, status);
    return;
  }

  bool host_existed = false;
  // scale为负且set find为空返回failed，否则success
  status = CheckAndSetLocalNodeNum(resp->GetRequestHost(), scale_num, host_existed);
  if (status != RequestProcessResultCode::kSuccess) {
    resp->ErrorResponse(HTTP_BADREQUEST, status);
    return;
  }
  // 后续要新建枚举变量
  elastic_state = ScaleState::SCALED;

  total_node_num += scale_num;
  MS_LOG(INFO) << "After scale out, the total node num:" << total_node_num;

  nlohmann::json js;
  js["host-existed"] = host_existed;
  resp->AddRespString(js.dump());
  resp->AddRespHeadParam("Content-Type", "application/json");

  resp->SetRespCode(HTTP_OK);
  resp->SendResponse();
}

void ProcessScaleGet(const std::shared_ptr<HttpMessageHandler> &resp) {
  MS_EXCEPTION_IF_NULL(resp);
  RequestProcessResult status(RequestProcessResultCode::kSuccess);
  status = resp->ParsePostMessageToJson();
  if (status != RequestProcessResultCode::kSuccess) {
    resp->ErrorResponse(HTTP_BADREQUEST, status);
  }

  std::string resp_string = elastic_state;

  if (elastic_state == ScaleState::kScale) {
    int32_t local_node_num = 0;
    // find为空返回failed，否则success
    status = GetLocalNodeNum(resp->GetRequestHost(), local_node_num);
    if (status != RequestProcessResultCode::kSuccess) {
      resp->ErrorResponse(HTTP_BADREQUEST, status);
      return;
    }
    resp_string += total_node_num;
    resp_string += local_node_num;
  }

  MS_LOG(WARNING) << "The scale in node ids:" << scale_in_node_ids_;

  nlohmann::json js;
  js["message"] = resp_string;
  resp->AddRespString(js.dump());
  resp->AddRespHeadParam("Content-Type", "application/json");

  resp->SetRespCode(HTTP_OK);
  resp->SendResponse();
}