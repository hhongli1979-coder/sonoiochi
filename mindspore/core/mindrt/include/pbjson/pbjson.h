/*
 * Copyright (c) Huawei Technologies Co., Ltd. 2018-2019. All rights reserved.
 * Description: json function
 * Author: W00256264
 * Create: 2019-2-14
 */

#ifndef __PBJSON_H__
#define __PBJSON_H__

#include "cJSON.h"
#include "protobuf-c/protobuf-c.h"

namespace mindspore {

namespace utils {

enum PBJSON_RETURN_CODE {
  PBJSON_SUCCESS,             // 0: success
  PBJSON_ERR_JSON_FORMAT,     // 1: Illegal json format
  PBJSON_ERR_MEMORY,          // 2: The memory is used up
  PBJSON_ERR_FIELD_MISMATCH,  // 3: The field is mismatched
  PBJSON_ERR_FIELD_REPEATED,  // 4: One field should not repeated
  PBJSON_ERR_NOT_ARRAY,       // 5: Json is not an array required for repeatable field
  PBJSON_ERR_VALUE_SIZE,      // 6: Cannot calculate value size
  PBJSON_ERR_FIELD_LABEL,     // 7: Invalid field label
  PBJSON_ERR_TYPE_MISMATCH,   // 8: The type of field is mismatched
  PBJSON_ERR_FIELD_TYPE,      // 9: Invalid field type
  PBJSON_ERR_ENUM_VALUE,      // 10: Invalid enum value
  PBJSON_ERR_FIELD_MISS,      // 11: Missed required field
  PBJSON_ERR_BYTES,           // 12: Currently does not support the bytes type
  PBJSON_ERR_CJSON_CREATE,    // 13: cJSON_CreateXXX return nullptr
};

/*
    Description: convert a json object to a protobuf-c message
    Input: descriptor   the address of corresponding descriptor(global variable in the protobuf-c header file)
           jsonObject   json object
    Output: pbMessage   protobuf-c message
    Return: PBJSON_RETURN_CODE
    Caution: No parameter invalidity check
             The caller is responsible for releasing the memory pointed by "*pbMessage" on success
*/
int JsonObject2Pb(const ProtobufCMessageDescriptor *descriptor, const cJSON *jsonObject, ProtobufCMessage **pbMessage);

/*
    Description: convert a json string to a protobuf-c message
    Input: descriptor   the address of corresponding descriptor(global variable in the protobuf-c header file)
           jsonString   json string
    Output: pbMessage   protobuf-c message
    Return: PBJSON_RETURN_CODE
    Caution: No parameter invalidity check
             The caller is responsible for releasing the memory pointed by "*pbMessage" on success
*/
int JsonString2Pb(const ProtobufCMessageDescriptor *descriptor, const char *jsonString, ProtobufCMessage **pbMessage);

/*
    Description: convert a protobuf-c message to a json object
    Input: pbMessage    protobuf-c message
    Output: jsonObject  json object
    Return: PBJSON_RETURN_CODE
    Caution: No parameter invalidity check
             The caller is responsible for releasing the object pointed by "*jsonObject" on success
*/
int Pb2JsonObject(const ProtobufCMessage *pbMessage, cJSON **jsonObject);

/*
    Description: convert a protobuf-c message to a json string
    Input: pbMessage    protobuf-c message
           unformatted  'false' means output in a human readable way
    Output: jsonString  json string
    Return: PBJSON_RETURN_CODE
    Caution: No parameter invalidity check
             The caller is responsible for releasing the memory pointed by "*jsonString" on success
*/
int Pb2JsonString(const ProtobufCMessage *pbMessage, char **jsonString, bool unformatted = false);

}  // namespace utils

}  // namespace mindspore

#endif
