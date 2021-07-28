/**
 * Copyright 2021 Huawei Technologies Co., Ltd
 *
 * Licensed under the Apache License, Version 2.0 (the "License");
 * you may not use this file except in compliance with the License.
 * You may obtain a copy of the License at
 *
 * http://www.apache.org/licenses/LICENSE-2.0
 *
 * Unless required by applicable law or agreed to in writing, software
 * distributed under the License is distributed on an "AS IS" BASIS,
 * WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
 * See the License for the specific language governing permissions and
 * limitations under the License.
 */

#include <new>
#include <cstdlib>
#include <cstring>
#include "pbjson/pbjson.h"
#include "protobuf-c/protobuf-c.h"
#include "cJSON.h"
#include "securec/include/securec.h"

namespace mindspore {

namespace utils {

/******************************** Begin of bitmap utils ********************************/

using Bitmap = char *;
#define BITMAP_EMPTY nullptr
constexpr int BITS_PER_CHAR = 8;
constexpr int BYTE_SIZE_4 = 4;
constexpr int BYTE_SIZE_8 = 8;
static Bitmap BitmapNew(int bitCount) {
  return new (std::nothrow) char[(bitCount + BITS_PER_CHAR - 1) / BITS_PER_CHAR]();
}

static void BitmapDelete(Bitmap bitmap) { delete[](bitmap); }

static void BitmapSet(Bitmap bitmap, unsigned int pos) {
  unsigned int bitVal = (static_cast<unsigned int>(bitmap[pos / BITS_PER_CHAR])) | (1 << (pos & (BITS_PER_CHAR - 1)));
  bitmap[pos / BITS_PER_CHAR] = static_cast<int>(bitVal);
}

static int BitmapTest(const Bitmap bitmap, unsigned int pos) {
  auto bitVal = static_cast<unsigned int>(bitmap[pos / BITS_PER_CHAR]);
  return (bitVal & (1 << (pos & (BITS_PER_CHAR - 1)))) ? 1 : 0;
}

/******************************** End of bitmap utils ********************************/

static size_t Json2PbValueSize(ProtobufCType type) {
  switch (type) {
    case PROTOBUF_C_TYPE_INT32:
    case PROTOBUF_C_TYPE_SINT32:
    case PROTOBUF_C_TYPE_SFIXED32:
    case PROTOBUF_C_TYPE_UINT32:
    case PROTOBUF_C_TYPE_FIXED32:
    case PROTOBUF_C_TYPE_ENUM:
    case PROTOBUF_C_TYPE_FLOAT:
      return BYTE_SIZE_4;  // Probobuf uses fixed 4 byte length encoding for those types
    case PROTOBUF_C_TYPE_INT64:
    case PROTOBUF_C_TYPE_SINT64:
    case PROTOBUF_C_TYPE_SFIXED64:
    case PROTOBUF_C_TYPE_UINT64:
    case PROTOBUF_C_TYPE_FIXED64:
    case PROTOBUF_C_TYPE_DOUBLE:
      return BYTE_SIZE_8;  // Probobuf uses fixed 8 byte length encoding for those types
    case PROTOBUF_C_TYPE_BOOL:
      return sizeof(protobuf_c_boolean);
    case PROTOBUF_C_TYPE_STRING:
      return sizeof(char *);
    case PROTOBUF_C_TYPE_BYTES:
      return sizeof(ProtobufCBinaryData);
    case PROTOBUF_C_TYPE_MESSAGE:
      return sizeof(ProtobufCMessage *);
    default:
      return 0;
  }
}

static int Json2PbValuePreCheck(const cJSON *jsonObject, const ProtobufCFieldDescriptor *field) {
  switch (field->type) {
    case PROTOBUF_C_TYPE_INT32:
    case PROTOBUF_C_TYPE_SINT32:
    case PROTOBUF_C_TYPE_SFIXED32:
    case PROTOBUF_C_TYPE_UINT32:
    case PROTOBUF_C_TYPE_FIXED32:
    case PROTOBUF_C_TYPE_FLOAT:
    case PROTOBUF_C_TYPE_INT64:
    case PROTOBUF_C_TYPE_SINT64:
    case PROTOBUF_C_TYPE_SFIXED64:
    case PROTOBUF_C_TYPE_UINT64:
    case PROTOBUF_C_TYPE_FIXED64:
    case PROTOBUF_C_TYPE_DOUBLE:
      if (!cJSON_IsNumber(jsonObject)) {
        return PBJSON_ERR_TYPE_MISMATCH;
      }
      break;

    case PROTOBUF_C_TYPE_BOOL:
      if (!cJSON_IsBool(jsonObject)) {
        return PBJSON_ERR_TYPE_MISMATCH;
      }
      if (!cJSON_IsTrue(jsonObject) && !cJSON_IsFalse(jsonObject)) {
        return PBJSON_ERR_TYPE_MISMATCH;
      }
      break;

    case PROTOBUF_C_TYPE_ENUM:
    case PROTOBUF_C_TYPE_STRING:
      if (!cJSON_IsString(jsonObject)) {
        return PBJSON_ERR_TYPE_MISMATCH;
      }
      break;

    case PROTOBUF_C_TYPE_BYTES:
      return PBJSON_SUCCESS;

    case PROTOBUF_C_TYPE_MESSAGE:
      if (!cJSON_IsObject(jsonObject)) {
        return PBJSON_ERR_TYPE_MISMATCH;
      }
      break;

    default:
      return PBJSON_ERR_FIELD_TYPE;
  }
  return PBJSON_SUCCESS;
}

static int Json2PbValue(const cJSON *jsonObject, const ProtobufCFieldDescriptor *field, void *value,
                        const unsigned int valueLen) {
  int typeCheckRet = Json2PbValuePreCheck(jsonObject, field);
  if (typeCheckRet != PBJSON_SUCCESS) {
    return typeCheckRet;
  }
  int rc = PBJSON_SUCCESS;
  switch (field->type) {
    case PROTOBUF_C_TYPE_INT32:
    case PROTOBUF_C_TYPE_SINT32:
    case PROTOBUF_C_TYPE_SFIXED32:
      int32_t valueInt32;
      valueInt32 = (int32_t)(int64_t)jsonObject->valuedouble;
      rc = memcpy_s(value, valueLen, &valueInt32, sizeof(valueInt32));
      break;

    case PROTOBUF_C_TYPE_UINT32:
    case PROTOBUF_C_TYPE_FIXED32:
      uint32_t valueUint32;
      valueUint32 = (uint32_t)(uint64_t)(int64_t)jsonObject->valuedouble;
      rc = memcpy_s(value, valueLen, &valueUint32, sizeof(valueUint32));
      break;

    case PROTOBUF_C_TYPE_ENUM: {
      const ProtobufCEnumValue *valueEnum = nullptr;
      int32_t v;
      valueEnum = protobuf_c_enum_descriptor_get_value_by_name((const ProtobufCEnumDescriptor *)field->descriptor,
                                                               cJSON_GetStringValue(const_cast<cJSON *>(jsonObject)));
      if (valueEnum == nullptr) {
        return PBJSON_ERR_ENUM_VALUE;
      }
      v = (int32_t)valueEnum->value;
      rc = memcpy_s(value, valueLen, &v, sizeof(v));
    } break;

    case PROTOBUF_C_TYPE_FLOAT:
      float valueFloat;
      valueFloat = static_cast<float>(jsonObject->valuedouble);
      rc = memcpy_s(value, valueLen, &valueFloat, sizeof(valueFloat));
      break;

    case PROTOBUF_C_TYPE_INT64:
    case PROTOBUF_C_TYPE_SINT64:
    case PROTOBUF_C_TYPE_SFIXED64:
      int64_t valueInt64;
      valueInt64 = static_cast<int64_t>(jsonObject->valuedouble);
      rc = memcpy_s(value, valueLen, &valueInt64, sizeof(valueInt64));
      break;

    case PROTOBUF_C_TYPE_UINT64:
    case PROTOBUF_C_TYPE_FIXED64:
      uint64_t valueUint64;
      valueUint64 = static_cast<uint64_t>(jsonObject->valuedouble);
      rc = memcpy_s(value, valueLen, &valueUint64, sizeof(valueUint64));
      break;

    case PROTOBUF_C_TYPE_DOUBLE:
      double valueDouble;
      valueDouble = jsonObject->valuedouble;
      rc = memcpy_s(value, valueLen, &valueDouble, sizeof(valueDouble));
      break;

    case PROTOBUF_C_TYPE_BOOL: {
      protobuf_c_boolean valueBool = cJSON_IsTrue(jsonObject) ? 1 : 0;
      rc = memcpy_s(value, valueLen, &valueBool, sizeof(valueBool));
    } break;

    case PROTOBUF_C_TYPE_STRING: {
      const char *valueString = nullptr;
      char *jsonStr = cJSON_GetStringValue(const_cast<cJSON *>(jsonObject));
      if (jsonStr == nullptr) {
        return PBJSON_ERR_MEMORY;
      }
      valueString = strdup(jsonStr);
      if (valueString == nullptr) {
        return PBJSON_ERR_MEMORY;
      }
      *(char **)value = const_cast<char *>(valueString);
    } break;

    case PROTOBUF_C_TYPE_BYTES:
      return PBJSON_ERR_BYTES;

    case PROTOBUF_C_TYPE_MESSAGE: {
      ProtobufCMessage *pbMessage = nullptr;
      int retCode;
      retCode = JsonObject2Pb((const ProtobufCMessageDescriptor *)field->descriptor, jsonObject, &pbMessage);
      if (retCode != PBJSON_SUCCESS) {
        return retCode;
      }
      // Copy the address of the pointer(pbMessage) to value
      rc = memcpy_s(value, valueLen, &pbMessage, sizeof(pbMessage));
    } break;

    default:
      return PBJSON_ERR_FIELD_TYPE;
  }

  return rc;
}

// Ignore json null values
static int JsonArraySize(const cJSON *jsonArray) {
  int size = 0;
  for (cJSON *iterator = (jsonArray != nullptr) ? (jsonArray)->child : nullptr; iterator != nullptr;
       iterator = iterator->next) {
    if (cJSON_IsNull(iterator)) {
      continue;
    }
    ++size;
  }

  return size;
}

static int Json2PbArrayFieldOneMember(const cJSON *jsonObject, const ProtobufCFieldDescriptor *field, void *value,
                                      const unsigned int valueLen, void *quantifier) {
  // Compatible with libprocess: convert the format to an array if the json format is not an array
  void *oneMemberArray = malloc(sizeof(void *));
  if (oneMemberArray == nullptr) {
    return PBJSON_ERR_MEMORY;
  }
  // 1. dest is valid 2. destsz equals to count and both are valid.
  // memset_s will always executes successfully.
  (void)memset_s(oneMemberArray, sizeof(void *), 0, sizeof(void *));
  int retCode = Json2PbValue(jsonObject, field, oneMemberArray, sizeof(void *));
  if (retCode != PBJSON_SUCCESS) {
    free(oneMemberArray);
    *reinterpret_cast<size_t *>(quantifier) = 0;
    return retCode;
  }
  int ret = memcpy_s(value, valueLen, &oneMemberArray, sizeof(oneMemberArray));
  if (ret != 0) {
    free(oneMemberArray);
    *reinterpret_cast<size_t *>(quantifier) = 0;
    return PBJSON_ERR_MEMORY;
  }
  *reinterpret_cast<size_t *>(quantifier) = 1;
  return PBJSON_SUCCESS;
}

static int Json2PbArrayField(const cJSON *jsonObject, const ProtobufCFieldDescriptor *field, void *value,
                             const unsigned int valueLen, void *quantifier) {
  if (!cJSON_IsArray(jsonObject)) {
    return Json2PbArrayFieldOneMember(jsonObject, field, value, valueLen, quantifier);
  }

  int itemCounts = JsonArraySize(jsonObject);
  size_t valueSize = Json2PbValueSize(field->type);
  if (itemCounts <= 0 || valueSize == 0) {
    return itemCounts <= 0 ? PBJSON_SUCCESS : PBJSON_ERR_VALUE_SIZE;
  }

  size_t memSize = valueSize * itemCounts;
  void *valueArray = malloc(memSize);
  if (valueArray == nullptr) {
    return PBJSON_ERR_MEMORY;
  }

  // 1. dest is valid 2. destsz equals to count and both are valid.
  // memset_s will always executes successfully.
  (void)memset_s(valueArray, memSize, 0, memSize);
  int index = 0;
  for (cJSON *iterator = (jsonObject != nullptr) ? (jsonObject)->child : nullptr; iterator != nullptr;
       iterator = iterator->next) {
    if (cJSON_IsNull(iterator)) {
      continue;
    }

    int retCode = Json2PbValue(iterator, field,
                               reinterpret_cast<void *>(reinterpret_cast<char *>(valueArray) + (valueSize * index)),
                               (memSize - valueSize * index));
    if (retCode != PBJSON_SUCCESS) {
      if (field->type == PROTOBUF_C_TYPE_STRING) {
        for (int i = 0; i < index; ++i) {
          free(reinterpret_cast<char **>(valueArray)[i]);
        }
      } else if (field->type == PROTOBUF_C_TYPE_MESSAGE) {
        for (int i = 0; i < index; ++i) {
          protobuf_c_message_free_unpacked((reinterpret_cast<ProtobufCMessage **>(valueArray))[i], nullptr);
        }
      }

      free(valueArray);
      *reinterpret_cast<size_t *>(quantifier) = 0;
      return retCode;
    }
    ++index;
  }
  // Copy the address of the pointer(valueArray) to value
  int ret = memcpy_s(value, valueLen, &valueArray, sizeof(valueArray));
  if (ret != 0) {
    free(valueArray);
    return PBJSON_ERR_MEMORY;
  }

  *reinterpret_cast<size_t *>(quantifier) = itemCounts;

  return PBJSON_SUCCESS;
}

// Caution: the caller is responsible for releasing the pbMessage
static int Json2PbField(const cJSON *jsonObject, const ProtobufCFieldDescriptor *field, ProtobufCMessage *pbMessage,
                        const unsigned int pbMessageLen) {
  void *value = reinterpret_cast<char *>(pbMessage) + field->offset;
  const unsigned int valueLen = pbMessageLen - field->offset;
  void *quantifier = reinterpret_cast<char *>(pbMessage) + field->quantifier_offset;

  if (field->flags & PROTOBUF_C_FIELD_FLAG_ONEOF) {
    *reinterpret_cast<uint32_t *>(quantifier) = field->id;
  }

  switch (field->label) {
    case PROTOBUF_C_LABEL_OPTIONAL:
      if ((field->type != PROTOBUF_C_TYPE_MESSAGE) && (field->type != PROTOBUF_C_TYPE_STRING) &&
          !(field->flags & PROTOBUF_C_FIELD_FLAG_ONEOF)) {
        *reinterpret_cast<protobuf_c_boolean *>(quantifier) = 1;  // true
      }
    // Fall through
    case PROTOBUF_C_LABEL_REQUIRED:
      return Json2PbValue(jsonObject, field, value, valueLen);

    case PROTOBUF_C_LABEL_REPEATED:
      return Json2PbArrayField(jsonObject, field, value, valueLen, quantifier);

    default:
      return PBJSON_ERR_FIELD_LABEL;
  }
}

bool JsonProcessObject(const ProtobufCMessageDescriptor *descriptor, const Bitmap bitmap, const cJSON *iterator,
                       int *retCode, ProtobufCMessage **pbMessage) {
  const ProtobufCFieldDescriptor *field = protobuf_c_message_descriptor_get_field_by_name(descriptor, iterator->string);
  if (field == nullptr) {
    return true;  // Compatibility handling
  }

  if (cJSON_IsNull(iterator)) {
    return true;  // The field is considered to be absent
  }

  unsigned int fieldPos = field - descriptor->fields;
  if (BitmapTest(bitmap, fieldPos)) {
    *retCode = PBJSON_ERR_FIELD_REPEATED;
    return false;
  }
  BitmapSet(bitmap, fieldPos);

  unsigned int pbMessageLen = descriptor->sizeof_message;
  *retCode = Json2PbField(iterator, field, *pbMessage, pbMessageLen);
  if (*retCode != PBJSON_SUCCESS) {
    return false;
  }

  return true;
}

int JsonObject2Pb(const ProtobufCMessageDescriptor *descriptor, const cJSON *jsonObject, ProtobufCMessage **pbMessage) {
  int retCode;
  Bitmap bitmap;  // Check if the required fields are missing

  bitmap = BITMAP_EMPTY;
  if (descriptor->sizeof_message > 0) {
    *pbMessage = reinterpret_cast<ProtobufCMessage *>(malloc(descriptor->sizeof_message));
    if (*pbMessage == nullptr) {
      retCode = PBJSON_ERR_MEMORY;
      goto ERROR;
    }
  } else {
    retCode = PBJSON_ERR_MEMORY;
    goto ERROR;
  }

  protobuf_c_message_init(descriptor, *pbMessage);

  bitmap = BitmapNew(descriptor->n_fields);
  if (BITMAP_EMPTY == bitmap) {
    retCode = PBJSON_ERR_MEMORY;
    goto ERROR;
  }

  for (cJSON *iterator = (jsonObject != nullptr) ? (jsonObject)->child : nullptr; iterator != nullptr;
       iterator = iterator->next) {
    if (!JsonProcessObject(descriptor, bitmap, iterator, &retCode, pbMessage)) {
      goto ERROR;
    }
  }

  unsigned i;
  for (i = 0; i < descriptor->n_fields; ++i) {
    const ProtobufCFieldDescriptor *field = descriptor->fields + i;
    if ((field->label == PROTOBUF_C_LABEL_REQUIRED) && !field->default_value && !BitmapTest(bitmap, i)) {
      retCode = PBJSON_ERR_FIELD_MISS;
      goto ERROR;
    }
  }

  BitmapDelete(bitmap);
  return PBJSON_SUCCESS;

ERROR:
  if (*pbMessage) {
    protobuf_c_message_free_unpacked(*pbMessage, nullptr);
    *pbMessage = nullptr;
  }

  if (bitmap != BITMAP_EMPTY) {
    BitmapDelete(bitmap);
  }

  return retCode;
}

int JsonString2Pb(const ProtobufCMessageDescriptor *descriptor, const char *jsonString, ProtobufCMessage **pbMessage) {
  cJSON *jsonObject = cJSON_Parse(jsonString);
  if (jsonObject == nullptr) {
    return PBJSON_ERR_JSON_FORMAT;
  }

  int ret = JsonObject2Pb(descriptor, jsonObject, pbMessage);
  cJSON_Delete(jsonObject);
  return ret;
}

// Caution: the caller is responsible for releasing the "*jsonValue" on success
static int Pb2JsonValue(const ProtobufCFieldDescriptor *field, const void *pbValue, cJSON **jsonValue) {
  switch (field->type) {
    case PROTOBUF_C_TYPE_INT32:
    case PROTOBUF_C_TYPE_SINT32:
    case PROTOBUF_C_TYPE_SFIXED32:
      *jsonValue = cJSON_CreateNumber(*(reinterpret_cast<int32_t *>(const_cast<void *>(pbValue))));
      break;

    case PROTOBUF_C_TYPE_UINT32:
    case PROTOBUF_C_TYPE_FIXED32:
      *jsonValue = cJSON_CreateNumber(*(reinterpret_cast<uint32_t *>(const_cast<void *>(pbValue))));
      break;

    case PROTOBUF_C_TYPE_INT64:
    case PROTOBUF_C_TYPE_SINT64:
    case PROTOBUF_C_TYPE_SFIXED64:
      *jsonValue = cJSON_CreateNumber(*(reinterpret_cast<int64_t *>(const_cast<void *>(pbValue))));
      break;

    case PROTOBUF_C_TYPE_UINT64:
    case PROTOBUF_C_TYPE_FIXED64:
      *jsonValue = cJSON_CreateNumber(*(reinterpret_cast<uint64_t *>(const_cast<void *>(pbValue))));
      break;

    case PROTOBUF_C_TYPE_FLOAT:
      *jsonValue = cJSON_CreateNumber(*(reinterpret_cast<float *>(const_cast<void *>(pbValue))));
      break;

    case PROTOBUF_C_TYPE_DOUBLE:
      *jsonValue = cJSON_CreateNumber(*(reinterpret_cast<double *>(const_cast<void *>(pbValue))));
      break;

    case PROTOBUF_C_TYPE_BOOL:
      *jsonValue = cJSON_CreateBool(*(reinterpret_cast<protobuf_c_boolean *>(const_cast<void *>(pbValue))));
      break;

    case PROTOBUF_C_TYPE_ENUM:
      const ProtobufCEnumValue *enumValue;
      enumValue = protobuf_c_enum_descriptor_get_value((const ProtobufCEnumDescriptor *)field->descriptor,
                                                       *(reinterpret_cast<int *>(const_cast<void *>(pbValue))));
      if (enumValue == nullptr) {
        return PBJSON_ERR_ENUM_VALUE;
      }

      *jsonValue = cJSON_CreateString(const_cast<char *>(enumValue->name));
      break;

    case PROTOBUF_C_TYPE_STRING:
      char *pbString;
      pbString = *reinterpret_cast<char **>(const_cast<void *>(pbValue));
      if (nullptr == pbString) {
        return PBJSON_ERR_FIELD_MISS;
      }
      *jsonValue = cJSON_CreateString(pbString);
      break;

    case PROTOBUF_C_TYPE_BYTES:
      return PBJSON_ERR_BYTES;

    case PROTOBUF_C_TYPE_MESSAGE:
      const ProtobufCMessage *pbMessage;
      pbMessage = *(const ProtobufCMessage **)(const_cast<void *>(pbValue));
      if (nullptr == pbMessage) {
        return PBJSON_ERR_FIELD_MISS;
      }
      return Pb2JsonObject(pbMessage, jsonValue);

    default:
      return PBJSON_ERR_FIELD_TYPE;
  }

  if (*jsonValue) {
    return PBJSON_SUCCESS;
  } else {
    return PBJSON_ERR_CJSON_CREATE;
  }
}

static int Pb2JsonFieldOptional(const ProtobufCFieldDescriptor *field, const void *pbValue, const void *pbQuantifier,
                                cJSON **jsonValue) {
  if (field->flags & PROTOBUF_C_FIELD_FLAG_ONEOF) {
    if (*reinterpret_cast<uint32_t *>(const_cast<void *>(pbQuantifier)) == field->id) {
      if (field->type == PROTOBUF_C_TYPE_MESSAGE || field->type == PROTOBUF_C_TYPE_STRING) {
        if ((pbValue == nullptr) || (field->default_value == pbValue)) {
          return PBJSON_SUCCESS;
        }
      }
    } else {
      return PBJSON_SUCCESS;
    }
  }

  protobuf_c_boolean has;
  has = 0;  // false
  if ((field->type == PROTOBUF_C_TYPE_MESSAGE) || (field->type == PROTOBUF_C_TYPE_STRING)) {
    if (*(const void *const *)pbValue) {
      has = 1;  // true
    }
  } else {
    if (*(const protobuf_c_boolean *)pbQuantifier) {
      has = 1;  // true
    }
  }

  if (has || field->default_value) {
    return Pb2JsonValue(field, pbValue, jsonValue);
  }
  return PBJSON_SUCCESS;
}
// Caution: the caller is responsible for releasing the "*jsonValue" on success
static int Pb2JsonField(const ProtobufCFieldDescriptor *field, const void *pbValue, const void *pbQuantifier,
                        cJSON **jsonValue) {
  switch (field->label) {
    case PROTOBUF_C_LABEL_REQUIRED:
      return Pb2JsonValue(field, pbValue, jsonValue);
    case PROTOBUF_C_LABEL_OPTIONAL:
      return Pb2JsonFieldOptional(field, pbValue, pbQuantifier, jsonValue);
    case PROTOBUF_C_LABEL_REPEATED:
      size_t itemCounts;
      itemCounts = *reinterpret_cast<size_t *>(const_cast<void *>(pbQuantifier));
      if (itemCounts) {
        size_t valueSize = Json2PbValueSize(field->type);
        if (0 == valueSize) {
          return PBJSON_ERR_VALUE_SIZE;
        }

        cJSON *jsonArray = cJSON_CreateArray();
        if (jsonArray == nullptr) {
          return PBJSON_ERR_MEMORY;
        }

        size_t i;
        for (i = 0; i < itemCounts; ++i) {
          const char *itemValue = *(char *const *)pbValue + (valueSize * i);
          cJSON *jsonItem = nullptr;
          int retCode;
          retCode = Pb2JsonValue(field, itemValue, &jsonItem);
          if (PBJSON_SUCCESS == retCode) {
            cJSON_AddItemToObject(jsonArray, field->name, jsonItem);
          } else {
            cJSON_Delete(jsonArray);
            return retCode;
          }
        }

        *jsonValue = jsonArray;
      }
      break;

    default:
      return PBJSON_ERR_FIELD_LABEL;
  }

  return PBJSON_SUCCESS;
}

int Pb2JsonObject(const ProtobufCMessage *pbMessage, cJSON **jsonObject) {
  cJSON *jsonRet;
  unsigned index;

  jsonRet = cJSON_CreateObject();
  if (jsonRet == nullptr) {
    return PBJSON_ERR_CJSON_CREATE;
  }

  for (index = 0; index < pbMessage->descriptor->n_fields; ++index) {
    const ProtobufCFieldDescriptor *field = pbMessage->descriptor->fields + index;
    const void *pbValue = ((const char *)pbMessage) + field->offset;
    const void *pbQuantifier = ((const char *)pbMessage) + field->quantifier_offset;
    cJSON *jsonValue = nullptr;
    int retCode = Pb2JsonField(field, pbValue, pbQuantifier, &jsonValue);
    if (retCode != PBJSON_SUCCESS) {
      cJSON_Delete(jsonRet);
      *jsonObject = nullptr;
      return retCode;
    }
    // Ignore optional fields without values
    if (jsonValue != nullptr) {
      cJSON_AddItemToObject(jsonRet, field->name, jsonValue);
    }
  }

  *jsonObject = jsonRet;
  return PBJSON_SUCCESS;
}

int Pb2JsonString(const ProtobufCMessage *pbMessage, char **jsonString, bool unformatted) {
  int retCode;
  cJSON *jsonObject = nullptr;

  retCode = Pb2JsonObject(pbMessage, &jsonObject);
  if (PBJSON_SUCCESS == retCode) {
    *jsonString = unformatted ? cJSON_PrintUnformatted(jsonObject) : cJSON_Print(jsonObject);
    cJSON_Delete(jsonObject);
  } else {
    *jsonString = nullptr;
  }

  return retCode;
}

}  // namespace utils
}  // namespace mindspore
