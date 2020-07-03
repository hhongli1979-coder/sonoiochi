message("=============enter tflite======================")
#set(FLATBUFFER_OU "${CMAKE_CURRENT_SOURCE_DIR}")
#execute_process(COMMAND find . -name "*.fbs" -print0 | xargs -0 "${FLATC}" -c -b --reflect-types --gen-mutable --reflect-names --gen-object-api -o "${FLATBUFFER_OU}" WORKING_DIRECTORY "FLATBUFFER_OU")
file(GLOB_RECURSE TFLITE_IN RELATIVE ${CMAKE_CURRENT_SOURCE_DIR} "${CMAKE_CURRENT_SOURCE_DIR}/*.fbs")
message("=============${FLATBUFFER_IN}======================")
set(TFLITE_OU "${CMAKE_BINARY_DIR}/mindspore/lite/tools/converter/tflite")
ms_build_flatbuffers("${TFLITE_IN}" "${TFLITE_IN}" tflite_converter_input "${TFLITE_OU}")

file(GLOB_RECURSE TFLITE_SRC_LIST ${CMAKE_CURRENT_SOURCE_DIR}/*.cc)

include_directories(${CMAKE_BINARY_DIR}/mindspore/lite/tools/converter/tflite)
#add_library(tflite_parser_mid OBJECT
 #       ${TFLITE_SRC_LIST}
#        )
