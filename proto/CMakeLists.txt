cmake_minimum_required(VERSION 3.5)
project(protoDemo)

找到Protobuf库
find_library(protobuf_LIB libprotobuf.lib PATHS "D:\MindSpore\thirdParty\protobuf_3.13.0_658c4fae89080bd96c52c0adab68f106ddf2107a0d213d985273d52a06657bda\lib" PATH_SUFFIXES LIBSUFFIXESPATHNODEFAULTPATH)message(
{protobuf_LIB})
include_directories("D:/MindSpore/.mslib/protobuf_3.13.0_658c4fae89080bd96c52c0adab68f106ddf2107a0d213d985273d52a06657bda/include")

添加生成的Protobuf文件
file(GLOB PROTO_SOURCES "mind_ir.pb.cc")

if(MSVC)
set(MSVC_PROTO_EXPORT "PROTO_DLL_EXPORT:")
string(CONCAT macro_content "#ifdef PROTO_EXPORT\n" "#define PROTO_DLL_EXPORT __declspec(dllexport)\n" "#else\n"
"#define PROTO_DLL_EXPORT __declspec(dllimport)\n" "#endif\n")
file(WRITE proto_marco.h ${macro_content})
endif()

function(insert_msvc_export_macro header_file)
message("this is {header_file}") 
execute_process( 
COMMAND sed -i '10a#include "proto_marco.h"'
{header_file}
OUTPUT_VARIABLE SED_OUTPUT
)
endfunction()

insert_msvc_export_macro("mind_ir.pb.h")

添加动态库
add_library(proto SHARED ${PROTO_SOURCES})
target_compile_definitions(proto PRIVATE PROTO_EXPORT)

链接Protobuf库
target_link_libraries(proto ${protobuf_LIB})
#target_compile_definitions(proto PRIVATE PROTOBUF_USE_DLLS)

add_executable(Main main.cc mind_ir.cc)
target_link_libraries(Main PRIVATE proto ${protobuf_LIB})