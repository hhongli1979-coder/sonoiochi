#cmake_minimum_required(VERSION 3.14)
#project (Lite)

INCLUDE_DIRECTORIES("${CMAKE_CURRENT_SOURCE_DIR}/../../")
INCLUDE_DIRECTORIES("${CMAKE_CURRENT_SOURCE_DIR}")
INCLUDE_DIRECTORIES("${TOP_DIR}/mindspore/ccsrc/backend/kernel_compiler/cpu")

file(GLOB_RECURSE PRIMITIVE_SRC_LIST ${CMAKE_CURRENT_SOURCE_DIR}/primitive/*.cc)

set(COMMON_SRC
        ${CMAKE_CURRENT_SOURCE_DIR}/../../src/common/file_utils.cc
        ${CMAKE_CURRENT_SOURCE_DIR}/../../src/common/utils.cc
        ${CMAKE_CURRENT_SOURCE_DIR}/../../src/common/log.cc
        ${CMAKE_CURRENT_SOURCE_DIR}../../../../../third_party/securec/src/memcpy_s.c
        ${PRIMITIVE_SRC_LIST}
        )

set(ENCRYPT_COMMON_SRC
        ${CMAKE_CURRENT_SOURCE_DIR}/wb_aes/wb_aes_util.cc
        )

set(ENCRYPT_SRC
        ${ENCRYPT_COMMON_SRC}
        ${CMAKE_CURRENT_SOURCE_DIR}/wb_aes/wb_aes_encrypt.cc
        )

set(DECRYPT_SRC
        ${ENCRYPT_COMMON_SRC}
        ${CMAKE_CURRENT_SOURCE_DIR}/wb_aes/wb_aes_decrypt.cc
        )

set(OBFUSCATOR_SRC
        ${CMAKE_CURRENT_SOURCE_DIR}/obfuscator.cc
        ${CMAKE_CURRENT_SOURCE_DIR}/obfuscator_flags.cc
        ${CMAKE_CURRENT_SOURCE_DIR}/../common/flag_parser.cc
        ${CMAKE_CURRENT_SOURCE_DIR}/../../src/errorcode.cc
        ${CMAKE_CURRENT_SOURCE_DIR}/../common/storage.cc
        )

set(DEOBFUSCATOR_SRC
        ${CMAKE_CURRENT_SOURCE_DIR}/deobfuscator.cc
        )

add_executable(msobfuscator
        ${CMAKE_CURRENT_SOURCE_DIR}/main.cc
        ${CMAKE_CURRENT_SOURCE_DIR}/../common/meta_graph_serializer.cc
        ${CMAKE_CURRENT_SOURCE_DIR}../../../../../third_party/securec/src/memset_s.c
        ${OBFUSCATOR_SRC}
        ${COMMON_SRC}
        ${ENCRYPT_SRC})

add_library(msdeobfuscator-lite SHARED
        ${DEOBFUSCATOR_SRC}
        ${COMMON_SRC}
        ${DECRYPT_SRC})

add_library(msdeobfuscator-lite_static STATIC
        ${DEOBFUSCATOR_SRC}
        ${COMMON_SRC}
        ${DECRYPT_SRC})
set_target_properties(msdeobfuscator-lite_static PROPERTIES OUTPUT_NAME "msdeobfuscator-lite")
set_target_properties(msdeobfuscator-lite_static PROPERTIES CLEAN_DIRECT_OUTPUT 1)

add_dependencies(msobfuscator fbs_src)
add_dependencies(msobfuscator fbs_inner_src)
add_dependencies(msdeobfuscator-lite fbs_src)
add_dependencies(msdeobfuscator-lite fbs_inner_src)
add_dependencies(msdeobfuscator-lite_static fbs_src)
add_dependencies(msdeobfuscator-lite_static fbs_inner_src)

if(PLATFORM_ARM32 OR PLATFORM_ARM64)
    target_link_libraries(msobfuscator log)
    target_link_libraries(msdeobfuscator-lite log)
    target_link_libraries(msdeobfuscator-lite_static log)
endif()

if("${CMAKE_BUILD_TYPE}" STREQUAL "Release")
    if(PLATFORM_ARM)
        add_custom_command(TARGET msdeobfuscator-lite POST_BUILD COMMAND
            ${ANDROID_NDK}/toolchains/aarch64-linux-android-4.9/prebuilt/linux-x86_64/aarch64-linux-android/bin/strip
            ${CMAKE_BINARY_DIR}/tools/obfuscator/libmsdeobfuscator-lite.so)
    elseif(PLATFORM_X86_64 AND CMAKE_SYSTEM_NAME MATCHES "Windows")
        add_custom_command(TARGET msdeobfuscator-lite POST_BUILD
                COMMAND strip ${CMAKE_BINARY_DIR}/tools/obfuscator/libmsdeobfuscator-lite.dll)
    else()
        add_custom_command(TARGET msdeobfuscator-lite POST_BUILD
                COMMAND strip ${CMAKE_BINARY_DIR}/tools/obfuscator/libmsdeobfuscator-lite.so)
        add_custom_command(TARGET msobfuscator POST_BUILD
                COMMAND strip ${CMAKE_BINARY_DIR}/tools/obfuscator/msobfuscator)
    endif()
endif()

