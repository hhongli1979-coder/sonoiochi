file(GLOB_RECURSE MS_CRYPTO_SRC_LIST RELATIVE ${CMAKE_CURRENT_SOURCE_DIR} *.cc)

add_library(mindspore_crypto STATIC ${MS_CRYPTO_SRC_LIST})
if(${CMAKE_SYSTEM_NAME} MATCHES "Linux")
    target_link_libraries(mindspore_crypto mindspore::crypto -pthread)
endif()
