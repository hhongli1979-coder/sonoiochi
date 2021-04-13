file(GLOB_RECURSE _CRYPTO_SRC_FILES RELATIVE ${CMAKE_CURRENT_SOURCE_DIR} "*.cc")

add_library(_mindspore_crypto_obj OBJECT ${_CRYPTO_SRC_FILES})
