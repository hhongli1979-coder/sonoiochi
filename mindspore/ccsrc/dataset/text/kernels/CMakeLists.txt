file(GLOB_RECURSE _CURRENT_SRC_FILES RELATIVE ${CMAKE_CURRENT_SOURCE_DIR} "*.cc")
set_property(SOURCE ${_CURRENT_SRC_FILES} PROPERTY COMPILE_DEFINITIONS SUBMODULE_ID=mindspore::SubModuleId::SM_MD)
add_library(text-kernels OBJECT
        basic_tokenizer_op.cc
        case_fold_op.cc
        lookup_op.cc
        jieba_tokenizer_op.cc
        normalize_utf8_op.cc
        regex_replace_op.cc
        regex_tokenizer_op.cc
        unicode_char_tokenizer_op.cc
        unicode_script_tokenizer_op.cc
        whitespace_tokenizer_op.cc
        wordpiece_tokenizer_op.cc
        )
