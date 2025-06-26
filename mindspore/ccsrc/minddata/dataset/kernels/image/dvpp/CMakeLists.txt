file(GLOB_RECURSE _CURRENT_SRC_FILES RELATIVE ${CMAKE_CURRENT_SOURCE_DIR} "*.cc")
set_property(SOURCE ${_CURRENT_SRC_FILES} PROPERTY COMPILE_DEFINITIONS SUBMODULE_ID=mindspore::SubModuleId::SM_MD)
add_definitions(-DENABLE_DVPP_INTERFACE)
set(DVPP_IMAGE_SOURCE
        # Ascend310
        ascend310/dvpp_crop_jpeg_op.cc
        ascend310/dvpp_decode_resize_crop_jpeg_op.cc
        ascend310/dvpp_decode_resize_jpeg_op.cc
        ascend310/dvpp_decode_jpeg_op.cc
        ascend310/dvpp_decode_png_op.cc
        ascend310/dvpp_decode_video_op.cc
        ascend310/dvpp_normalize_op.cc
        ascend310/dvpp_resize_jpeg_op.cc
        # adaptor
        acl_adapter.cc
        )

if(ENABLE_D)
    include(${CMAKE_SOURCE_DIR}/cmake/graphengine_variables.cmake)
set(DVPP_IMAGE_SOURCE
        ${DVPP_IMAGE_SOURCE}
        # AlanA2G
        AlanA2G/dvpp_adjust_brightness_op.cc
        AlanA2G/dvpp_adjust_contrast_op.cc
        AlanA2G/dvpp_adjust_hue_op.cc
        AlanA2G/dvpp_adjust_saturation_op.cc
        AlanA2G/dvpp_adjust_sharpness_op.cc
        AlanA2G/dvpp_affine_op.cc
        AlanA2G/dvpp_auto_contrast_op.cc
        AlanA2G/dvpp_crop_op.cc
        AlanA2G/dvpp_convert_color_op.cc
        AlanA2G/dvpp_decode_op.cc
        AlanA2G/dvpp_equalize_op.cc
        AlanA2G/dvpp_erase_op.cc
        AlanA2G/dvpp_gaussian_blur_op.cc
        AlanA2G/dvpp_horizontal_flip_op.cc
        AlanA2G/dvpp_invert_op.cc
        AlanA2G/dvpp_normalize_v2_op.cc
        AlanA2G/dvpp_pad_op.cc
        AlanA2G/dvpp_perspective_op.cc
        AlanA2G/dvpp_posterize_op.cc
        AlanA2G/dvpp_resize_op.cc
        AlanA2G/dvpp_resized_crop_op.cc
        AlanA2G/dvpp_rotate_op.cc
        AlanA2G/dvpp_solarize_op.cc
        AlanA2G/dvpp_vertical_flip_op.cc
        )
endif()

add_library(kernels-dvpp-image OBJECT ${DVPP_IMAGE_SOURCE})
if(ENABLE_ACL OR MSLITE_ENABLE_ACL)
    add_subdirectory(utils)
endif()
