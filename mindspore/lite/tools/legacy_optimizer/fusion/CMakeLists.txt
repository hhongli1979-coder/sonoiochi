add_library(fusion_mid OBJECT
        fusion_pattern.cc
        fusion_pass.cc
        conv_scale_bias_fusion_pass.cc
        conv_bn_fusion_pass.cc
        conv_scale_fusion_pass.cc
        conv_activation_fusion_pass.cc
        conv_relu_fusion_pass.cc
        conv_relu6_fusion_pass.cc
        conv_biasadd_fusion_pass.cc
        matmul_biasadd_fusion_pass.cc
        quant_cast_fusion_pass.cc
        batchnorm_fold_fusion_pass.cc
        format_trans_fusion_pass.cc
        )

target_link_libraries(fusion_mid securec)
