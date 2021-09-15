# 这里是两个路径 model_path: air文件的路径
#             output_model_name: 转换过后om的输出路径以及名字
#这里建议放在sdk/models里面 就可以不用修改pipeline里面的东西 modelpath也可以放在models里面 这边建议把放进sdk中的models文件下 并改名为facerecognition.om 这样不需要修改pipeline中的路径问题了

#记住 一定要用FP32的输出 因为FP16的输出不是很好取
model_path=$1
output_model_name=$2

/usr/local/Ascend/atc/bin/atc \
--model=$model_path \
--framework=1 \
--output=$output_model_name \
--input_format=NCHW \
--input_shape="actual_input_1:1,3,112,112" \
--soc_version=Ascend310 \
--insert_op_conf=./aipp.config
--output_type=FP32