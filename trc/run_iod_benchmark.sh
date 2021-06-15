base=`git rev-parse --show-toplevel`

function file_fmt() {
 file=$1
 ext="${file##*.}"
 folder=${file%/*}
 model_path="${file%.*}"
 model_name=${model_path##*/}
 case ${ext} in
   'tflite')
    fmt=TFLITE
    ;;
   
   'mindir')
    fmt=MINDIR
    ;;
   
   'onnx')
    fmt=ONNX
    ;;
   
   'prototxt')
    fmt=CAFFE
    weightParam="--weightFile=${model_path}.caffemodel"
    ;;
   
   'ms')
    fmt=MS
    ;;
   
   ?)
    echo "file extension ${ext} not known"
    exit 1
    ;;
  esac
}

run_arm() {
${adb} -s ${device_id} shell "mkdir -p ${work_dir}"
#push application
${adb} -s ${device_id} push ${app_path} ${work_dir}
#push input data
${adb} -s ${device_id} push ${in_folder}/${model_name}_input*.bin ${work_dir}
${adb} -s ${device_id} push ${in_folder}/${model_name}_output*.bin ${work_dir}
#push model
${adb} -s ${device_id} push ${model_path} ${work_dir}
#push libraries
${adb} -s ${device_id} push ${base}/mindspore/lite/build/src/libmindspore-lite.so ${work_dir}
${adb} -s ${device_id} push ${base}/mindspore/lite/build/src/libmindspore-lite-train.so ${work_dir}
${adb} -s ${device_id} push ${base}/mindspore/lite/build//minddata/libminddata-lite.so ${work_dir}
${adb} -s ${device_id} push ${base}/mindspore/lite/build/_deps/jpeg_turbo-src/_build/libjpeg.so ${work_dir}
${adb} -s ${device_id} push ${base}/mindspore/lite/build/_deps/jpeg_turbo-src/_build/libturbojpeg.so ${work_dir}

${adb} -s ${device_id} push /opt/tools/hwhiai-ddk-100.500.010.010/sample/huawei-hiaifoundation-ironline-android-cpp-demo/IR_Demo_Soure_Code/app/libs/arm64-v8a/libhiai.so ${work_dir}
${adb} -s ${device_id} push /opt/tools/hwhiai-ddk-100.500.010.010/sample/huawei-hiaifoundation-ironline-android-cpp-demo/IR_Demo_Soure_Code/app/libs/arm64-v8a/libhiai_ir.so ${work_dir}
${adb} -s ${device_id} push /opt/tools/hwhiai-ddk-100.500.010.010/sample/huawei-hiaifoundation-ironline-android-cpp-demo/IR_Demo_Soure_Code/app/libs/arm64-v8a/libhiai_ir_build.so ${work_dir}
db_cmd=$(cat <<-ENDM
        cd ${work_dir} ; \
        LD_LIBRARY_PATH=. ./benchmark_train \
        --epochs=${epoch_num} \
        --modelFile=${model_name}_train.ms \
        --inDataFile=${model_name}_input \
        --expectedDataFile=${model_name}_output \
        --exportFile="" \
        --timeProfiling=true \
        --layerCheckSum=false \
	      --enableFp16=${enableFp16} \
        --inferenceFile="${inference}" \
        --numThreads=${threads}
ENDM
   )
echo ${adb_cmd}
${adb} -s ${device_id} shell "${adb_cmd}"
}



while getopts 'v' opt; do
 case "${opt}" in  
  'v')
     debug=valgrind
     ;;
esac
done
shift $((OPTIND-1))


echo file=$1
file_fmt $1
cvparam=""
if [ "${fmt}" != "MS" ]; then
  model=${file}.ms
  cvparam="${param} ${weightParam}"
  ${base}/mindspore/lite/build/tools/converter/converter_lite --fmk=${fmt} ${cvparam} --modelFile=${file} --outputFile=${model}
  if [ "$?" != "0" ];  then
  echo "cannot convert ${file}"
  exit 1
  fi
fi
echo model_name=${model_name}
files=("${folder}/input_output/input/${model_name}.ms.bin*")
echo files=${files}
if [ -e ${files[0]} ]; then
  param="${param} --inDataFile=${folder}/input_output/input/${model_name}.ms.bin"
else
  param="${param} --inputShapes=1,1,1,100:1,64,64,3"
fi
${debug} mindspore/lite/build/tools/benchmark/benchmark --modelFile=${model} ${param} --loopCount=2 --warmUpLoopCount=0
