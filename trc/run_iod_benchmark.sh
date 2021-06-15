base=`git rev-parse --show-toplevel`

function file_fmt() {
 file=$1
 ext="${file##*.}"
 head="${file%.*}"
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
    weightParam="--weightFile=${head}.caffemodel"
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


file_fmt $1
model=${file}
param=""
if [ "${fmt}" != "MS" ]; then
  model=${file}.ms
  param="${param} ${weightParam}"
  ${base}/mindspore/lite/build/tools/converter/converter_lite --fmk=${fmt} ${param} --modelFile=${file} --outputFile=${model}
  if [ "$?" != "0" ];  then
  echo "cannot convert ${file}"
  exit 1
  fi
fi
valgrind mindspore/lite/build/tools/benchmark/benchmark --modelFile=${model} --inputShapes=1,1,1,100:1,64,64,3 --loopCount=2 --warmUpLoopCount=0
