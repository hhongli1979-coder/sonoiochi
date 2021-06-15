base=`git rev-parse --show-toplevel`
file=$1
ext="${file##*.}"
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
 'ms')
 fmt=MS
 ;;
 ?)
 echo "file extension ${ext} not known"
 exit 1
 ;;
 esac

model=${file}
if [ "${fmt}" != "MS" ]; then
  ${base}/mindspore/lite/build/tools/converter/converter_lite --fmk=${fmt} --modelFile=${file} --outputFile=${file}.ms
  model=${file}.ms
fi
valgrind mindspore/lite/build/tools/benchmark/benchmark --modelFile=${model} --inputShapes=1,1,1,100:1,64,64,3 --loopCount=2 --warmUpLoopCount=0
