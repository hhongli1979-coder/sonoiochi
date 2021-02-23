base=`git rev-parse --show-toplevel`
gdb --args ${base}/mindspore/lite/build/tools/converter/converter_lite --fmk=MINDIR --trainModel=true --modelFile=$1 --outputFile=$1
