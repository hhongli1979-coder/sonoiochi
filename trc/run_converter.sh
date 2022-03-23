base=`git rev-parse --show-toplevel`
${base}/mindspore/lite/build/tools/converter/converter_lite --fmk=MINDIR --trainModel=true --NoFusion=true --modelFile=$1 --outputFile=$1
