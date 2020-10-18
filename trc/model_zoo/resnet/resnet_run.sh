MODEL="resnet"
CONVERTER="../../../mindspore/lite/build/tools/converter/converter_lite"
if [ ! -f "$CONVERTER" ]; then
    echo "$CONVERTER does not exist."
fi

PWD=`pwd`
echo $PWD/$MODEL"_export.py"

echo "============Exporting=========="
docker run -it --user $(id -u):$(id -g) -w $PWD --runtime=nvidia -v /home/$USER:/home/$USER -v /opt/share:/opt/share --privileged=true mindspore_dev:5 python $MODEL"_export.py"

echo "============Converting========="
$CONVERTER --fmk=MINDIR --trainModel=true --modelFile=$MODEL"_tod.pb" --outputFile=$MODEL"_tod"
