source="."
target=$1
echo "Script to take the new pandas code and apply to latest branch"

cp -r $source/mindspore/pandas $target/mindspore
cp -r $source/tests/ut/python/pandas $target/tests/ut/python
cp -r $source/mindspore/ccsrc/minddata/dataset/pandas $target/mindspore/ccsrc/minddata/dataset
cp -r $source/mindspore/ccsrc/minddata/dataset/api/python/bindings/pandas/ $target/mindspore/ccsrc/minddata/dataset/api/python/bindings
echo "apply additional patches manually to CMakeFiles that are in patches_pandas.txt"
