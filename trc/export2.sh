branch=`git branch --show-current`
git diff -u --binary upstream/master -- mindspore/lite > export.diff
git diff -u --binary upstream/master -- mindspore/core >> export.diff
git diff -u --binary upstream/master -- mindspore/ccsrc >> export.diff
git diff -u --binary upstream/master -- include/api >> export.diff
if [ "$1" != "" ]; then
 name=$1
else
 name=$USER
fi
git branch -D export_${name}
git checkout -b export_${name} upstream/master
git apply --binary export.diff
git add $(cat ${branch}.add) 
git commit -a
