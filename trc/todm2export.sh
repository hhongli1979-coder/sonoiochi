branch=`git branch --show-current`
git diff -u --binary upstream/master -- mindspore/lite > export.diff
git diff -u --binary upstream/master -- mindspore/core >> export.diff
git diff -u --binary upstream/master -- mindspore/ccsrc >> export.diff
git branch -D export
git checkout -b export upstream/master
git apply --binary export.diff
git add $(cat ${branch}.add | grep -v ${branch}.add)

