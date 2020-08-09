git branch -d export
git pull upstream master
git diff -u --binary upstream/master > export.diff
git checkout -b export upstream/master
git apply --binary export.diff
git add mindspore/src
git add mindspore/test
# https://gitee.com/mindspore/mindspore/issues/I1PMAL
