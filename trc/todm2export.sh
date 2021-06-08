<<<<<<< HEAD
=======
branch=`git branch --show-current`
>>>>>>> float16
git diff -u --binary upstream/master -- mindspore/lite > export.diff
git diff -u --binary upstream/master -- mindspore/core >> export.diff
git diff -u --binary upstream/master -- mindspore/ccsrc >> export.diff
git branch -D export
git checkout -b export upstream/master
git apply --binary export.diff
<<<<<<< HEAD
git add $(cat tod_m.add | grep -v tod_m.add)
=======
git add $(cat ${branch}.add | grep -v ${branch}.add)
>>>>>>> float16

