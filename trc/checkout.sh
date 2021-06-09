rm $( git checkout $1 2>&1 | grep -E '^\s'` )
git checkout $1
