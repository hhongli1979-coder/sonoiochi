rm -rf submit.zip
cd submit
zip -r ../submit.zip *.txt
cd ..
python script.py –g=gt.zip –s=submit.zip –o=./ -p={\"IOU_CONSTRAINT\":0.8}
