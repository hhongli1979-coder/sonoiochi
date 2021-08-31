rm temp.csv
rm temp2.csv
rm big1.csv
rm big2.csv
rm big1a.csv
rm big2a.csv
for i in 1 2 3 4 5 6 7 8 9 10
do
	cat test.csv >> temp.csv
	cat test2.csv >> temp2.csv
done
cp temp.csv big1.csv
cp temp2.csv big2.csv
for i in 1 2 3 4 5 6 7 8 9 10  
do
	cat big1.csv >> big1a.csv
	cat big2.csv >> big2a.csv
	cat big1a.csv >> big1.csv
	cat big2a.csv >> big2.csv
done
for i in 1 2 3 4 5 6 7 8 9 10
do

	for j in 1 2 3 4 5
	do
	cp big1.csv big1-$i-$j.csv
	cp big2.csv big2-$i-$j.csv
	cat big1.csv >> all.csv
	cat big2.csv >> all.csv
done
done
rm big1.csv
rm big2.csv
rm big1a.csv
rm big2a.csv
rm temp.csv
rm temp2.csv

