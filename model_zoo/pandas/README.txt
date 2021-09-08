Tests:
python dataframe.py - simple test which compares our solution with pandas for accuracy

Performance test:
sh  createbig.sh -- create several large csv files
                 -- it will create 100 csvfiles named big*.csv.  It will also create one large all.csv that has all rows from the big*.csv files

original pandas: time python dataframe_big_pandas.py -- this executes mean opteration on all.csv using pandas
mindspore with DE paralellism: time python dataframe_big.py -- this executes mean opteration on big*.csv files using pandas
mindspore with Ray parallelism: coming
