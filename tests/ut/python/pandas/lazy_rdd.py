import mindspore.pandas as mpd
from mindspore.pandas.compiler.query_plan import Operator
import pandas as pd


def println():
    print('\n')


def read_csv_udf(name):
    df = pd.read_csv(name).values
    return df
def myreduce(r1, r2):
    ##jsut return first variable... this is fist lnie of file
    return r1

files = ['test.txt', 'test.txt', 'test.txt', 'test.txt', 'test.txt', 'test.txt']

mpd.config.mode = 'lazy'
mpd.config.runtime = 'notdist'

par1 = mpd.Parallel(files)
#print("par1", par1)
par2 = par1.flat_map(read_csv_udf)
#par_run = par2.run(debug=True)
#print("after run par_run ----------", par_run)
#print("after run ----------", par2)
pp = par2.reduce(myreduce)

#mpd.explain(pp)
f = mpd.debug(pp, pr_details=True, pr_stats=True)
#f = mpd.run(pp, debug=True)
#print(f)
print('df after reduce *******', f)
#par3 = mpd.run(par2)
#par3 = mpd.run(par2)
#mpd.explain_detail(par2)
#print("part3" , par3)

