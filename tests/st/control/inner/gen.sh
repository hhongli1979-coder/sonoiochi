grep "INFER:" $1 | awk '{split($0,a,"INFER:"); print a[2],"\r\n" }'
