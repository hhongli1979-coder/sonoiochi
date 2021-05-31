echo "digraph G{\r\n "
echo "  compound=true
	margin=\"0,0\"
	ranksep = .75
	nodesep = 1
	pad = .5
	rankdir = LR
	node [shape=record, charset = \"UTF-8\" fontname=\"Microsoft YaHei\", fontsize=14]
	edge [ charset = \"UTF-8\" fontname=\"Microsoft YaHei\", fontsize=11]
     "
grep "graph_: " $1 | awk '{split($0,a,"graph_: "); print a[2],"\r\n" }'| sed 's/()//g'| sed 's/\./_/g'|sed 's/:/_/g'|sed 's/basegraph_//g'|sed 's/PartialAppEvaluator_//g'|sed 's/main_/m_/g'
echo "}\r\n"
