import sys
import getopt

'''
1. entry new graph:  startwith 'subgraph @'
   graph name in graph line: '@' -> '('
2. entry new op: startwith: '  %'
   return value:  '%' -> '('
   op name :  '=' -> '('
   args:  op_name + '(' -> ')'. 
        (may change line). 
        split with ',',  tensor: '%' -> $, const: 'val:" ->$         
3. recent op args shape: startwith: '      :'
   splitwith '->' to input and output
   find each ']>', reverse find '[', then the shape is: '[' -> ']>'
'''
class Op(object):
    def __init__(self, name, output):
        self.name_ = name
        self.input_ = []
        self.in_shape_ = []
        self.output_ = output    
        self.out_shape_ = [None for i in range(0, len(output))]
    def set_input(self, input):
        self.input_ = input
        self.in_shape_ = [None for i in range(0, len(self.input_))]
    def set_in_shape(self, idx, shape):
        self.in_shape_[idx] = shape
    def set_out_shape(self, idx, shape):
        self.out_shape_[idx] = shape
    def __str__(self):
        def get_arg(i, names, shapes):
            arg = "%s%s" %(names[i], shapes[i]) if shapes[i] else names[i]
            if i + 1 < len(names):
                arg += ','
            return arg
        tokens = [self.name_.ljust(12), '(']
        for i in range(0, len(self.input_)):
            tokens.append(get_arg(i, self.input_, self.in_shape_))
        tokens.append(')')
        if self.output_:
            tokens.append('->')
        for i in range(0, len(self.output_)):
            tokens.append(get_arg(i, self.output_, self.out_shape_))            
        return ' '.join(tokens)
    def same_as(self, op):
        if self.name_ != op.name_ or len(self.in_shape_) != len(op.in_shape_) or len(self.out_shape_) != len(op.out_shape_):
            return False
        for i in range(0, len(self.in_shape_)):
            if self.in_shape_[i] != op.in_shape_[i]:
                return False
        for i in range(0, len(self.out_shape_)):
            if self.out_shape_[i] != op.out_shape_[i]:
                return False
        return True

class Graph(object):
    def __init__(self, name, args):
        self.name_ = name
        self.args_ = args
        self.op_ = []
    def __str__(self):
        lines = ['%s(%s) {' % (self.name_, ', '.join(self.args_))]
        for op in self.op_:
            lines.append('  ' + str(op))
        lines.append('}')
        return '\n'.join(lines)
    def same_as(self, graph):
        if len(self.args_) != len(graph.args_) or len(self.op_) != len(graph.op_):
            return False
        for i in range(0, len(self.op_)):
            if not self.op_[i].same_as(graph.op_[i]):
                return False
        return True

def convert_name(name):
    if name.startswith('%'):
        name = name[1:]
    if name[0].isdigit():
        name = 'T_' + name
    return name

def parse_args(arg_data):
    args = []
    s_args = arg_data.split(', ')   
    for s in s_args:
        if s.startswith('%'):
            args.append(convert_name(s))
        else:
            val_start = s.find('val:')
            if val_start > 0:
                val_end = s.find(')', val_start+4)
                if val_end > 0:
                    args.append(s[val_start+4 : val_end])
                else:
                    args.append(s[val_start+4 : ])
    return args

def parse_shapes(data):
    shapes = []
    end = data.find(']>')
    while end > 0:
        start = data[:end].rfind('[')
        if start > 0:
            shapes.append(data[start:end+1])
        end = data.find(']>', end+2)
    return shapes

import pdb
def parse_graphs(fin):
    all_graph = []
    graph = None
    unfinish_op_input = None
    line_num = 0
    for line in fin:
        line_num += 1
        if line.startswith('subgraph @'):
            if graph:
                all_graph.append(graph)
                graph = None
            name_start = 10 # len('subgraph @')
            name_end = line.find('(')
            arg_end = line.find(')', name_end+1)
            if name_end < 0 or arg_end < 0:
                print("%d : invalid graph!" % (line_num))
                continue             
            name = line[name_start : name_end]
            args_ = line[name_end + 1 : arg_end].split(', ')
            args = []
            for a in args_:
                aa = a.strip()
                if aa :
                    args.append(convert_name(aa))
            graph = Graph(name, args)
        elif line.startswith('  %'):
            #pdb.set_trace()
            out_end = line.find('(')
            name_start = line.find('= ', out_end+1)
            arg_start = line.find('(', name_start+2)
            arg_end = line.find(')', arg_start+1)
            if out_end < 0 or name_start < 0 or arg_start < 0:
                print("%d : invalid op!" % (line_num))
                continue                
            op = Op(line[name_start+2 : arg_start], [convert_name(line[2:out_end]),])
            args = parse_args(line[arg_start+1 : arg_end])
            if arg_end < 0:
                unfinish_op_input = args
            else:
                op.set_input(args)
            graph.op_.append(op)
        elif unfinish_op_input != None:
            #pdb.set_trace()
            arg_end = line.find(')')
            args = parse_args(line[:arg_end])
            graph.op_[-1].set_input(unfinish_op_input + args)
            unfinish_op_input = None
        elif line.startswith('      : '):
            sep_in_out = line.find(' -> ')
            if sep_in_out < 0:
                continue 
            op = graph.op_[-1]
            in_shapes = parse_shapes(line[:sep_in_out])
            out_shapes = parse_shapes(line[sep_in_out:])
            if len(in_shapes) == len(op.input_) and len(out_shapes) == len(op.output_):
                for i in range(0, len(in_shapes)):
                    op.set_in_shape(i, in_shapes[i])
                for i in range(0, len(out_shapes)):
                    op.set_out_shape(i, out_shapes[i])
        elif line.startswith('  return('):
            arg_end = line.find(")")
            args = parse_args(line[9:arg_end])
            op = Op("return", [])
            op.set_input(args)
            graph.op_.append(op)
    if graph:
        all_graph.append(graph)
    return all_graph

def clean_ir(fin, out_path, opt):
    graphs = parse_graphs(fin)
    if len(graphs) == 0:
        return
    if opt.get("merge", False):
        rm_sub_graph = []
        for op in graphs[0].op_:
            if op.name_.startswith("call @"):
                #pdb.set_trace()
                sub_graph = None
                for g in graphs[1:]:
                    if g.name_ == op.name_[6:]:
                        sub_graph = g 
                        break
                assert(sub_graph)
                for g in graphs[1:]:
                    if g  == sub_graph:
                        break
                    if g.same_as(sub_graph):
                        rm_sub_graph.append(sub_graph)
                        op.name_ = "call @" + g.name_;
                        break
        for s in rm_sub_graph:
            graphs.remove(s)
    if opt.get('rename', False):
        graph_names = {}
        name_id = {}
        def get_subgraph_name(g):
            if graph_names.get(g, None) != None:
                return graph_names[g]
            names = []
            for op in g.op_:
                if op.name_ not in ('return', 'make_tuple', 'tuple_getitem'):
                    names.append(op.name_)
            name = ''.join(names)
            if name_id.get(name, None) != None:
                name_id[name] += 1
                name = '%s_%d' % (name, name_id[name])
            else:
                name_id[name] = 0
            graph_names[g] = name
            return name
        rename_sub_graph = {}
        for op in graphs[0].op_:
            if op.name_.startswith("call @"):
                sub_graph = None
                for g in graphs[1:]:
                    if g.name_ == op.name_[6:]:
                        sub_graph = g 
                        break
                assert(sub_graph)
                name = get_subgraph_name(sub_graph)
                op.name_ = "call @" + name
                rename_sub_graph[sub_graph] = name
        for g in rename_sub_graph:
            g.name_ = rename_sub_graph[g]
    if opt.get('profile', False):
        op_stat = {}  # {op : [is_composite, num]}
        def inc_op_call(name, is_composite):
            if op_stat.get(name) == None:
                composite = "C" if is_composite else 'B'
                op_stat[name] = [composite, 1]
            else:
                op_stat[name][1] += 1
        for op in graphs[0].op_:
            if op.name_.startswith("call @"):
                name = op.name_[6:]
                sep = name.rfind('_')
                if sep != -1:
                    name = name[:sep]
                inc_op_call(name, True)
            elif op.name_ not in ('return', 'make_tuple', 'tuple_getitem', 'depend'):
                inc_op_call(op.name_, False)
        op_sort = sorted(op_stat.items(), key = lambda kv:(kv[1][1], kv[1][0], kv[0]), reverse=True)
        print('CallNum  Composite  OP')
        print('=======================')
        for op, stat in op_sort:
            print("%d\t%s\t%s" % (stat[1], stat[0], op))
    with open(out_path, 'w') as fout:
        for g in graphs:
            fout.write(str(g))
            fout.write('\n')

def print_usage():
    print("Usage: ir_prof.py [OPTION] <IR_FILE>")
    print("Options:")
    print("  -m\t\tMerge same subgraph")
    print("  -r\t\tRename subgraph file name to readable")
    print("  -p\t\tProfile op frequency")
    print("  -o <file>\tSpecify output file path name")
    print("  -h\t\tPrint this help info")
    print("Report bugs to xiong.gao@huawei.com")

if __name__ == '__main__':
    opts,args = getopt.getopt(sys.argv[1:],'hmro:p')
    if len(args) != 1:
        print_usage()
        exit(0)
    in_file = args[0]
    out_file = in_file[:in_file.rfind('.')] + '.txt'
    opt = {}
    for name, val in opts:
        if name == '-h':
            print_usage()
            exit(0)
        elif name == '-m':
            opt['merge'] = True
        elif name == '-r':
            opt['rename'] = True
        elif name == '-o':
            out_file = val
        elif name == '-p':
            opt['profile'] = True
    with open(in_file, 'r') as fin:
        clean_ir(fin, out_file, opt)
