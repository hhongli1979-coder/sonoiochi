#include <algorithm>

#include "graph_build.h"
#include "special_func_infer.h"
#include "pipeline/jit/graph_jit/common.h"
#include "pipeline/jit/graph_jit/graph_capture/loop_unrolling.h"

namespace mindspore {
namespace jit {
namespace graph {

const char *GraphBuilder::ID___self__ = "__self__";
const char *GraphBuilder::ID___globals__ = "__globals__";
const char *GraphBuilder::ID___call__ = "__call__";
const char *GraphBuilder::ID_construct = "construct";

static const int infer_primitive_create = 1;
static const int infer_primitive_object = 2;
static const int infer_primitive_func = 4;
static int infer_func_count = 0;

ValueNode *GraphBuilder::NewValueNode(AObject *o, int op, int arg, std::vector<ValueNode *> p) {
  ValueNode *v;
  if (Utils::IsCallOp(op)) {
    v = graph_->allocator().NewNode<CallNode>(op, arg, p);
  } else {
    v = graph_->allocator().NewNode<ValueNode>(o, op, arg, p);
  }
  v->setGraph(this->graph_);
  return v;
}

ValueNode *GraphBuilder::NewValueNode(AObject *o, const Instr &i, std::vector<ValueNode *> p) {
  ValueNode *v = NewValueNode(o, i.op(), i.arg(), p);
  v->setName(i.name().c_str());
  v->setLineNo(i.line());
  v->set_bci(i.bci());
  if (i.op() == LOAD_CONST) {
    AObject *o = AObject::Convert(i.cnst());
    MS_EXCEPTION_IF_CHECK_FAIL(o, "check AObject::Convert");
    v->setVobj(o);
  }
  if (o && o->GetType() == AObject::kTypeTensor) {
    current_block_->SetTrackResult(Block::kTrackHasTensor);
  }
  current_block_->AddNode(v);
  MS_ASSERT(!this->graph_->getInstrs()[i.bci()]);
  this->graph_->setInstr(i.bci(), v);
  return v;
}

InstrNode *GraphBuilder::NewInstrNode(int op, int arg) {
  InstrNode *v = graph_->allocator().NewNode<InstrNode>(op, arg);
  v->setGraph(this->graph_);
  return v;
};

Graph *GraphBuilder::NewGraph(PyCodeObject *co, PyObject *globals) {
  std::vector<Graph *> &graphs = (root_ != nullptr) ? root_->graph_pool_ : this->graph_pool_;
  if ((root_ == nullptr || root_ == this) && graph_ == nullptr) {
    MS_ASSERT(co != nullptr);
    JitCompileResults *jcr = getJitCompileResults((PyObject *)co, false);
    GraphJitConfig &conf = *jcr->conf;
    graphs.push_back(new Graph(co, globals, conf));

    if (conf.getBoolConfig(GraphJitConfig::kEnableGuard)) {
      // Create guard and opt target
      OptOptionPtr opt = OptOption::CreateOptionByPoint(jcr);
      OptCodePtr oc = jcr->codehub->AddOptTarget(opt);
      if (oc == nullptr) {
        MS_LOG(ERROR) << "Fail to add optimized code!" << std::endl;
      }
      graphs.back()->SetGuard(oc);
    }
  } else {
    graphs.push_back(new Graph(co, globals, root_->getGraph()->Config()));
    graphs.back()->SetGuard(root_->getGraph()->GetGuard());
  }
  return graphs.back();
}

void GraphBuilder::DoReturn(ValueNode *r) {
  if (frame_.GetCondition() == nullptr) {
    graph_->setRetVal(r);
    return;
  }
  graph_->setRetVal(merge(graph_->getRetVal(), r, current_block_));
}

void GraphBuilder::CreateAndSetConditionNode(ValueNode *cond) { frame_.SetCondition(cond); }

ValueNode *GraphBuilder::merge(ValueNode *a, ValueNode *b, Block *tar_block) {
  if (a == b || b == nullptr) {
    return a;
  }
  if (a == nullptr) {
    return b;
  }
  AObject *t1 = a->getVobj();
  AObject *t2 = b->getVobj();

  AObject *vobj = nullptr;
  if (t1 != nullptr && t2 != nullptr && t1->GetType() == t2->GetType()) {
    vobj = t1;
  }
  MergeNode *merged = nullptr;
  if (a->getType() == ValueNode::Merged && b->getType() == ValueNode::Merged) {
    merged = (MergeNode *)a;
    merged->Merge((MergeNode *)b);
    merged->setVobj(vobj);
    return merged;
  }
  if (a->getType() == ValueNode::Merged) {
    merged = (MergeNode *)a;
    merged->AddInput(b);
    merged->setVobj(vobj);
    return merged;
  }
  if (b->getType() == ValueNode::Merged) {
    merged = (MergeNode *)b;
    merged->AddInput(a);
    merged->setVobj(vobj);
    return merged;
  }
  merged = graph_->allocator().NewNode<MergeNode>();
  merged->SetBlock(tar_block);
  merged->AddInput(a);
  merged->AddInput(b);
  merged->setVobj(vobj);
  return merged;
}

void GraphBuilder::mergeFrameState(Block *tar_block) {
  int target_bci = tar_block->begin_ci();
  if (!graph_->FindFrame(target_bci)) {
    graph_->SetFrame(target_bci, frame_);
    return;
  }
  FrameStates tar = graph_->GetFrame(target_bci);
  for (int i = tar.GetLocals().size() - 1; i >= 0; --i) {
    ValueNode *n = merge(frame_.Local(i), tar.Local(i), tar_block);
    tar.SetLocal(i, n);
  }
  for (int i = tar.GetClosures().size() - 1; i >= 0; --i) {
    ValueNode *n = merge(frame_.Closure(i)->getValue(), tar.Closure(i)->getValue(), tar_block);
    tar.Closure(i)->setValue(n);
  }
  int sp = std::min(frame_.GetStacks().size(), tar.GetStacks().size());
  for (int i = 0; i < sp; ++i) {
    ValueNode *n = merge(frame_.Peek(i), tar.Peek(i), tar_block);
    tar.Peek(i) = n;
  }
  graph_->SetFrame(target_bci, tar);
}

bool GraphBuilder::PruneBranch(const Instr &instr) {
  int opcode = instr.op();
  int oparg = instr.arg();
  const auto &conf = root_->graph_->Config();
  if (opcode == JUMP_IF_FALSE_OR_POP || opcode == JUMP_IF_TRUE_OR_POP) {
    MS_LOG(DEBUG) << "not implement prune JUMP_IF_FALSE_OR_POP, JUMP_IF_TRUE_OR_POP";
    return false;
  }
  ValueNode *cond = frame_.GetCondition();
  int limit_prune = conf.getIntConfig(GraphJitConfig::kMaxPruneCase);

  if ((limit_prune < 0 || limit_prune > graph_->GetPruneBranchCount()) && graph_->GuardValueNode(cond)) {
    graph_->SetPruneBranchCount(graph_->GetPruneBranchCount() + 1);
    int ret = PyObject_IsTrue(cond->getVobj()->GetPyObject().ptr());
    if (ret == 0 || ret == 1) {
      bool fall_through = (ret == 1 && opcode == POP_JUMP_IF_FALSE) || (ret == 0 && opcode == POP_JUMP_IF_TRUE);
      graph_->setInstr(cur_bci_, NewInstrNode(POP_TOP, 0));
      // set next block
      Block *target_block = fall_through ? current_block_->GetFallBB() : current_block_->GetJumpBB();
      Block *prune_bb = fall_through ? current_block_->GetJumpBB() : current_block_->GetFallBB();
      // avoid being remove again after loop unrolling
      if (prune_bb != nullptr) {
        current_block_->RemoveEdge(prune_bb);
      }
      ResetBci(target_block->begin_ci() - 1);
      // set frame
      MS_ASSERT(!graph_->FindFrame(target_block->begin_ci()));
      graph_->SetFrame(target_block->begin_ci(), frame_);
      if (conf.getBoolConfig(GraphJitConfig::kPrintGuard)) {
        GRAGH_JIT_LOG_F("Prune bytecode %d args %d in %s branche!\n", opcode, oparg, fall_through ? "if" : "else");
      } else {
        MS_LOG(DEBUG) << "Prune bytecode " << opcode << " args " << oparg << " in " << (fall_through ? "if" : "else")
                      << " branche!";
      }
      return true;
    }
  }
  PyErr_Clear();
  if (conf.getBoolConfig(GraphJitConfig::kPrintGuard)) {
    GRAGH_JIT_LOG_F("Fail to prune bytecode %d args %d!\n", opcode, oparg);
  } else {
    MS_LOG(DEBUG) << "Fail to prune bytecode " << opcode << " args " << oparg << "!\n";
  }
  return false;
}

static std::vector<AObject *> ColloctObjects(const std::vector<ValueNode *> &nodes) {
  std::vector<AObject *> res;
  for (auto i : nodes) {
    res.push_back(i->getVobj());
  }
  return res;
}

static void GenUnpackValue(std::function<void(int, int)> genitem, int cnt, int cnt_after, Py_ssize_t size) {
  if (cnt_after != -1) {
    const int end_pos = size - cnt_after;
    for (int i = size; i > end_pos; --i) {
      genitem(i - 1, -1);
    }
    genitem(cnt, end_pos);
  }
  for (; cnt > 0; --cnt) {
    genitem(cnt - 1, -1);
  }
}

void GraphBuilder::GenIndexItemGeneral(ValueNode *iterable, int i, int end_pos) {
  AObject *seq = iterable->getVobj();
  if (end_pos == -1) {
    AObject *index = AObject::Convert(py::int_(i));
    AObject *item = seq->GetItem(index);
    ValueNode *index_node = this->NewValueNode(index, LOAD_CONST, -1, {});
    ValueNode *item_node = this->NewValueNode(item, BINARY_SUBSCR, 0, {iterable, index_node});
    this->current_block_->AddNode(item_node);
    item_node->set_bci(this->cur_bci_);
    this->push(item_node);
    return;
  }
  MS_EXCEPTION_IF_CHECK_FAIL(end_pos >= i, "check UNPACK_EX oparg");
  std::vector<ValueNode *> p;
  for (int k = i; k < end_pos; ++k) {
    AObject *index = AObject::Convert(py::int_(k));
    AObject *item = seq->GetItem(index);
    ValueNode *index_node = this->NewValueNode(index, LOAD_CONST, -1, {});
    ValueNode *item_node = this->NewValueNode(item, BINARY_SUBSCR, 0, {iterable, index_node});
    this->current_block_->AddNode(item_node);
    item_node->set_bci(this->cur_bci_);
    p.push_back(item_node);
  }
  AObject *vo = AObject::BuildOperations(ColloctObjects(p), BUILD_LIST);
  ValueNode *node = this->NewValueNode(vo, BUILD_LIST, end_pos - i, p);
  this->current_block_->AddNode(node);
  this->push(node);
}

bool GraphBuilder::DoUnpack(ValueNode *iterable, int cnt, int cnt_after) {
  int op = iterable->getOpcode();
  Py_ssize_t totalargs = cnt + cnt_after + 1;
  Py_ssize_t size;
  if (op == BUILD_LIST || op == BUILD_TUPLE) {
    size = iterable->getInputs().size();
    if ((cnt_after == -1 && cnt != size) || totalargs > size + 1) {
      return false;
    }
    auto genitem = [this, &iterable](int i, int j) {
      if (j == -1) {
        this->push(iterable->input(i));
      } else {
        MS_EXCEPTION_IF_CHECK_FAIL(j >= i, "check UNPACK_EX oparg");
        auto in_iter = iterable->getInputs().begin();
        std::vector<ValueNode *> p(in_iter + i, in_iter + j);
        AObject *vo = AObject::BuildOperations(ColloctObjects(p), BUILD_LIST);
        ValueNode *node = this->NewValueNode(vo, BUILD_LIST, j - i, p);
        this->current_block_->AddNode(node);
        this->push(node);
      }
    };
    GenUnpackValue(genitem, cnt, cnt_after, size);
    return true;
  }

  AObject *seq = iterable->getVobj();
  PyObject *o = (seq == nullptr) ? nullptr : seq->GetPyObject().ptr();
  size = (o == nullptr) ? -1 : PyObject_Size(o);
  if (size == -1 || (cnt_after == -1 && cnt != size) || totalargs > size + 1) {
    PyErr_Clear();
    return false;
  }

  switch ((seq == nullptr) ? AObject::kTypeUnknown : seq->GetType()) {
    case AObject::kTypeString:
    case AObject::kTypeTuple:
    case AObject::kTypeList:
    case AObject::kTypeNNCellList:
    case AObject::kTypeTensor: {
      auto genitem = [this, iterable](int i, int j) { this->GenIndexItemGeneral(iterable, i, j); };
      GenUnpackValue(genitem, cnt, cnt_after, size);
      return true;
    }
    case AObject::kTypeDict:
      // TODO: unpack keys
    default:
      break;
  }
  return false;
}

bool GraphBuilder::bytecode_do(const Instr &instr) {
  int opcode = instr.op();
  int oparg = instr.arg();
  int tmparg = oparg;
  switch (opcode) {
    case FOR_ITER: {
      ValueNode *iter = pop();
      ValueNode *element = NewValueNode(AObject::Convert(nullptr), instr, {iter});
      CreateAndSetConditionNode(iter);
      push(iter);
      push(element);
      frame_.SetConditionIsTrue(true);
      mergeFrameState(current_block_->GetFallBB());
      pop();
      pop();
      frame_.SetConditionIsTrue(false);
      mergeFrameState(current_block_->GetJumpBB());
      break;
    }
    case JUMP_IF_FALSE_OR_POP: /* fall-through */
    case JUMP_IF_TRUE_OR_POP: {
      CreateAndSetConditionNode(seek(0));
      frame_.SetConditionIsTrue(opcode == JUMP_IF_TRUE_OR_POP);
      mergeFrameState(current_block_->GetJumpBB());
      pop();
      frame_.SetConditionIsTrue(opcode != JUMP_IF_TRUE_OR_POP);
      mergeFrameState(current_block_->GetFallBB());
      break;
    }
    case POP_JUMP_IF_FALSE: /* fall-through */
    case POP_JUMP_IF_TRUE: {
      CreateAndSetConditionNode(pop());
      if (root_->graph_->Config().getBoolConfig(GraphJitConfig::kPruneCase) && !current_block_->is_loop_head()) {
        return PruneBranch(instr);
      }
      frame_.SetConditionIsTrue(opcode == POP_JUMP_IF_TRUE);
      mergeFrameState(current_block_->GetJumpBB());
      frame_.SetConditionIsTrue(opcode != POP_JUMP_IF_TRUE);
      mergeFrameState(current_block_->GetFallBB());
      break;
    }
    case JUMP_ABSOLUTE: /* fall-through */
    case JUMP_FORWARD: {
      if (root_->graph_->Config().getBoolConfig(GraphJitConfig::kPruneCase)) {
        MS_ASSERT(!graph_->FindFrame(current_block_->GetJumpBB()->begin_ci()));
        ResetBci(current_block_->GetJumpBB()->begin_ci() - 1);
      }
      mergeFrameState(current_block_->GetJumpBB());
      break;
    }
    case CALL_FUNCTION_EX:      /* fall-through */
      tmparg = (tmparg & 0x01); /* fall-through */
    case CALL_FUNCTION_KW:      /* fall-through */
      tmparg += 1;
    case CALL_FUNCTION: {
      std::vector<ValueNode *> p(frame_.GetStacks().end() - tmparg - 1, frame_.GetStacks().end());
      popn(tmparg + 1);
      push(NewValueNode(nullptr, instr, p));
      break;
    }
    case CALL_METHOD: {
      // NOTE: LOAD_METHOD is alreay rewrite to LOAD_ATTR
      std::vector<ValueNode *> p(frame_.GetStacks().end() - oparg - 1, frame_.GetStacks().end());
      popn(oparg + 1);
      push(NewValueNode(nullptr, instr, p));
      seek(0)->setOpcode(CALL_FUNCTION);
      break;
    }
    case NOP: /* fall-through */
    case EXTENDED_ARG:
      break;
    case RETURN_VALUE:
      if (root_->graph_->Config().getBoolConfig(GraphJitConfig::kPruneCase)) {
        ResetBci(graph_->GetCFG()->instr_pool().size() - 1);
      }
      DoReturn(pop());
      break;
    case LOAD_FAST:
      push(getLocal(oparg));
      break;
    case STORE_FAST:
      setLocal(oparg, pop());
      break;
    case LOAD_CLOSURE:
      push(frame_.Closure(oparg));
      break;
    case LOAD_DEREF: {
      ValueNode *n = loadDeref(oparg);
      if (n != nullptr) {
        push(n);
        break;
      }
      AObject *o = nullptr;
      if (frame_.Closure(oparg)->getVobj()->GetPyObject().ptr()) {
        PyObject *obj = PyCell_GET(frame_.Closure(oparg)->getVobj()->GetPyObject().ptr());
        o = AObject::Convert(obj);
      }
      n = NewValueNode(o, instr, {});
      storeDeref(oparg, n);
      push(n);
      frame_.Closure(oparg)->addCellOper(n);
      break;
    }
    case STORE_DEREF: {
      auto v = pop();
      storeDeref(oparg, v);
      ValueNode *n = NewValueNode(nullptr, instr, {v});
      frame_.Closure(oparg)->addCellOper(n);
      break;
    }
    case DELETE_DEREF: {
      storeDeref(oparg, &ValueNode::UnboundLocal);
      ValueNode *n = NewValueNode(nullptr, instr, {});
      frame_.Closure(oparg)->addCellOper(n);
      break;
    }
    case LOAD_GLOBAL: {
      auto co = graph_->getCodeObj();
      PyObject *key = PyTuple_GET_ITEM(co->co_names, oparg);
      // NOTE: will run __get__, __hash__ function
      PyObject *obj = PyObject_GetItem(graph_->getGlobals().ptr(), key);
      if (obj == nullptr) {
        PyErr_Clear();
        obj = PyObject_GetItem(PyEval_GetBuiltins(), key);
        if (obj == nullptr) {
          PyErr_Clear();
        }
      }
      py::object pyobj = py::reinterpret_steal<py::object>(obj);
      auto n = NewValueNode(AObject::Convert(pyobj), instr, {});
      n->setName(PyUnicode_AsUTF8(key));
      push(n);
      break;
    }
    case LOAD_CONST: {
      auto n = NewValueNode(nullptr, instr, {});
      push(n);
      break;
    }
    case LOAD_METHOD: /* fall-through */
    case LOAD_ATTR: {
      auto o = pop();
      auto n = NewValueNode(nullptr, instr, {o});
      n->setOpcode(LOAD_ATTR);
      push(n);
      n->setVobj(o->get_attr(n->getName()));
      break;
    }
    case POP_TOP:
      pop();
      break;
    case ROT_TWO:
      tmparg = 1;
      /* fall-through */
    case ROT_THREE:
      tmparg = tmparg ? tmparg : 2;
      /* fall-through */
    case ROT_FOUR: {
      tmparg = tmparg ? tmparg : 3;
      frame_.Rot(tmparg);
      break;
    }
    case DUP_TOP_TWO:
      push(seek(1));
      push(seek(1));
      break;
    case DUP_TOP:
      push(seek(0));
      break;
    case LIST_TO_TUPLE: {
      auto tuple = pop();
      AObject *vo = tuple->getVobj();
      if (vo && vo->GetPtrRealType() == AObject::kTypeList) {
        vo = static_cast<AbstractList *>(vo)->ListToTuple();
      } else {
        vo = AObject::Convert(nullptr);
      }
      auto list = NewValueNode(vo, instr, {tuple});
      push(list);
      break;
    }
    case GET_ITER: {
      auto obj = pop();
      auto o = obj->getVobj();
      auto iter = NewValueNode(o ? o->GetIter() : AObject::Convert(nullptr), instr, {obj});
      push(iter);
      break;
    }
    case MAKE_FUNCTION: {
      // int cnt = __builtin_popcount(oparg & 0xf) + 2;
      int cnt = !!(oparg & 0x08) + !!(oparg & 0x04) + !!(oparg & 0x02) + !!(oparg & 0x01) + 2;
      std::vector<ValueNode *> p(frame_.GetStacks().end() - cnt, frame_.GetStacks().end());
      popn(cnt);
      AObject *f = AObject::MakeFunction(ColloctObjects(p), graph_->getGlobals(), oparg);
      ValueNode *func = NewValueNode(f, instr, p);
      push(func);
      break;
    }
    case UNARY_POSITIVE: /* fall-through */
    case UNARY_NEGATIVE: /* fall-through */
    case UNARY_INVERT:   /* fall-through */
    case UNARY_NOT: {
      auto o = pop();
      auto t = o->getVobj();
      auto r = NewValueNode(t ? t->Unary(opcode) : AObject::Convert(nullptr), instr, {o});
      push(r);
      break;
    }
    case BINARY_MATRIX_MULTIPLY:  /* fall-through */
    case INPLACE_MATRIX_MULTIPLY: /* fall-through */
    case BINARY_POWER:            /* fall-through */
    case INPLACE_POWER:           /* fall-through */
    case BINARY_MULTIPLY:         /* fall-through */
    case INPLACE_MULTIPLY:        /* fall-through */
    case BINARY_MODULO:           /* fall-through */
    case INPLACE_MODULO:          /* fall-through */
    case BINARY_ADD:              /* fall-through */
    case INPLACE_ADD:             /* fall-through */
    case BINARY_SUBTRACT:         /* fall-through */
    case INPLACE_SUBTRACT:        /* fall-through */
    case BINARY_FLOOR_DIVIDE:     /* fall-through */
    case INPLACE_FLOOR_DIVIDE:    /* fall-through */
    case BINARY_TRUE_DIVIDE:      /* fall-through */
    case INPLACE_TRUE_DIVIDE:     /* fall-through */
    case BINARY_LSHIFT:           /* fall-through */
    case INPLACE_LSHIFT:          /* fall-through */
    case BINARY_RSHIFT:           /* fall-through */
    case INPLACE_RSHIFT:          /* fall-through */
    case BINARY_AND:              /* fall-through */
    case INPLACE_AND:             /* fall-through */
    case BINARY_XOR:              /* fall-through */
    case INPLACE_XOR:             /* fall-through */
    case BINARY_OR:               /* fall-through */
    case INPLACE_OR:              /* fall-through */
    case CONTAINS_OP:             /* fall-through */
    case IS_OP: {
      auto r = pop();
      auto l = pop();
      auto o = l->getVobj() ? l->getVobj()->Binary(r->getVobj(), opcode) : AObject::Convert(nullptr);
      if ((opcode == CONTAINS_OP || opcode == IS_OP) && o && o->GetPyObject().ptr()) {
        bool res = (o->GetPyObject().ptr() == Py_True) ^ oparg;
        o = AObject::Convert(py::bool_(res));
      }
      auto v = NewValueNode(o, instr, {l, r});
      push(v);
      break;
    }
    case COMPARE_OP: {
      auto r = pop();
      auto l = pop();
      AObject *o = AObject::MakeAObject(AObject::kTypeBool);
      PyObject *left = l->getVobj() ? l->getVobj()->GetPyObject().ptr() : nullptr;
      PyObject *right = r->getVobj() ? r->getVobj()->GetPyObject().ptr() : nullptr;
      if (left && right) {
        o = AObject::Convert(PyObject_RichCompare(left, right, oparg));
        PyErr_Clear();
      }
      auto v = NewValueNode(o, instr, {l, r});
      push(v);
      break;
    }
    case BINARY_SUBSCR: {
      auto r = pop();
      auto l = pop();
      auto v = NewValueNode(l->binary_subscr(r), instr, {l, r});
      push(v);
      break;
    }
    case BUILD_CONST_KEY_MAP: /* fall-through */
    case BUILD_MAP:           /* fall-through */
    case BUILD_SLICE:         /* fall-through */
    case BUILD_STRING:        /* fall-through */
    case BUILD_SET:           /* fall-through */
    case BUILD_LIST:          /* fall-through */
    case BUILD_TUPLE: {
      tmparg += opcode == BUILD_CONST_KEY_MAP;
      tmparg += opcode == BUILD_MAP ? tmparg : 0;
      std::vector<ValueNode *> p(frame_.GetStacks().end() - tmparg, frame_.GetStacks().end());
      AObject *vo = AObject::BuildOperations(ColloctObjects(p), opcode);
      popn(tmparg);
      auto v = NewValueNode(vo, instr, p);
      push(v);
      break;
    }
    case DICT_MERGE:  /* fall-through */
    case DICT_UPDATE: /* fall-through */
    case LIST_EXTEND: /* fall-through */
    case LIST_APPEND: /* fall-through */
    case SET_UPDATE:  /* fall-through */
    case SET_ADD: {
      auto &container = seek(oparg);
      // TODO: flat container.inputs
      AObject *vo = AObject::MergeOperations(container->getVobj(), {seek(0)->getVobj()}, opcode);
      container = NewValueNode(vo, instr, {container, pop()});
      break;
    }
    case MAP_ADD: {
      auto &container = seek(oparg);
      auto v = pop();
      auto k = pop();
      // TODO: flat container.inputs
      AObject *vo = AObject::MergeOperations(container->getVobj(), {k->getVobj(), v->getVobj()}, opcode);
      container = NewValueNode(vo, instr, {container, k, v});
      break;
    }
    case STORE_SUBSCR: {
      auto k = pop();
      auto m = pop();
      auto v = pop();
      m->store_subscr(k, v);
      NewValueNode(nullptr, instr, {v, m, k});
      current_block_->SetTrackResult(Block::kHasAttrSideEffect);
      break;
    }
    case STORE_ATTR: {
      auto o = pop();
      auto v = pop();
      o->store_attr(instr.name().c_str(), v);
      NewValueNode(nullptr, instr, {v, o});
      current_block_->SetTrackResult(Block::kHasAttrSideEffect);
      break;
    }
    case DELETE_ATTR: {
      auto o = pop();
      o->del_attr(instr.name().c_str());
      NewValueNode(nullptr, instr, {o});
      current_block_->SetTrackResult(Block::kHasAttrSideEffect);
      break;
    }
    case DELETE_SUBSCR: {
      auto sub = pop();  // sub
      auto obj = pop();  // obj
      obj->del_subscr(sub);
      NewValueNode(nullptr, instr, {obj, sub});
      current_block_->SetTrackResult(Block::kHasAttrSideEffect);
      break;
    }
    case DELETE_FAST:
      setLocal(oparg, &ValueNode::UnboundLocal);
      break;
    case FORMAT_VALUE: {
      std::vector<ValueNode *> arg;
      if ((oparg & FVS_MASK) == FVS_HAVE_SPEC) {
        arg.push_back(pop());
      }
      arg.insert(arg.begin(), pop());
      auto vo = AObject::MakeAObject(AObject::kTypeString);
      auto v = NewValueNode(vo, instr, arg);
      push(v);
      break;
    }
    case UNPACK_EX:
      tmparg &= 0xFF;
      /* fall-through */
    case UNPACK_SEQUENCE: {
      return DoUnpack(pop(), tmparg, (opcode == UNPACK_EX) ? (oparg >> 8) : -1);
    }
    case IMPORT_FROM: {
      // any object
      push(NewValueNode(AObject::Convert(nullptr), instr, {seek(0)}));
      break;
    }
    case IMPORT_STAR: {
      auto from = pop();
      NewValueNode(AObject::Convert(nullptr), instr, {from});
      break;
    }
    case IMPORT_NAME: {
      auto fromlist = pop();
      auto level = pop();
      auto vo = AObject::MakeAObject(AObject::kTypeModule);
      auto v = NewValueNode(vo, instr, {level, fromlist});
      push(v);
      break;
    }
    case LOAD_ASSERTION_ERROR: /* fall-through */
    case LOAD_BUILD_CLASS:
      push(NewValueNode(AObject::Convert(nullptr), instr, {}));
      break;
    case STORE_GLOBAL:
    case DELETE_GLOBAL:
      current_block_->SetTrackResult(Block::kHasGlobalSideEffect);
      return false;
    // try catch block
    // with block
    case RERAISE:           /* fall-through */
    case RAISE_VARARGS:     /* fall-through */
    case SETUP_WITH:        /* fall-through */
    case SETUP_FINALLY:     /* fall-through */
    case WITH_EXCEPT_START: /* fall-through */
    case POP_EXCEPT:        /* fall-through */
    case POP_BLOCK:         /* fall-through */
    case JUMP_IF_NOT_EXC_MATCH:
      return false;
    // async bytecodes
    case GET_ANEXT:         /* fall-through */
    case GET_AWAITABLE:     /* fall-through */
    case END_ASYNC_FOR:     /* fall-through */
    case GET_AITER:         /* fall-through */
    case SETUP_ASYNC_WITH:  /* fall-through */
    case BEFORE_ASYNC_WITH: /* fall-through */
    // generator
    case YIELD_FROM:          /* fall-through */
    case YIELD_VALUE:         /* fall-through */
    case GET_YIELD_FROM_ITER: /* fall-through */
    // only no code flag CO_OPTIMIZED
    case LOAD_NAME:         /* fall-through */
    case STORE_NAME:        /* fall-through */
    case DELETE_NAME:       /* fall-through */
    case SETUP_ANNOTATIONS: /* fall-through */
    case LOAD_CLASSDEREF:   /* fall-through */
    // only interactive mode
    case PRINT_EXPR: /* fall-through */
    default:
      MS_LOG(EXCEPTION) << "unsupport opcode " << Utils::GetOpName(opcode);
      break;
  }
  return true;
}

GraphBuilder::GraphBuilder(const PyFrameObject *f)
    : root_(this), parent_(nullptr), graph_(nullptr), current_block_(nullptr) {
  PyCodeObject *co = f->f_code;
  int argc = co->co_argcount;
  argc += (co->co_flags & CO_VARARGS) ? 1 : 0;
  argc += (co->co_flags & CO_VARKEYWORDS) ? 1 : 0;
  int ncells = PyTuple_GET_SIZE(co->co_cellvars);
  int nfrees = PyTuple_GET_SIZE(co->co_freevars);

  graph_ = NewGraph(co, f->f_globals);

  frame_.ResizeLocal(co->co_nlocals);
  frame_.ResizeClosure(ncells + nfrees);
  for (int i = 0; i < argc; i++) {
    if (f->f_localsplus[i] == nullptr) {
      continue;
    }
    auto vo = AObject::Convert(f->f_localsplus[i]);
    ParamNode *n = graph_->allocator().NewNode<ParamNode>(vo, i);
    n->setName(PyUnicode_AsUTF8(PyTuple_GET_ITEM(co->co_varnames, i)));
    frame_.SetLocal(i, n);
  }
  for (int i = 0; i < ncells + nfrees; i++) {
    PyObject *cell = f->f_localsplus[co->co_nlocals + i];
    AbstractNode::Type t = i < ncells ? AbstractNode::CellVar : AbstractNode::FreeVar;
    CellVarNode *n = graph_->allocator().NewNode<CellVarNode>(t);
    n->setVobj(AObject::Convert(cell));
    frame_.SetClosure(i, n);
    if (i < ncells && co->co_cell2arg != nullptr && co->co_cell2arg[i] != CO_CELL_NOT_AN_ARG) {
      MS_EXCEPTION_IF_CHECK_FAIL(PyCell_GET(cell), "check frame");
      n->setFromParam(co->co_cell2arg[i]);
    }
  }
}

void GraphBuilder::CollectInlineInfo(CallNode *node, int depth) {
  Graph *sub_graph = node->getSubGraph();
  if (!sub_graph) {
    return;
  }
  std::string inline_name = "";
  int code_size = 0;
  if (sub_graph != nullptr && sub_graph->getCodeObj() != nullptr) {
    inline_name = py::str((PyObject *)sub_graph->getCodeObj()).cast<std::string>();
    code_size = static_cast<int>((PyBytes_GET_SIZE(sub_graph->getCodeObj()->co_code)) / sizeof(_Py_CODEUNIT));
  }
  std::string func_name = graph_->getCodeName();
  std::string root_name = root_->getGraph()->getCodeName();
  JitCompileResults *jcr = getJitCompileResults((PyObject *)root_->getGraph()->getCodeObj(), false);
  if (!func_name.empty()) {
    jcr->tbs->PushInlineInfo(
      {func_name, inline_name, root_name, node->getInlineReason(), code_size, depth, node->getLineNo()});
  }
}

// copy instrs, TODO: replace InstrNode with Instr
static void FillInstrNode(Graph *g) {
  const auto &nodes = g->getInstrs();
  const FrameStates &f = g->GetFrame(0);
  for (auto bb : *g->GetCFG()) {
    if (bb->is_dead()) {
      continue;
    }
    for (auto &instr : bb->instrs()) {
      if (nodes[instr.bci()] || instr.op() == EXTENDED_ARG || instr.op() == NOP) {
        continue;
      }
      InstrNode *n;
      if (instr.op() == LOAD_CONST) {
        n = g->allocator().NewValueNode(AObject::Convert(instr.cnst()), instr.op(), instr.arg(), {});
      } else {
        n = g->allocator().NewNode<InstrNode>(instr.op(), instr.arg());
      }
      if (Utils::IsCellAccessOp(instr.op())) {
        f.Closure(instr.arg())->addCellOper(n);
      }
      g->setInstr(instr.bci(), n);
      n->set_bci(instr.bci());
      n->setName(instr.name().c_str());
      n->setLineNo(instr.line());
      n->setGraph(g);
    }
  }
  for (auto b : *g->GetCFG()) {
    InstrNode *n = nodes[b->instrs().back().bci()];
    if (n == nullptr || Utils::GetBranchDestIndex(n->getOpcode(), n->getOparg(), n->bci()) == -1) {
      continue;
    }
    int i = b->GetJumpBB()->begin_ci();
    while (!nodes[i]) {
      ++i;
    }
    n->setJump(nodes[i]);
  }
}

// for loop_unrolling
void GraphBuilder::Reset() {
  frame_ = graph_->GetFrame(0);
  current_block_ = nullptr;
  cur_bci_ = 0;
  graph_->Reset();
}

StopTraceReason GraphBuilder::buildGraph(int depth) {
  graph_->SetFrame(0, frame_);
  int stop_trace_at = -1;
  StopTraceReason ret = StopTraceReason::kNonStopTrace;

  current_block_ = graph_->GetCFG()->GetFirstBB();
  cur_bci_ = 0;
  for (; cur_bci_ < (int)graph_->getInstrs().size(); ++cur_bci_) {
    if (cur_bci_ == current_block_->end_ci() && !current_block_->GetJumpBB() && current_block_->GetFallBB()) {
      // merge to fall-through frame
      mergeFrameState(current_block_->GetFallBB());
    }
    current_block_ = graph_->GetBlockByBci(cur_bci_);
    if (current_block_->is_dead()) {
      cur_bci_ = current_block_->end_ci() - 1;
      continue;
    }
    if (cur_bci_ == current_block_->begin_ci()) {
      MS_ASSERT(graph_->FindFrame(current_block_->begin_ci()));
      frame_ = graph_->GetFrame(current_block_->begin_ci());
    } else {
      graph_->SetFrame(cur_bci_, frame_);
    }
    MS_EXCEPTION_IF_CHECK_FAIL(graph_->instr_map().find(cur_bci_) != graph_->instr_map().end(),
                               "not found index:" + cur_bci_);
    const auto &instr = *graph_->instr_map().find(cur_bci_)->second;
    MS_ASSERT(cur_bci_ == instr.bci());
    if (!bytecode_do(instr)) {
      stop_trace_at = instr.bci();
      ret = StopTraceReason::kStopTraceByteCode_Unsupported;
      if (current_block_->is_loop_head()) {
        stop_trace_at = current_block_->begin_ci();
        ret = StopTraceReason::kStopTraceLoop_Unsupported;
      }
      break;
    }
    // check bb is loop header when bb tail
    if (current_block_->is_loop_head() && cur_bci_ == current_block_->end_ci() - 1) {
      if (graph_->Config().getBoolConfig(GraphJitConfig::kLoopUnrolling)) {
        LoopUnrolling loopUnrollingExe = LoopUnrolling(*graph_);
        (void)loopUnrollingExe.ExecuteLoopUnroll(current_block_);
        if (loopUnrollingExe.IsCFGChanged()) {
          // restart buildGraph
          Reset();
          return buildGraph(depth);
        }
      }
      stop_trace_at = current_block_->begin_ci();
      ret = StopTraceReason::kStopTraceLoop_Unsupported;
      break;
    }
    if (!Utils::IsCallOp(instr.op())) {
      continue;
    }
    CallNode *n = (CallNode *)seek(0);
    n->setStackSize(frame_.GetStacks().size() - 1 + n->getInputs().size());
    ret = buildSubGraph(n, depth);
    CollectInlineInfo(n, depth);
    if (StopTraceReason::kNonStopTrace != ret) {
      stop_trace_at = instr.bci();
      break;
    }
    if (n->getSubGraph()) {
      seek(0) = n->getSubGraph()->getRetVal();
    }
  }

  FillInstrNode(graph_);

  if (stop_trace_at == -1) {
    return StopTraceReason::kNonStopTrace;
  }
  current_block_->SetTrackResult(Block::kTrackBreak);
  graph_->stopTraceAt(stop_trace_at, ret);
  return ret;
}

bool GraphBuilder::handleKWParam(PyCodeObject *co, std::vector<ValueNode *> &params, AbstractNodeList &extra_oper,
                                 FrameStates &frame) {
  ValueNode *keys = params.back();
  std::vector<PyObject *> kwnames;
  if (keys->getOpcode() == LOAD_CONST) {
    PyObject *k_nam_o = keys->getVobj()->GetPyObject().ptr();
    if (!k_nam_o || !PyTuple_Check(k_nam_o)) {
      return false;
    }
    PyObject **beg = &PyTuple_GET_ITEM(k_nam_o, 0);
    kwnames = std::vector<PyObject *>(beg, beg + PyTuple_GET_SIZE(k_nam_o));
  } else {
    // other case
    return false;
  }

  int kw_2_p_cnt = 0;
  int k_cnt = kwnames.size();
  int keys_store_index = co->co_nlocals;  // extra local

  MS_EXCEPTION_IF_CHECK_FAIL((int)params.size() > k_cnt, "check param");

  std::vector<ValueNode *> kwvargs;
  // extra operations for generate kwvargs dictionary
  AbstractNodeList dict_gen = {nullptr, nullptr};
  dict_gen.push_back(NewInstrNode(STORE_FAST, keys_store_index));  // store keys
  dict_gen.push_back(NewInstrNode(BUILD_MAP, 0));

  // for each kw argument
  for (int i = k_cnt - 1; i >= 0; --i) {
    PyObject *kobj = kwnames[i];
    if (!PyUnicode_Check(kobj)) {
      return false;
    }
    int pos = 0;
    // find postion argument for key
    for (; pos < co->co_argcount; ++pos) {
      if (!PyUnicode_Compare(kobj, PyTuple_GET_ITEM(co->co_varnames, pos))) {
        break;
      }
    }
    ValueNode *v = *(params.end() - 1 - k_cnt + i);

    dict_gen.push_back(NewInstrNode(ROT_TWO, 0));
    // if key is position arg, store it
    if (pos < co->co_argcount) {
      dict_gen.push_back(NewInstrNode(STORE_FAST, pos));
      frame.SetLocal(pos, v);
      kw_2_p_cnt++;
      continue;
    }
    dict_gen.push_back(NewInstrNode(LOAD_FAST, keys_store_index));
    dict_gen.push_back(NewValueNode(AObject::Convert(py::int_(i)), LOAD_CONST, -1, {}));
    dict_gen.push_back(NewInstrNode(BINARY_SUBSCR, i));
    dict_gen.push_back(NewInstrNode(ROT_TWO, 0));
    dict_gen.push_back(NewInstrNode(MAP_ADD, 1));

    ValueNode *k = NewValueNode(AObject::Convert(kobj), LOAD_CONST, -1, {});
    kwvargs.push_back(k);
    kwvargs.push_back(v);
  }
  if (kw_2_p_cnt != k_cnt && !(co->co_flags & CO_VARKEYWORDS)) {
    MS_LOG(DEBUG) << "no kw param error";
    return false;
  }
  std::vector<ValueNode *> stk(params.end() - 1 - k_cnt, params.end());
  params.resize(params.size() - 1 - k_cnt);

  int kwvarg_loc = co->co_argcount + ((co->co_flags & CO_VARARGS) ? 1 : 0);
  // if position arguments is not in kw-arguments
  if (kw_2_p_cnt == 0) {
    auto vo = AObject::BuildOperations(ColloctObjects(stk), BUILD_CONST_KEY_MAP);
    ValueNode *m = NewValueNode(vo, BUILD_CONST_KEY_MAP, k_cnt, stk);
    extra_oper.push_back(m);
    frame.SetLocal(kwvarg_loc, m);
  } else {
    extra_oper.insert(nullptr, &dict_gen);
    if (co->co_flags & CO_VARKEYWORDS) {
      auto vo = AObject::BuildOperations(ColloctObjects(kwvargs), BUILD_MAP);
      frame.SetLocal(kwvarg_loc, NewValueNode(vo, BUILD_MAP, kwvargs.size() / 2, kwvargs));
    } else {
      // kw_2_p_cnt == k_cnt, all kw arguments is positions arguments
      extra_oper.push_back(NewInstrNode(POP_TOP, 0));
      return true;
    }
  }
  MS_ASSERT(seek(0)->getType() == AbstractNode::Call);
  ((CallNode *)seek(0))->AddParam(frame.Local(kwvarg_loc));
  extra_oper.push_back(NewInstrNode(STORE_FAST, kwvarg_loc));
  return true;
}

bool GraphBuilder::handlePosParam(PyCodeObject *co, std::vector<ValueNode *> &params, AbstractNodeList &extra_oper,
                                  FrameStates &frame, bool hidden_self, PyObject *defs) {
  MS_ASSERT(seek(0)->getType() == AbstractNode::Call);
  int argc = co->co_argcount - hidden_self;
  int vargc = 0;
  int hasVarg = (co->co_flags & CO_VARARGS) ? 1 : 0;
  int haskwvarg = (co->co_flags & CO_VARKEYWORDS) ? 1 : 0;
  int varg_loc = co->co_argcount;
  int kwvarg_loc = co->co_argcount + hasVarg;
  const int pargc = params.size() - 1;

  if (argc < 0 || (pargc > argc && !hasVarg)) {
    MS_LOG(DEBUG) << "parameter error";
    return false;
  }

  if (haskwvarg && frame.Local(kwvarg_loc)->getType() == ValueNode::Unbound) {
    auto vo = AObject::Convert(py::dict());
    auto m = NewValueNode(vo, BUILD_MAP, 0, {});
    ((CallNode *)seek(0))->AddParam(m);
    frame.SetLocal(kwvarg_loc, m);
    extra_oper.push_back(m);
    extra_oper.push_back(NewInstrNode(STORE_FAST, kwvarg_loc));
  }

  if (hasVarg) {
    vargc = pargc > argc ? pargc - argc : 0;
    std::vector<ValueNode *> vargs(params.end() - vargc, params.end());
    params.resize(params.size() - vargc);

    auto vo = AObject::BuildOperations(ColloctObjects(vargs), BUILD_TUPLE);
    ValueNode *build_tuple = NewValueNode(vo, BUILD_TUPLE, vargc, vargs);
    ((CallNode *)seek(0))->AddParam(build_tuple);
    frame.SetLocal(varg_loc, build_tuple);
    extra_oper.push_back(build_tuple);
    extra_oper.push_back(NewInstrNode(STORE_FAST, varg_loc));
  }

  int n = co->co_argcount < (pargc + hidden_self) ? co->co_argcount : (pargc + hidden_self);
  for (int i = n - 1; i >= hidden_self; --i) {
    if (frame.Local(i)->getType() != ValueNode::Unbound) {
      MS_LOG(DEBUG) << "dup kw parameter error";
      return false;
    }
    extra_oper.push_back(NewInstrNode(STORE_FAST, i));
    frame.SetLocal(i, params.back());
    params.pop_back();
  }
  MS_EXCEPTION_IF_CHECK_FAIL(params.size() == 1, "check arguments");

  int def_off = defs ? co->co_argcount - PyTuple_GET_SIZE(defs) : 0;
  for (int i = hidden_self; i < co->co_argcount; ++i) {
    if (frame.Local(i)->getType() != ValueNode::Unbound) {
      continue;
    }
    if (i < def_off || !defs) {
      MS_LOG(DEBUG) << "no default parameter error";
      return false;
    }
    // TODO: produce guard for default args
    PyObject *o = PyTuple_GET_ITEM(defs, i - def_off);
    auto vo = AObject::Convert(o);
    ValueNode *c = NewValueNode(vo, LOAD_CONST, -1, {});
    frame.SetLocal(i, c);
    extra_oper.push_back(c);
    extra_oper.push_back(NewInstrNode(STORE_FAST, i));
  }
  return true;
}

bool GraphBuilder::unpack_param(std::vector<ValueNode *> &params, AbstractNodeList &extra_oper, bool has_dict) {
  ValueNode *dict = nullptr;
  if (has_dict) {
    dict = params.back();
    params.pop_back();
    extra_oper.push_back(NewInstrNode(POP_TOP, 0));
  }
  ValueNode *varg = params.back();
  params.pop_back();
  if (varg->getOpcode() != BUILD_TUPLE) {
    // other case
    return false;
  }
  std::copy(varg->getInputs().begin(), varg->getInputs().end(), std::back_inserter(params));
  // NOTE: UNPACK_SEQUENCE reverse the tuple
  extra_oper.push_back(NewInstrNode(UNPACK_SEQUENCE, varg->getInputs().size()));
  extra_oper.push_back(NewInstrNode(BUILD_TUPLE, varg->getInputs().size()));
  extra_oper.push_back(NewInstrNode(UNPACK_SEQUENCE, varg->getInputs().size()));

  if (!has_dict || (dict->getOpcode() == BUILD_MAP && dict->getOparg() == 0)) {
    return true;
  }
  // TODO: unpack dict to stack like [... kwvarg1, kwvarg2, (kwnames)]
  if (dict->getOpcode() != BUILD_CONST_KEY_MAP) {
    // other case
    return false;
  }
  for (auto i : dict->getInputs()) {
    params.push_back(i);
    int op = i->getOpcode();
    if (op == LOAD_CONST) {
      ValueNode *instr = NewValueNode(i->getVobj(), LOAD_CONST, -1, {});
      extra_oper.push_back(instr);
    } else {
      // other case
      return false;
    }
  }
  return true;
}

bool GraphBuilder::handleFuncParam(CallNode *call_node, PyFunctionObject *func_info, FrameStates &frame) {
  PyCodeObject *co = (PyCodeObject *)func_info->func_code;
  MS_EXCEPTION_IF_CHECK_FAIL((int)frame.GetLocals().size() == (co->co_nlocals + 1),
                             "no extra local to handle parameters");
  ValueNode *func_val = call_node->input(0);
  AObject *vobj = func_val->getVobj();
  AbstractNodeList extra_oper = {nullptr, nullptr};
  ValueNode *self = nullptr;
  switch (vobj->GetType()) {
    case AObject::kTypeBoundMethod: {
      if (func_val->getOpcode() == LOAD_ATTR) {
        self = func_val->input(0);  // if @classmethod, self is class
      } else {
        self = NewValueNode(func_val->get_attr(ID___self__), LOAD_ATTR, -1, {func_val});
        self->setName(ID___self__);
        call_node->AddParam(self);
      }
      break;
    }
    case AObject::kTypeFunction:
      break;
    case AObject::kTypeAnyValue:
      // object call, hidden self
      self = func_val;
      break;
    case AObject::kTypeType: {
      // constructor
      self = call_node;
      break;
    }
    case AObject::kTypeCell: {
      MS_LOG(DEBUG) << "call 'Cell' replaced by call 'construct'";
      self = func_val;
      break;
    }
    default:
      MS_LOG(DEBUG) << "unimplement type " << vobj->ToString();
      return false;
  }

  std::vector<ValueNode *> params = call_node->getInputs();
  switch (call_node->getOpcode()) {
    case CALL_FUNCTION_EX: {
      ValueNode *dict = (call_node->getOparg() & 1) ? params.back() : nullptr;
      if (!unpack_param(params, extra_oper, dict)) {
        MS_LOG(DEBUG) << "unpack dict failed";
        return false;
      }
      if ((!dict || (dict->getOpcode() == BUILD_MAP && dict->getOparg() == 0))) {
        if (!handlePosParam(co, params, extra_oper, frame, self != nullptr, func_info->func_defaults)) {
          MS_LOG(DEBUG) << "handle pos arg failed";
          return false;
        }
        break;
      }
    }
      /* fall-through */
    case CALL_FUNCTION_KW:
      if (!handleKWParam(co, params, extra_oper, frame)) {
        MS_LOG(DEBUG) << "handle kwarg failed";
        return false;
      }
      /* fall-through */
    case CALL_METHOD: /* fall-through */
    case CALL_FUNCTION:
      if (!handlePosParam(co, params, extra_oper, frame, self != nullptr, func_info->func_defaults)) {
        MS_LOG(DEBUG) << "handle pos arg failed";
        return false;
      }
      break;
    default:
      return false;
  }

  MS_EXCEPTION_IF_CHECK_FAIL(params.size() == 1, "assert(params.size() == 1)");

  frame.SetLocal(co->co_nlocals, func_val);
  extra_oper.push_back(NewInstrNode(DUP_TOP, 0));
  extra_oper.push_back(NewInstrNode(STORE_FAST, co->co_nlocals));

  if (vobj->GetType() == AObject::kTypeCell) {
    extra_oper.push_back(NewInstrNode(STORE_FAST, 0));
    frame.SetLocal(0, self);
  } else if (self != nullptr) {
    if (vobj->GetType() == AObject::kTypeBoundMethod) {
      InstrNode *n = NewInstrNode(LOAD_ATTR, -1);
      n->setName(ID___self__);
      extra_oper.push_back(n);
    }
    extra_oper.push_back(NewInstrNode(STORE_FAST, 0));
    frame.SetLocal(0, self);
  } else {
    extra_oper.push_back(NewInstrNode(POP_TOP, 0));
  }
  params.pop_back();

  // after store all params
  // cell2arg
  for (int i = 0; i < PyTuple_GET_SIZE(co->co_cellvars); ++i) {
    if (co->co_cell2arg != NULL && co->co_cell2arg[i] != CO_CELL_NOT_AN_ARG) {
      Py_ssize_t arg = co->co_cell2arg[i];
      extra_oper.push_back(NewInstrNode(LOAD_FAST, arg));
      extra_oper.push_back(NewInstrNode(DELETE_FAST, arg));
      ValueNode *n = NewValueNode(nullptr, STORE_DEREF, i, {frame.Local(arg)});
      extra_oper.push_back(n);
      frame.Closure(i)->setValue(frame.Local(arg));
      frame.Closure(i)->addCellOper(n);
      call_node->AddParam(n);
      frame.SetLocal(arg, &ValueNode::UnboundLocal);
    }
  }
  call_node->setExtraOper((ValueNode *)extra_oper.head());
  return true;
}

py::object GraphBuilder::FindPyFunc(AObject *vobj) {
  if (!vobj) {
    return py::cast<py::object>(nullptr);
  }

  switch (vobj->GetType()) {
    case AObject::kTypeCell:
      vobj = vobj->GetAttr(ID_construct);
      break;
    case AObject::kTypeAnyValue:
      vobj = vobj->GetAttr(ID___call__);
      break;
    case AObject::kTypeType:
      vobj = vobj->GetAttr("__init__");
      break;
    case AObject::kTypeBoundMethod:
      vobj = vobj->GetAttr("__func__");
    default:
      break;
  }
  py::object func = vobj->GetPyObject();

  if (func.ptr() == nullptr) {
    PyErr_Clear();
    return py::cast<py::object>(nullptr);
  }

  if (PyMethod_Check(func.ptr())) {
    func = py::reinterpret_borrow<py::object>(PyMethod_GET_FUNCTION(func.ptr()));
  }

  if (PyFunction_Check(func.ptr())) {
    return func;
  }
  return py::cast<py::object>(nullptr);
}

py::object GraphBuilder::GetFuncInfo(ValueNode *func_node) {
  AObject *vobj = func_node->getVobj();
  if (vobj->GetType() == AObject::kTypeCFunction) {
    return py::object();
  }
  if (func_node->getOpcode() == MAKE_FUNCTION) {
    return func_node->getVobj()->GetPyObject();
  }
  return FindPyFunc(vobj);
}

bool GraphBuilder::WhiteListFuncCheckAndInfer(CallNode *call_node, py::object callable) {
  // handle speical function, not inline
  std::string speical_func_key;
  bool infer_primitive = root_->graph_->Config().getBoolConfig(GraphJitConfig::kInferPrimitive);
  int max_infer = root_->graph_->Config().getIntConfig(GraphJitConfig::kInferPrimitiveMax);
  if (max_infer != 0 && infer_func_count >= max_infer) {
    infer_primitive = false;
  } else {
    infer_func_count++;
  }
  if (isNoNeedInineAndMinsporeSupportFunc(
        callable, speical_func_key,
        (infer_primitive &&
         (root_->graph_->Config().getIntConfig(GraphJitConfig::kInferPrimitiveMask) & infer_primitive_func) != 0))) {
    call_node->setSubGraph(NewGraph(nullptr, nullptr));
    call_node->getSubGraph()->SetGuard(root_->getGraph()->GetGuard());
    bool has_sub_graph = handleSpecialFunc(speical_func_key, call_node);
    if (!has_sub_graph) {
      call_node->setInlineReason(InlineReason::kInlineGraphSupportedByMS);
      MS_ASSERT(!call_node->getSubGraph());  // check infer function
      return true;
    }
    call_node->setInlineReason(InlineReason::kInline);
    ValueNode *ret_node = call_node->getSubGraph()->getRetVal();
    MS_EXCEPTION_IF_CHECK_FAIL(ret_node, "infer special function failed");
    return true;
  }

  py::object mod = py::reinterpret_steal<py::object>(PyObject_GetAttrString(callable.ptr(), "__module__"));
  const char *module_name = "";
  if (mod.ptr() == nullptr) {
    PyErr_Clear();
  } else if (PyModule_Check(mod.ptr())) {
    module_name = PyModule_GetName(mod.ptr());
  } else if (PyUnicode_Check(mod.ptr())) {
    module_name = PyUnicode_AsUTF8(mod.ptr());
  }
  const char *s = strchr(module_name, '.');
  std::string m = s ? std::string(module_name, s - module_name) : module_name;
  const auto &l = *root_->graph_->Config().getSetConfig(GraphJitConfig::kAllowedInlineModules);
  bool allow_inline = l.find(m) != l.end();
  if (!allow_inline) {
    call_node->setInlineReason(InlineReason::kInlineDisabledInCfg);
  }
  return !allow_inline;
}

bool GraphBuilder::RecusionCheck(PyCodeObject *co) {
  for (auto p = parent_; p; p = p->parent_) {
    if (co == p->graph_->getCodeObj()) {
      MS_LOG(DEBUG) << "recursion, not inline";
      return true;
    }
  }
  return false;
}

static bool UnsupportedCodeTypeCheck(PyCodeObject *co) {
  if (co->co_kwonlyargcount != 0 || co->co_posonlyargcount != 0) {
    MS_LOG(DEBUG) << "unimplemet not inline";
    return true;
  }

  if (co->co_flags & (CO_GENERATOR | CO_COROUTINE | CO_ASYNC_GENERATOR)) {
    MS_LOG(DEBUG) << "generator not inline";
    return true;
  }
  return false;
}

// TODO: do this in inline parse
static bool ApplyInlinePolicy(Graph *g) {
  for (auto &i : g->GetCFG()->bb_pool()) {
    if (i->HasUnresolvedSideEffect()) {
      return false;
    }
    if (i->IsTrackBreak()) {
      return true;  // inline partition
    }
  }
  return true;
}

bool GraphBuilder::HandleCallClass(CallNode *call_node) {
  static const std::set<PyTypeObject *> other_builtins_class = {&PyComplex_Type, &PyMap_Type, &PyBaseObject_Type,
                                                                &PyRange_Type, &PyZip_Type};

  AObject *vobj = call_node->input(0)->getVobj();
  if (!vobj || vobj->GetType() != AObject::kTypeType) {
    return false;
  }
  MS_EXCEPTION_IF_CHECK_FAIL(vobj->GetPtrRealType() == AObject::kTypeType, "check pointer");
  AbstractType *t = static_cast<AbstractType *>(vobj);
  const auto &params = call_node->getInputs();

  AObject *instance = nullptr;
  AObject::Type type = t->GetTypeType();
  if (type == AObject::kTypeString) {
    AObject::Type param_type = params.size() == (size_t)2 && params[1]->getVobj() != nullptr
                                 ? params[1]->getVobj()->GetType()
                                 : AObject::kTypeUnknown;
    PyObject *arg = nullptr;
    if (param_type > AObject::kTypeAnyValue && param_type < AObject::kTypeNNCellList) {
      // call nn.CellList.__repr__ maybe get an exception
      arg = params[1]->getVobj()->GetPyObject().ptr();
    } else {
      // str(user-defined object), unknown side effect
    }
    instance = arg == nullptr ? AObject::MakeAObject(AObject::kTypeString) : AObject::Convert(py::str(arg));
  } else if ((type >= AObject::kTypeSlice && type <= AObject::kTypeType) || type == AObject::kTypePrimitive ||
             other_builtins_class.find((PyTypeObject *)t->GetPyObject().ptr()) != other_builtins_class.end()) {
    // TODO: check hook for each item
    // e.g. user defind iterable object as builtin 'list' parameters
    std::vector<py::object> args;
    for (int i = 1; i < (int)params.size(); ++i) {
      if (!call_node->input(i)->getVobj()) {
        return false;
      }
      args.push_back(call_node->input(i)->getVobj()->GetPyObject());
    }
    py::object res = t->BuildInstance(args, call_node->getOpcode());
    instance = res.ptr() ? AObject::Convert(res) : nullptr;
  }

  if (!instance) {
    instance = t->BuildAbstractInstance(ColloctObjects({params.begin() + 1, params.end()}), call_node->getOpcode());
  }
  call_node->setVobj(instance);
  // has known type
  return instance != nullptr && instance->GetPtrRealType() != AObject::kTypeAbstractInstance;
}

StopTraceReason GraphBuilder::buildSubGraph(CallNode *call_node, int depth) {
  if (root_->graph_->Config().getBoolConfig(GraphJitConfig::kNotInineAnyFunction)) {
    call_node->setInlineReason(InlineReason::kInlineDisabledInCfg);
    return StopTraceReason::kNonStopTrace;
  }
  if (depth > root_->graph_->Config().getIntConfig(GraphJitConfig::kMaxInineDepth)) {
    call_node->setInlineReason(InlineReason::kInlineTooDeep);
    return StopTraceReason::kNonStopTrace;
  }

  ValueNode *func_node = call_node->input(0);
  AObject *vobj = func_node->getVobj();
  if (!vobj) {
    call_node->setInlineReason(InlineReason::kInlineInfer_Fail);
    return StopTraceReason::kStopTraceInfer_Fail;
  }
  py::object pyobject_info;
  AObject::Type vobj_type;
  if (vobj->GetPtrRealType() == AObject::kTypeAbstractInstance) {
    AbstractInstance *ins = static_cast<AbstractInstance *>(vobj);
    pyobject_info = ins->TypeInfo()->GetPyObject();
  } else {
    pyobject_info = vobj->GetPyObject();
  }
  vobj_type = vobj->GetType();
  if (!pyobject_info.ptr()) {
    call_node->setInlineReason(InlineReason::kInlineInfer_Fail);
    return StopTraceReason::kStopTraceInfer_Fail;
  }

  if (vobj_type == AObject::kTypeType) {
    call_node->setInlineReason(InlineReason::kInlineFunc_ArgType_IsClass);
    HandleCallClass(call_node);
    return StopTraceReason::kNonStopTrace;
  }

  if (WhiteListFuncCheckAndInfer(call_node, pyobject_info)) {
    return StopTraceReason::kNonStopTrace;
  }

  // set node info before return
  if (vobj_type == AObject::kTypePrimitive || vobj_type == AObject::kTypeCell) {
    call_node->setVobj(AObject::MakeAObject(AObject::kTypeTensor));
    call_node->setInlineReason(InlineReason::kInlineGraphSupportedByMS);
    current_block_->SetTrackResult(Block::kTrackHasOpsPrimitive);
    if (vobj_type == AObject::kTypePrimitive ||
        !root_->graph_->Config().getBoolConfig(GraphJitConfig::kReplaceNNCellByConstruct)) {
      return StopTraceReason::kNonStopTrace;
    }
  }

  // find code object
  py::object func_handler = GetFuncInfo(func_node);
  PyFunctionObject *func_info = (PyFunctionObject *)func_handler.ptr();

  std::string func_repr = std::string(py::str(func_info ? (PyObject *)func_info : pyobject_info.ptr()));
  MS_LOG(DEBUG) << __FUNCTION__ << ':' << func_repr;

  if (!func_info || !func_info->func_code) {
    call_node->setInlineReason(InlineReason::kInlineCFunction_Unsuppported);
    return StopTraceReason::kNonStopTrace;
  }

  PyCodeObject *co = (PyCodeObject *)func_info->func_code;
  if (UnsupportedCodeTypeCheck(co)) {
    call_node->setInlineReason(InlineReason::kInlineFunc_Type_Unsupported);
    return StopTraceReason::kStopTraceFunc_Type_Unsupported;
  }
  if (RecusionCheck(co)) {
    call_node->setInlineReason(InlineReason::kInlineRecurse_Unsupported);
    return StopTraceReason::kStopTraceRecurse_Unsupported;
  }

  int ncells = PyTuple_GET_SIZE(co->co_cellvars);
  int nfrees = PyTuple_GET_SIZE(co->co_freevars);
  FrameStates frame;

  frame.ResizeLocal(co->co_nlocals + 1);
  frame.ResizeClosure(ncells + nfrees);
  for (int i = 0; i < ncells; i++) {
    CellVarNode *n = graph_->allocator().NewNode<CellVarNode>(CellVarNode::CellVar);
    n->setVobj(AObject::MakeAObject(AObject::kTypeAnyValue));
    frame.SetClosure(i, n);
  }

  // track free variable
  ValueNode *make_func = nullptr;
  if (vobj_type == AObject::kTypeFunction && func_node->getOpcode() == MAKE_FUNCTION) {
    make_func = func_node;
  }
  for (int i = 0; i < nfrees; ++i) {
    CellVarNode *freevar = nullptr;
    if (make_func) {
      ValueNode *tuple = *(make_func->getInputs().end() - 3);
      freevar = (CellVarNode *)tuple->input(i);
    } else if (func_info->func_closure) {
      // TODO: produce guard
      auto v = PyTuple_GET_ITEM(func_info->func_closure, i);
      freevar = graph_->allocator().NewNode<CellVarNode>(CellVarNode::FreeVar);
      freevar->setVobj(AObject::Convert(v));
    } else {
      MS_LOG(EXCEPTION) << "error no closure";
      call_node->setInlineReason(InlineReason::kInlineFunc_ArgType_Unsupported);
      return StopTraceReason::kStopTraceFunc_ArgType_Unsupported;
    }
    frame.SetClosure(ncells + i, freevar);
  }

  if (!handleFuncParam(call_node, func_info, frame)) {
    call_node->setInlineReason(InlineReason::kInlineFunc_ArgHandle_Unsupported);
    return StopTraceReason::kStopTraceFunc_ArgHandle_Unsupported;
  }

  // build sub-graph
  GraphBuilder subgraph(this->root_ ? this->root_ : this, this, co, func_info->func_globals, frame);
  for (int i = 0; !make_func && i < nfrees; ++i) {
    frame.Closure(ncells + i)->setGraph(subgraph.getGraph());
  }
  MS_ASSERT(subgraph.getGraph()->getNlocals() <= co->co_nlocals + 1);
  StopTraceReason break_graph = subgraph.buildGraph(depth + 1);
  if (!ApplyInlinePolicy(subgraph.getGraph())) {
    if (subgraph.getGraph()->getRetVal()) {
      call_node->setVobj(subgraph.getGraph()->getRetVal()->getVobj());
    }
    return StopTraceReason::kNonStopTrace;
  }

  call_node->setSubGraph(subgraph.getGraph());
  if (break_graph != StopTraceReason::kNonStopTrace) {
    call_node->setInlineReason(InlineReason::kInlinePartial);
    current_block_->SetTrackResult(Block::kTrackBreak);
    return break_graph;
  };
  call_node->setVobj(subgraph.getGraph()->getRetVal()->getVobj());
  call_node->setInlineReason(InlineReason::kInline);
  // inlined sub-function side effects is handle by inlinner
  MS_LOG(DEBUG) << func_repr << " has sub-graph";
  return StopTraceReason::kNonStopTrace;
}

void GraphBuilder::DumpDFG() {
  GRAGH_JIT_LOG_F("\n*** Dump ByteCode After Data Flow Graph on [%s] ***\n", graph_->getCodeInfoName().c_str());
  graph_->print();
}

}  // namespace graph
}  // namespace jit
}  // namespace mindspore
