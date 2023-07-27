#include "graph_analyzer.h"
#include <unordered_set>
#include <algorithm>
#include "pipeline/jit/graph_jit/graph_jit_config.h"

namespace mindspore {
namespace jit {
namespace graph {

static bool IsRepeatWithoutSideEffect(ValueNode *v, bool repeat_attr_item_access);

static bool CheckBuildTupleRepeatable(ValueNode *value, bool repeat_attr_item_access) {
  for (auto i : value->getInputs()) {
    if (i->getOpcode() == BUILD_TUPLE || !IsRepeatWithoutSideEffect(i, repeat_attr_item_access)) {
      return false;
    }
  }
  return true;
}

static bool CheckBuildSliceRepeatable(const std::vector<ValueNode *> &inputs, bool repeat_attr_item_access) {
  for (auto i : inputs) {
    if (i->getOpcode() != LOAD_CONST) {
      return false;
    }
  }
  return true;
}

// These are operations that are repeated and have no side effects.
static bool IsRepeatWithoutSideEffect(ValueNode *v, bool repeat_attr_item_access) {
  if (IsNonLocalValue(v)) {
    return true;
  }
  int op = v->getOpcode();
  if ((op == LOAD_ATTR || op == BINARY_SUBSCR) && repeat_attr_item_access) {
    return true;
  }

  switch (op) {
    case BUILD_TUPLE:
      return CheckBuildTupleRepeatable(v, repeat_attr_item_access);
    case BUILD_SLICE:
      // NOTE: mindspore can't resolve call 'slice' class
      return CheckBuildSliceRepeatable(v->getInputs(), repeat_attr_item_access);
    default:
      break;
  }
  return false;
}

bool GraphAnalyzer::ProduceInterpretValue(ValueNode *v) {
  bool repeat_op = Config().getBoolConfig(GraphJitConfig::kEnableOptimizeForAttrItem);
  auto &locals = GetCaptureInfo().escaped_locals;
  auto &values = GetCaptureInfo().captured_locals.values;
  for (auto i : v->getInputs()) {
    if (IsNonLocalValue(i) || locals.find(i) != locals.end()) {
      continue;
    }
    bool captured = values.find(i) != values.end();
    if (i->bci() == -1 && !captured) {
      // inlined function's parameters, graph break at function parameters build
      MS_EXCEPTION_IF_CHECK_FAIL(false, "not implement graph break at inlined function parameters build");
      return false;
    }
    MS_EXCEPTION_IF_CHECK_FAIL(captured, "check ProduceInterpretValue and TryToCapture");
    if (!IsRepeatWithoutSideEffect(i, repeat_op)) {
      return false;
    }
    // duplicat some operations if possible
    if (ProduceInterpretValue(i)) {
      continue;
    }
    return false;
  }
  AddToEscaped(v);
  return true;
}

bool GraphAnalyzer::AddToCaptured(ValueNode *v) {
  int op = v->getOpcode();
  bool repeat_op = Config().getBoolConfig(GraphJitConfig::kEnableOptimizeForAttrItem);
  bool attr_access = op == LOAD_ATTR || op == BINARY_SUBSCR;
  if (attr_access && (!repeat_op || !v->GetBlock() || v->GetBlock()->HasAttrSideEffect())) {
    // if opertaion can't be repeated, or block has attr access side effect
    // can't reorder attr access op, must be intepret all attr, item access opertaiton
    return false;
  }

  if (Utils::IsCallOp(v->getOpcode())) {
    AObject::Type type = v->input(0)->getVobj() ? v->input(0)->getVobj()->GetType() : AObject::kTypeUnknown;
    // don't pass unkonw callable to graph
    if (type != AObject::kTypeCell && type != AObject::kTypePrimitive) {
      return false;
    }
  }

  auto &locals = GetCaptureInfo().escaped_locals;          // interpret values
  auto &values = GetCaptureInfo().captured_locals.values;  // graph produced values
  bool support_produce_in_graph = true;
  for (auto i : v->getInputs()) {
    MS_EXCEPTION_IF_CHECK_FAIL(values.find(i) != values.end() || locals.find(i) != locals.end() || IsNonLocalValue(i),
                               "check values order, all input must be generat before this value " + i->to_str());
    AObject::Type type = i->getVobj() ? i->getVobj()->GetType() : AObject::kTypeUnknown;
    if (type == AObject::kTypeUnknown || type == AObject::kTypeAnyValue) {
      // don't pass unkonw object to graph
      support_produce_in_graph = false;
    }
  }
  if (!support_produce_in_graph) {
    return false;
  }

  GetCaptureInfo().captured_locals.values.insert(v);
  GetCaptureInfo().captured_locals.order.push_back(v);
  return true;
}

void GraphAnalyzer::AddToEscaped(ValueNode *v) {
  MS_EXCEPTION_IF_CHECK_FAIL(GetCaptureInfo().escaped_locals.find(v) == GetCaptureInfo().escaped_locals.end(),
                             "duplicat escaped values");
  GetCaptureInfo().escaped_locals.insert(v);
  GetCaptureInfo().ordered_escaped_locals.push_back(v);
}

bool GraphAnalyzer::TryToCapture(AbstractNode *n) {
  ValueNode *v = static_cast<ValueNode *>(n);
  if (IsNonLocalValue(v)) {
    return true;
  }
  if (Utils::IsMsUnsupport(v->getOpcode()) || !v->IsMindsporeSupportedOperation()) {
    // if mindspore unsupport, must be intepret
  } else if (AddToCaptured(v)) {
    return true;
  }
  if (ProduceInterpretValue(v)) {
    return true;
  }
  if (!HasTensorOperation()) {
    CleanCapturedValue();
    AddToEscaped(v);
    return true;
  }
  MS_LOG(DEBUG) << "---operation that depend on the graph outputs, break graph---";
  return false;
}

bool GraphAnalyzer::AnalyzeCall(CallNode *call_node) {
  Graph *g = call_node->getGraph();
  if (call_node->getInlineReason() == InlineReason::kInline ||
      call_node->getInlineReason() == InlineReason::kInlinePartial) {
    for (ValueNode *i : call_node->GetParams()) {
      TryToCapture(i);  // first captured
      i->set_bci(-1);
    }
    if (!AnalyzeRecusion(call_node->getSubGraph())) {
      g->stopTraceAt(call_node->bci(), call_node->getSubGraph()->getStopTraceReason());
      return false;
    }
    return true;
  }
  // TODO: if (call_node->getInlineReason() == InlineReason::InlineFunc_ArgType_IsClass)
  // class build in graph if it's life cycle only in graph
  g->stopTraceAt(call_node->bci(), call_node->getSubGraph()->getStopTraceReason());
  return false;
}

bool GraphAnalyzer::AnalyzeBlock(Block *b) {
  auto stop_trace = b->GetGraph()->getStopTraceAt();
  for (auto n : b->GetNodes()) {
    if (n->getType() == AbstractNode::Call && ((CallNode *)n)->getSubGraph()) {
      if (!AnalyzeCall((CallNode *)n)) {
        return false;
      }
      continue;
    }
    if (stop_trace && stop_trace->bci() == ((ValueNode *)n)->bci()) {
      return false;
    }
    if (!TryToCapture(n)) {
      b->GetGraph()->stopTraceAt(((InstrNode *)n)->bci(), StopTraceReason::kStopTraceDataDependsOnGraphOut);
      return false;
    }
  }
  return true;
}

bool GraphAnalyzer::AnalyzeRecusion(Graph *g) {
  if (!g->GetCFG().get()) {
    return true;  // empty graph
  }
  g->GetCFG()->ClearDeadBBEdges();
  Block *b = g->GetCFG()->GetFirstBB();
  auto stop_trace = g->getStopTraceAt();
  do {
    if (!AnalyzeBlock(b)) {
      return false;  // graph break;
    }
    if (b->succ_bbs().size() == 1) {
      Block *next = *b->succ_bbs().begin();
      if (next->pred_bbs().size() != 1) {
        MS_ASSERT(next->is_loop_head());
        return false;
      }
      MS_ASSERT(b == *next->pred_bbs().begin());
      b = next;
      continue;
    }
    break;  // return block or branch Block
  } while (true);
  // break at unsupport bytecode
  if (stop_trace && stop_trace->bci() <= b->instrs().back().bci()) {
    if (Utils::IsIfJump(stop_trace->getOpcode()) &&
        g->getStopTraceReason() != StopTraceReason::kStopTraceLoop_Unsupported) {
      g->stopTraceAt(stop_trace->bci(), StopTraceReason::kStopTraceIf_Unsupported);
    }
    return false;
  }
  // break at branch
  if (b && (b->GetJumpBB() || b->GetFallBB()) && !b->is_loop_head()) {
    g->stopTraceAt(b->instrs().back().bci(), StopTraceReason::kStopTraceIf_Unsupported);
    return false;
  }
  return true;
}

void GraphAnalyzer::CollectInputs() {
  auto &locals = GetCaptureInfo().escaped_locals;
  auto &values = GetCaptureInfo().captured_locals.values;
  auto &inputs = GetCaptureInfo().captured_locals.inputs;
  for (ValueNode *i : GetCaptureInfo().captured_locals.order) {
    for (auto input : i->getInputs()) {
      if (values.find(input) != values.end() || IsNonLocalValue(input)) {
        continue;
      }
      MS_EXCEPTION_IF_CHECK_FAIL(locals.find(input) != locals.end(), "check graph input");
      inputs.insert(input);
    }
  }
}

void GraphAnalyzer::Analyze() {
  const FrameStates &enter_frame = graph_->GetFrame(0);
  GetCaptureInfo().escaped_locals.insert(enter_frame.GetLocals().begin(), enter_frame.GetLocals().end());
  AnalyzeRecusion(graph_);
  if (!HasTensorOperation()) {
    CleanCapturedValue();
  }
  CollectInputs();
  // TODO: find block is branch
}

bool GraphAnalyzer::HasTensorOperation() const {
  bool has_tensor_cal = false;
  for (auto i : info_.captured_locals.values) {
    AObject::Type type = i->getVobj()->GetType();
    int op = i->getOpcode();
    if (type == AObject::kTypeTensor && !Utils::IsLoadOp(op)) {
      has_tensor_cal = true;
      break;
    }
  }
  return has_tensor_cal;
}

void GraphAnalyzer::CleanCapturedValue() {
  auto &locals = info_.escaped_locals;
  for (auto i : info_.captured_locals.order) {
    if (locals.find(i) == locals.end()) {
      locals.insert(i);
      info_.ordered_escaped_locals.emplace_back(i);
    }
  }
  info_.captured_locals.values.clear();
  info_.captured_locals.order.clear();
}

}  // namespace graph
}  // namespace jit
}  // namespace mindspore
