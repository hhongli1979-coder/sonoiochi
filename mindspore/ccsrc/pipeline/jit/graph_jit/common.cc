#include <iomanip>
#include "pipeline/jit/graph_jit/common.h"
#include "external.h"
#include "pipeline/jit/graph_jit/graph_compiler/parser/byte_code_parser.h"
#include "pipeline/jit/graph_jit/graph_compiler/cg/byte_code_generator.h"
#include "pipeline/jit/graph_jit/graph_compiler/inliner/func_inliner.h"
#include "utils/utils.h"
#include "graph_capture/code_gen.h"
#include "graph_capture/graph_build.h"
#include "graph_capture/graph_analyzer.h"
#include "graph_compiler/compiler.h"
#include "pipeline/jit/ps/pipeline.h"
#include "pipeline/pynative/pynative_utils.h"

namespace mindspore {
namespace jit {
namespace graph {

static Py_tss_t *tss = NULL;

static void addConfigToGuard(GraphJitConfig &c, OptGuardPtr guard);
static void addGuardForParam(PyFrameObject *f, OptGuardPtr guard);
static void addGradFlagForParam(bool grad_flag, OptGuardPtr guard);

// jit compiler initialize
static void ensureInitialize() {
  static bool init = false;
  if (init) {
    return;
  }
  init = true;
  if (tss == NULL) {
    tss = PyThread_tss_alloc();
    PyThread_tss_create(tss);
  }
}

void Tracebackes::PushInlineInfo(InlineInfo info) {
  const auto &it = inline_infos_.find(info.root_name_);
  if (it != inline_infos_.cend()) {
    it->second.push_back(info);
  } else {
    std::list<InlineInfo> inlines;
    inlines.push_back(info);
    inline_infos_.emplace(info.root_name_, inlines);
  }
}

static void PrintLabel(std::stringstream &os, std::string str, int distance = 30) {
  os << std::left << std::setw(distance) << str << ": ";
}

std::string Tracebackes::Dump(bool is_all) const {
  std::stringstream os;
  std::string cur_name = tbs_.empty() ? "" : tbs_.back().func_name_;
  if (is_all) {
    os << "*** Dump Traceback on [" << raw_func_info_name_ << "] ***\n";
  } else {
    os << "*** Dump ByteCode After Traceback on [" << cur_name << "] ***\n";
  }
  if (tbs_.empty()) {
    return os.str();
  }
  std::list<Tracebacke> candidates;
  if (is_all) {
    candidates = tbs_;
  } else {
    candidates.emplace_back(tbs_.back());  // last one traceback
  }
  // dump tracebace list head
  int name_length = FindMaxNameLength(candidates);
  os << std::left << std::setw(name_length) << "func_name:"
     << "  -->  " << std::left << std::setw(name_length) << "changed_func:" << std::left << std::setw(10)
     << "run_mode:" << std::left << std::setw(30) << "stop_trace:" << std::left << std::setw(10)
     << "code_size:" << std::endl;
  os << "--------------------------------------------------------------------------------------\n";
  // dump tracebace list content
  for (const auto &tb : candidates) {
    os << std::left << std::setw(name_length) << tb.func_name_ << "  -->  ";
    os << std::left << std::setw(name_length) << tb.changed_func_;
    if (tb.is_graph_mode_) {
      os << std::left << std::setw(10) << "[GRAPH]";
    } else {
      os << std::left << std::setw(10) << "PYNATIVE";
    }
    // dump stop trace reason
    auto it_trace = stop_trace_res_.find(tb.func_name_);
    if (it_trace != stop_trace_res_.cend()) {
      os << std::left << std::setw(30) << GetStopTraceReasonDesc(it_trace->second);
    } else {
      os << std::left << std::setw(30) << "unknown";
    }
    os << std::left << std::setw(10) << tb.code_size_ << " =====>\n";
    // dump inline info
    DumpInlineInfo(os, tb.func_name_);
  }
  os << "\n\n";
  if (is_all) {
    os << DumpSummary();
  }
  return os.str();
}

void Tracebackes::DumpInlineInfo(std::stringstream &os, std::string func_name) const {
  const auto &it = inline_infos_.find(func_name);
  if (it == inline_infos_.cend()) {
    return;
  }
  for (const auto &info : it->second) {
    std::string space((info.depth + 1) * 2, ' ');
    os << space << "| inline_info:" << GetInlineReasonDesc(info.res) << " line:" << info.line;
    if (!info.inline_name_.empty()) {
      os << " func_name:" << info.inline_name_;
    }
    if (info.res == InlineReason::kInline || info.res == InlineReason::kInlinePartial) {
      os << " code_size:" << info.code_size_;
    }
    os << "\n";
  }
}

std::string Tracebackes::DumpSummary() const {
  std::stringstream os;
  if (tbs_.empty()) {
    return os.str();
  }
  os << "*** Dump Summary on [" << raw_func_info_name_ << "] ***\n";
  PrintLabel(os, "traceback_num");
  os << tbs_.size() << "\n";

  std::array<int, kStopTrace_Raeson_Count> stop_trace_reason_array{0};
  std::array<int, kInline_Reason_Count> inline_reason_array{0};
  int graph_mode_num = 0;
  int raw_code_size = raw_code_size_;
  int pynative_code_size = 0;
  int graph_mode_code_size = 0;
  for (const auto &tb : tbs_) {
    if (tb.is_graph_mode_) {
      graph_mode_num++;
      graph_mode_code_size += tb.code_size_;
    } else {
      pynative_code_size += tb.code_size_;
    }
    auto it_trace = stop_trace_res_.find(tb.func_name_);
    if (it_trace != stop_trace_res_.cend()) {
      // count stop trace reason
      stop_trace_reason_array[it_trace->second]++;
    }
    const auto &it_inline = inline_infos_.find(tb.func_name_);
    if (it_inline == inline_infos_.cend()) {
      continue;
    }
    for (const auto &info : it_inline->second) {
      // count inline reason
      inline_reason_array[info.res]++;
      if (info.res == InlineReason::kInline || info.res == InlineReason::kInlinePartial) {
        raw_code_size += info.code_size_;
      }
    }
  }
  PrintLabel(os, "graph_mode_num");
  os << graph_mode_num << "\n";
  PrintLabel(os, "raw_code_size(+ inline)");
  os << raw_code_size << "\n";
  PrintLabel(os, "pynative_code_size");
  os << pynative_code_size << "\n";
  PrintLabel(os, "graph_mode_code_size");
  os << graph_mode_code_size << "\n";
  os << "----------stop_trace_reason----------\n";
  for (size_t i = 0; i < stop_trace_reason_array.size(); ++i) {
    PrintLabel(os, GetStopTraceReasonDesc(static_cast<StopTraceReason>(i)));
    os << stop_trace_reason_array[i] << "\n";
  }
  os << "----------inline_reason----------\n";
  for (size_t i = 0; i < inline_reason_array.size(); ++i) {
    PrintLabel(os, GetInlineReasonDesc(static_cast<InlineReason>(i)));
    os << inline_reason_array[i] << "\n";
  }
  os << "\n\n";
  return os.str();
}

int Tracebackes::FindMaxNameLength(const std::list<Tracebacke> &tbs) const {
  int max_lenght = 15;
  for (const auto &tb : tbs) {
    int len1 = tb.func_name_.length();
    int len2 = tb.changed_func_.length();
    max_lenght = std::max(max_lenght, std::max(len1, len2)) + 2;
  }
  max_lenght = std::min(max_lenght, 35);
  return max_lenght;
}

static void freeJitCompileResuts(void *jitCompileResults) {
  // maybe nullptr if other module use _PyEval_RequestCodeExtraIndex
  if (jitCompileResults == nullptr) {
    return;
  }
  // called after code object freed
  JitCompileResults *c = (JitCompileResults *)jitCompileResults;
  Py_XDECREF(c->compiled.callable);
  c->compiled.callable = nullptr;
  c->codehub.reset();
  MS_LOG(DEBUG) << __FUNCTION__ << " " << c;
  if (c->sub_routine) {
    delete c;
    return;
  }
  if (c->tbs != nullptr) {
    delete c->tbs;
    c->tbs = nullptr;
  }
  if (c->conf != nullptr) {
    delete c->conf;
    c->conf = nullptr;
  }
  delete c;
}

static JitCompileResults *allocJitCompileResuts() {
  JitCompileResults *c = new JitCompileResults();
  c->codehub = std::make_shared<OptCodeHub>();
  c->sub_routine = false;
  c->output_modified = false;
  return c;
}

JitCompileResults *getJitCompileResults(PyObject *code, bool alloc) {
  if (!PyCode_Check(code)) {
    return NULL;
  }
  Py_ssize_t index = (Py_ssize_t)PyThread_tss_get(tss);
  if (index == 0) {
    index = _PyEval_RequestCodeExtraIndex(freeJitCompileResuts);
    if (index == -1) {
      return NULL;
    }
    // ensure index is not 0
    PyThread_tss_set(tss, (void *)(index + 1));
  } else {
    index = index - 1;
  }

  JitCompileResults *c = NULL;
  if (!_PyCode_GetExtra(code, index, (void **)&c)) {
    if (c != NULL) {
      return c;
    }
    if (!alloc) {
      return NULL;
    }
    c = allocJitCompileResuts();
    if (c == NULL) {
      return NULL;
    }
    if (!_PyCode_SetExtra(code, index, c)) {
      MS_LOG(DEBUG) << "allocJitCompileResuts " << c << " for " << std::string(py::str(code));
      return c;
    }
    freeJitCompileResuts(c);
  }
  PyErr_Clear();
  return NULL;
}

static PyFrameObject *rebuildFrame(PyThreadState *tstate, PyCodeObject *co, PyFrameObject *f, PyObject *closure) {
  int argc = f->f_code->co_argcount + f->f_code->co_kwonlyargcount;
  MS_ASSERT(argc == co->co_argcount + co->co_kwonlyargcount);
  MS_ASSERT((f->f_code->co_flags & CO_VARARGS) == (co->co_flags & CO_VARARGS));
  MS_ASSERT((f->f_code->co_flags & CO_VARKEYWORDS) == (co->co_flags & CO_VARKEYWORDS));
  argc += (f->f_code->co_flags & CO_VARARGS) ? 1 : 0;
  argc += (f->f_code->co_flags & CO_VARKEYWORDS) ? 1 : 0;

  PyFrameObject *frame = PyFrame_New(tstate, co, f->f_globals, NULL);
  // copy arguments
  for (int i = 0; i < argc; i++) {
    Py_XINCREF(f->f_localsplus[i]);
    frame->f_localsplus[i] = f->f_localsplus[i];
  }
  // restore arguments from cell
  for (int i = 0; f->f_code->co_cell2arg != NULL && i < PyTuple_GET_SIZE(f->f_code->co_cellvars); ++i) {
    Py_ssize_t argi = f->f_code->co_cell2arg[i];
    if (argi != CO_CELL_NOT_AN_ARG) {
      f->f_localsplus[argi] = PyCell_GET(f->f_localsplus[f->f_code->co_nlocals + i]);
      Py_INCREF(f->f_localsplus[argi]);
    }
  }
  // new cell
  for (int i = 0; i < PyTuple_GET_SIZE(co->co_cellvars); ++i) {
    PyObject *cell;
    Py_ssize_t argi;
    if (co->co_cell2arg != NULL && co->co_cell2arg[i] != CO_CELL_NOT_AN_ARG) {
      argi = co->co_cell2arg[i];
      MS_EXCEPTION_IF_CHECK_FAIL(f->f_localsplus[argi], "Unbound local exception");
      cell = PyCell_New(f->f_localsplus[argi]);
    } else {
      cell = PyCell_New(NULL);
    }
    frame->f_localsplus[co->co_nlocals + i] = cell;
  }
  // assert expression
  if (closure != nullptr) {
    MS_ASSERT(PyTuple_Check(closure) && PyTuple_GET_SIZE(co->co_freevars) == PyTuple_GET_SIZE(closure));
  } else {
    MS_ASSERT(PyTuple_GET_SIZE(co->co_freevars) == PyTuple_GET_SIZE(f->f_code->co_freevars));
  }
  // copy closure
  for (int i = 0; i < PyTuple_GET_SIZE(co->co_freevars); ++i) {
    int a = f->f_code->co_nlocals + PyTuple_GET_SIZE(f->f_code->co_cellvars) + i;
    int b = co->co_nlocals + PyTuple_GET_SIZE(co->co_cellvars) + i;
    auto o = closure ? PyTuple_GET_ITEM(closure, i) : f->f_localsplus[a];
    Py_XINCREF(o);
    frame->f_localsplus[b] = o;
  }
  return frame;
}

static PyObject *getClosure(PyFrameObject *f) {
  int nfrees = PyTuple_GET_SIZE(f->f_code->co_freevars);
  if (!nfrees) {
    return nullptr;
  }
  PyObject *closure = PyTuple_New(nfrees);
  int idx = f->f_code->co_nlocals + PyTuple_GET_SIZE(f->f_code->co_cellvars);
  for (int i = 0; i < nfrees; ++i) {
    PyObject *o = f->f_localsplus[idx + i];
    Py_INCREF(o);
    PyTuple_SET_ITEM(closure, i, o);
  }
  return closure;
}

// preprocess before compile, split bytecode to sub-function
// return false if graph break
static bool graph_capture(PyThreadState *tstate, JitCompileResults *jcr, py::object &new_func, py::object &new_frame,
                          OptCodePtr &oc) {  // oc is output
  PyFrameObject *f = jcr->f;
  GraphJitConfig &conf = *jcr->conf;
  Tracebackes *tbs = jcr->tbs;
  GraphBuilder g(f);
  (void)g.buildGraph();
  MS_ASSERT(g.getGraph()->GetGuard().get());
  oc = g.getGraph()->GetGuard();

  GraphAnalyzer analyzer(g.getGraph());
  analyzer.Analyze();

  // dump DFG
  if (conf.getBoolConfig(GraphJitConfig::kPrintAfterAll)) {
    g.DumpDFG();
  }

  CodeGenerator cg(g.getGraph(), analyzer.GetCaptureInfo());
  bool is_graph_break = cg.tryToBreakGraphIfUnsupported();
  cg.CutoffBytecodesIfGraphBreak();

  PyCodeObject *newcode = cg.makeCodeObj();
  PyObject *newglobals = cg.getGlobals().ptr();
  PyObject *newclosure = cg.getClosure().inc_ref().ptr();
  new_func = py::reinterpret_steal<py::object>(PyFunction_New((PyObject *)newcode, newglobals));
  PyFunction_GET_CLOSURE(new_func.ptr()) = newclosure;
  Py_DECREF(newcode);
  // collect stop trace reason to traceback
  tbs->PushStopTraceRes(g.getGraph()->getCodeName(), g.getGraph()->getStopTraceReason());

  if (conf.getBoolConfig(GraphJitConfig::kPrintAfterAll)) {
    Utils::DisFuncObject(new_func.ptr());
    GRAGH_JIT_LOG_F("\n\n");
  }

  if (newglobals) {
    PyDict_SetItemString(newglobals, "__builtins__", f->f_builtins);
  } else {
    newglobals = f->f_globals;  // not used globals
  }
  AObject::aobject_mem_pool_.Clear(__FILE__, __LINE__);

  if (is_graph_break || (cg.isCodeChanged() && g.getGraph()->getStopTraceAt())) {
    // rebuild frame and continue to compile subgraph;
    // new_func is top graph that not compile
    return false;
  }

  auto tmp = rebuildFrame(tstate, newcode, f, PyFunction_GET_CLOSURE(new_func.ptr()));
  new_frame = py::reinterpret_steal<py::object>((PyObject *)tmp);
  // replace globals
  REPLACE_PY_MEMBER(tmp->f_globals, newglobals);
  return true;
}

static void CollectTraceBack(JitCompileResults *c, py::object &new_func, bool is_graph_mode) {
  auto *code = (PyCodeObject *)PyFunction_GET_CODE(new_func.ptr());
  std::string name = Utils::GetPyName(c->f->f_code->co_name);
  std::string changed_name = Utils::GetPyName(code->co_name);
  int code_size = (PyBytes_GET_SIZE(code->co_code)) / sizeof(_Py_CODEUNIT);
  c->tbs->PushTbs({name, changed_name, code_size, is_graph_mode});
}

bool MSJitCompile(PyThreadState *tstate, JitCompileResults *c) {
  MS_LOG(DEBUG) << "---" << __FUNCTION__ << " " << PyUnicode_AsUTF8(c->f->f_code->co_name) << "---";
  OptCodePtr oc;
  py::object new_frame, new_func;

  switch (c->stat) {
    case JitCompileResults::GRAPH_CALLABLE:
      Py_XDECREF(c->compiled.callable);
      c->compiled.callable = nullptr;
      c->stat = JitCompileResults::GRAPH_CANDIATE;
      /* fall-through */
    case JitCompileResults::GRAPH_CANDIATE:
      if (!graph_capture(tstate, c, new_func, new_frame, oc)) {
        MS_ASSERT(new_func.ptr()->ob_refcnt == 1);
        Py_INCREF(new_func.ptr());
        c->compiled.callable = new_func.ptr();
        c->stat = JitCompileResults::GRAPH_CALLABLE;
        CollectTraceBack(c, new_func, false);
        MS_LOG(DEBUG) << "---compiled break graph---";
        if (c->conf->getBoolConfig(GraphJitConfig::kEnableGuard)) {
          oc->SetPythonCallable(c->compiled.callable);
          addConfigToGuard(*c->conf, oc->GetGuard());
          addGuardForParam(c->f, oc->GetGuard());
          addGradFlagForParam(pynative::PyNativeExecutor::GetInstance()->grad_flag(), oc->GetGuard());
          if (c->conf->getBoolConfig(GraphJitConfig::kPrintGuard)) {
            GRAGH_JIT_LOG_F("Guard on %s by %s!\n",
                            py::cast<py::object>(c->f->f_code->co_name).cast<std::string>().c_str(),
                            oc->GetGuard()->GetDescript().c_str());
          } else {
            MS_LOG(DEBUG) << "Guard on " << py::cast<py::object>(c->f->f_code->co_name).cast<std::string>() << " by "
                          << oc->GetGuard()->GetDescript() << "!" << std::endl;
          }
        }
        if (c->conf->getBoolConfig(GraphJitConfig::kPrintAfterAll)) {
          GRAGH_JIT_LOG_F("%s\n", c->tbs->Dump().c_str());
        }
        return true;
      }
      c->stat = JitCompileResults::GRAPH_CAPTURED;
      break;
    case JitCompileResults::GRAPH_CAPTURED:
      new_func = py::reinterpret_steal<py::object>(PyFunction_New((PyObject *)c->f->f_code, c->f->f_globals));
      new_frame = py::cast<py::object>((PyObject *)c->f);
      PyFunction_GET_CLOSURE(new_func.ptr()) = getClosure(c->f);
      break;
    default:
      MS_ASSERT(false);
  }

  PyFrame_FastToLocals((PyFrameObject *)new_frame.ptr());

  if (c->func) {
    PyFunction_GET_MODULE(new_func.ptr()) = PyFunction_GET_MODULE(c->func);
    PyFunction_GET_DEFAULTS(new_func.ptr()) = PyFunction_GET_DEFAULTS(c->func);
    PyFunction_GET_KW_DEFAULTS(new_func.ptr()) = PyFunction_GET_KW_DEFAULTS(c->func);
    PyFunction_GET_ANNOTATIONS(new_func.ptr()) = PyFunction_GET_ANNOTATIONS(c->func);
    Py_XINCREF(PyFunction_GET_MODULE(c->func));
    Py_XINCREF(PyFunction_GET_DEFAULTS(c->func));
    Py_XINCREF(PyFunction_GET_KW_DEFAULTS(c->func));
    Py_XINCREF(PyFunction_GET_ANNOTATIONS(c->func));
  }

  c->stat = JitCompileResults::GRAPH_BUILDING;

  if (c->conf->getBoolConfig(GraphJitConfig::kEnableGuard)) {
    if (oc == nullptr) {
      OptOptionPtr opt = OptOption::CreateOptionByPoint(c);
      oc = c->codehub->AddOptTarget(opt);
      if (oc == nullptr) {
        MS_LOG(ERROR) << "Fail to add optimized code!" << std::endl;
      }
    }
    addConfigToGuard(*c->conf, oc->GetGuard());
    addGuardForParam(((PyFrameObject *)new_frame.ptr()), oc->GetGuard());
    addGradFlagForParam(pynative::PyNativeExecutor::GetInstance()->grad_flag(), oc->GetGuard());
    if (c->conf->getBoolConfig(GraphJitConfig::kPrintGuard)) {
      GRAGH_JIT_LOG_F(
        "Guard on %s by %s!\n",
        py::cast<py::object>(((PyFrameObject *)new_frame.ptr())->f_code->co_name).cast<std::string>().c_str(),
        oc->GetGuard()->GetDescript().c_str());
    } else {
      MS_LOG(DEBUG) << "Guard on "
                    << py::cast<py::object>(((PyFrameObject *)new_frame.ptr())->f_code->co_name).cast<std::string>()
                    << " by " << oc->GetGuard()->GetDescript() << "!" << std::endl;
    }
  }

  MS_ASSERT(new_func.ptr() && new_func.ptr()->ob_refcnt == 1);
  MS_ASSERT(c->compiled.callable == nullptr);
  MS_ASSERT(((PyFrameObject *)new_frame.ptr())->f_locals != nullptr);
  MS_ASSERT(((PyFrameObject *)new_frame.ptr())->f_globals == PyFunction_GET_GLOBALS(new_func.ptr()));

  std::string phase;
  if (c->conf->getBoolConfig(GraphJitConfig::kInterpretMode)) {
    if (new_frame.ptr() != (PyObject *)c->f) {
      c->compiled.callable = new_func.ptr();
      new_func.inc_ref();
    }
    CollectTraceBack(c, new_func, false);
  } else {
    CallableGraph callable;
    if (c->conf->getBoolConfig(GraphJitConfig::kEnableGuard)) {
      phase = py::cast<py::object>(((PyFrameObject *)new_frame.ptr())->f_code->co_filename).cast<std::string>() + "_" +
              std::to_string(((PyFrameObject *)new_frame.ptr())->f_code->co_firstlineno) + "_" +
              py::cast<py::object>(((PyFrameObject *)new_frame.ptr())->f_code->co_name).cast<std::string>() +
              oc->GetGuard()->GetDescript() + ".graph_jit";
      MS_LOG(DEBUG) << "Phase is " << phase << "!";
    }
    callable = mindspore::jit::graph::Compiler::Compile(*((PyFunctionObject *)new_func.ptr()),
                                                        *((PyFrameObject *)new_frame.ptr()), phase);
    auto executor = pipeline::GraphExecutorPy::GetInstance();
    MS_EXCEPTION_IF_NULL(executor);
    FuncGraphPtr ms_func_graph = executor->GetFuncGraph(phase);
    MS_EXCEPTION_IF_NULL(ms_func_graph);
    int mode = MsContext::GetInstance()->get_param<int>(MS_CTX_EXECUTION_MODE);
    c->output_modified = (mode == kGraphMode) && ms_func_graph->modify_output();
    const auto &grad_executor = mindspore::pynative::PyNativeAlgo::Common::GetPyNativeExecutor()->grad_executor();
    c->output_modified |= (mode == kPynativeMode) && grad_executor->grad_flag() && c->sub_routine;
    c->compiled.cFunc = callable;
    CollectTraceBack(c, new_func, true);
  }

  if (c->conf->getBoolConfig(GraphJitConfig::kEnableGuard)) {
    if (c->compiled.cFunc != nullptr || c->compiled.callable != nullptr) {
      if (c->compiled.cFunc != nullptr) {
        auto graph_executor = mindspore::pipeline::GraphExecutorPy::GetInstance();
        ReleaseFunc rFunc = nullptr;
        if (c->conf->getBoolConfig(GraphJitConfig::kAutoCleanCache)) {
          rFunc = [graph_executor, phase]() {
            if (graph_executor->HasCompiled(phase)) {
              py::str p(phase);
              py::set s;
              s.add(phase);
              py::object o = py::none();
              graph_executor->DelNetRes(o, s);
              MS_LOG(DEBUG) << "To release " << phase;
            }
          };
        }
        oc->SetNativeFunc(c->compiled.cFunc, rFunc);
        oc->SetPhase(phase);
      }
      if (c->compiled.callable != nullptr) {
        oc->SetPythonCallable(c->compiled.callable);
      }
    } else {
      c->codehub->DelOptTarget(oc->GetOption(), oc);
    }
  }

  // TODO: validate compilation ?
  c->stat = JitCompileResults::GRAPH_CALLABLE;
  MS_LOG(DEBUG) << "---compiled---";
  if (c->conf->getBoolConfig(GraphJitConfig::kPrintAfterAll)) {
    GRAGH_JIT_LOG_F("%s\n", c->tbs->Dump().c_str());
  }
  return true;
}

static bool checkGuard(JitCompileResults *c, PyFrameObject *f) {
  auto func = c->compiled.callable;
  bool validRes = c->compiled.cFunc ? true : (PyCallable_Check(func) || (func && PyCode_Check(func)));
  MS_LOG(DEBUG) << __FUNCTION__ << " " << c << (validRes ? ":true" : ":false");

  if (c->conf->getBoolConfig(GraphJitConfig::kEnableGuard)) {
    if (c->sub_routine && !c->conf->getBoolConfig(GraphJitConfig::kGuardSubRoutine)) {
      return validRes;
    }
    OptOptionPtr opt = OptOption::CreateOptionByPoint(c);
    OptCodeSet ocs = c->codehub->GetOptTarget(opt);
    if (ocs.size() == 0) {
      return false;
    }
    bool bPrintGuard = c->conf->getBoolConfig(GraphJitConfig::kPrintGuard);
    for (auto oc : ocs) {
      OptGuardPtr guard = oc->GetGuard();
      if (guard != NULL && guard->Check(f, bPrintGuard)) {
        c->compiled.cFunc = oc->GetNativeFunc();
        c->compiled.callable = oc->GetPythonCallable();
        return true;
      }
    }
    return false;
  } else {
    // TODO: check guard
    return validRes;
  }
}

static void addConfigToGuard(GraphJitConfig &c, OptGuardPtr guard) {
  std::map<std::string, bool> cfg;
  cfg[CFG_SPECIALIZE_INT_FLOAT] = c.getBoolConfig(GraphJitConfig::kGuardSpecializeIntFloat);
  cfg[CFG_SPECIALIZE_TENSOR] = c.getBoolConfig(GraphJitConfig::kGuardSpecializeTensor);
}

static void addGuardForParam(PyFrameObject *f, OptGuardPtr guard) {
  int argc = f->f_code->co_argcount + f->f_code->co_kwonlyargcount;
  PyTupleObject *vargs = NULL;
  PyDictObject *kwargs = NULL;
  if (f->f_code->co_flags & CO_VARARGS) {
    vargs = _PyTuple_CAST(f->f_localsplus[argc]);
  }
  if (f->f_code->co_flags & CO_VARKEYWORDS) {
    kwargs = (PyDictObject *)(f->f_localsplus[argc + (vargs ? 1 : 0)]);
  }
  for (int i = 0; i < argc; ++i) {
    RootTracePtr ptr = std::make_shared<RootTrace>(f->f_localsplus[i], mindspore::jit::graph::TraceType::Param, i);
    guard->GuardOn(ptr, mindspore::jit::graph::GuardLevel::GDeduce, false);
  }
  if (vargs != NULL) {
    RootTracePtr ptr =
      std::make_shared<RootTrace>(f->f_localsplus[argc], mindspore::jit::graph::TraceType::Param, argc);
    guard->GuardOn(ptr, mindspore::jit::graph::GuardLevel::GDeduce, false);
  }
  if (kwargs != NULL) {
    RootTracePtr ptr = std::make_shared<RootTrace>(f->f_localsplus[argc + (vargs ? 1 : 0)],
                                                   mindspore::jit::graph::TraceType::Param, argc + (vargs ? 1 : 0));
    guard->GuardOn(ptr, mindspore::jit::graph::GuardLevel::GDeduce, false);
  }
  for (int i = 0; f->f_code->co_cell2arg && i < PyTuple_GET_SIZE(f->f_code->co_cellvars); ++i) {
    Py_ssize_t arg = f->f_code->co_cell2arg[i];
    if (arg != CO_CELL_NOT_AN_ARG) {
      RootTracePtr ptr = std::make_shared<RootTrace>(
        f->f_localsplus[f->f_code->co_nlocals + i], mindspore::jit::graph::TraceType::Param, f->f_code->co_nlocals + i);
      guard->GuardOn(ptr, mindspore::jit::graph::GuardLevel::GDeduce, false);
    }
  }
}

static void addGradFlagForParam(bool grad_flag, OptGuardPtr guard) {
  CustomizedTracePtr ptr = std::make_shared<CustomizedTrace>(grad_flag ? Py_True : Py_False,
    [] (PTraceContext context) -> PyObject * {
      auto pynative_exec = pynative::PyNativeExecutor::GetInstance();
      PyObject *ret = pynative_exec->grad_flag() ? Py_True : Py_False;
      Py_INCREF(ret);
      return ret;
    },
    [grad_flag] () -> std::string {
      return std::string("{PyNativeExecutor::GetInstance()->grad_flag == ") + std::to_string(grad_flag) + std::string("}(type:") + std::to_string((int)TraceType::Customized) + std::string(")");
    });
  guard->GuardOn(ptr, mindspore::jit::graph::GuardLevel::GEqual, true);
}

static PyObject *MSJitCallCompiled(PyThreadState *tstate, PyFrameObject *f, JitCompileResults *c) {
  PyObject *res = NULL;
  int argc = f->f_code->co_argcount + f->f_code->co_kwonlyargcount;
  PyObject *vargs = NULL;
  PyObject *kwargs = NULL;
  if (f->f_code->co_flags & CO_VARARGS) {
    vargs = f->f_localsplus[argc];
  }
  if (f->f_code->co_flags & CO_VARKEYWORDS) {
    kwargs = f->f_localsplus[argc + (vargs ? 1 : 0)];
  }
  PyObject *args = PyTuple_New(argc + (vargs ? 1 : 0));
  if (args == NULL) {
    PyErr_SetString(PyExc_RuntimeError, "compiled function execute failed");
    return NULL;
  }
  for (int i = 0; i < argc; ++i) {
    PyObject *o = f->f_localsplus[i];
    Py_XINCREF(o);
    PyTuple_SET_ITEM(args, i, o);
  }
  if (vargs) {
    Py_XINCREF(vargs);
    PyTuple_SET_ITEM(args, argc, vargs);
  }
  for (int i = 0; f->f_code->co_cell2arg && i < PyTuple_GET_SIZE(f->f_code->co_cellvars); ++i) {
    PyObject *o;
    Py_ssize_t arg = f->f_code->co_cell2arg[i];
    if (arg != CO_CELL_NOT_AN_ARG) {
      o = f->f_localsplus[f->f_code->co_nlocals + i];
      o = PyCell_GET(o);
      Py_INCREF(o);
      PyTuple_SET_ITEM(args, arg, o);
    }
  }

  if (c->compiled.cFunc) {
    res = c->compiled.cFunc(args, kwargs);
    if (c->output_modified && PyTuple_CheckExact(res)) {
      REPLACE_PY_MEMBER(res, PyTuple_GET_ITEM(res, 0));
    }
  } else {
    PyCodeObject *co = nullptr;
    PyObject *closure = nullptr;
    if (PyCode_Check(c->compiled.callable)) {
      co = (PyCodeObject *)c->compiled.callable;
    } else if (PyFunction_Check(c->compiled.callable)) {
      REPLACE_PY_MEMBER(f->f_globals, PyFunction_GET_GLOBALS(c->compiled.callable));
      co = (PyCodeObject *)PyFunction_GET_CODE(c->compiled.callable);
      closure = PyFunction_GET_CLOSURE(c->compiled.callable);
    } else {
      MS_LOG(EXCEPTION) << "unkwon compile results error";
    }
    PyFrameObject *new_f = rebuildFrame(tstate, co, f, closure);
    res = _PyEval_EvalFrameDefault(tstate, new_f, 0);
    Py_XDECREF(new_f);
  }
  if (res == NULL && !PyErr_Occurred()) {
    PyErr_SetString(PyExc_RuntimeError, "compiled function execute failed");
  }
  Py_DECREF(args);
  // dump traceback
  if (c->conf->getBoolConfig(GraphJitConfig::kPrintTraceback) &&
      c->func != nullptr) {  // dump all traceback for the root function
    GRAGH_JIT_LOG_F("%s\n", c->tbs->Dump(true).c_str());
  }
  return res;
}

static PyObject *MSJitEvalFrame(PyThreadState *tstate, PyFrameObject *f, int exc) {
  PyObject *code = (PyObject *)f->f_code;
  JitCompileResults *c = NULL;
  Py_ssize_t index = (Py_ssize_t)PyThread_tss_get(tss);
  if (index && _PyCode_GetExtra(code, index - 1, (void **)&c)) {
    c = NULL;
    PyErr_Clear();
  }
  if (c && !exc && c->stat != JitCompileResults::NEVER_COMPILE) {
    c->f = f;
    switch (c->stat) {
      case JitCompileResults::GRAPH_CAPTURED:
        if (c->conf->getBoolConfig(GraphJitConfig::kInterpretMode)) {
          break;
        }
        // TODO: if it is compiled sub-graph, inline to root function
      case JitCompileResults::GRAPH_CANDIATE:
        if (!MSJitCompile(tstate, c)) {
          c->stat = JitCompileResults::NEVER_COMPILE;
          break;
        }
        c->f = nullptr;
      case JitCompileResults::GRAPH_CALLABLE:
        if (checkGuard(c, f)) {
          MS_LOG(DEBUG) << "Find guard success!";
          return MSJitCallCompiled(tstate, f, c);
        } else {
          if (!c->sub_routine) {
            MS_LOG(ERROR) << "Find guard fail in top routine!\n";
          } else {
            MS_LOG(DEBUG) << "Find guard fail!";
          }
          c->stat = JitCompileResults::GRAPH_CANDIATE;
          c->f = f;
          if (!MSJitCompile(tstate, c)) {
            c->stat = JitCompileResults::NEVER_COMPILE;
            break;
          }
          c->f = nullptr;
          if (c->stat == JitCompileResults::GRAPH_CALLABLE && checkGuard(c, f)) {
            MS_LOG(DEBUG) << "Find guard success1!";
            return MSJitCallCompiled(tstate, f, c);
          }
        }
        break;
      default:
        break;
    }
  }
  return _PyEval_EvalFrameDefault(tstate, f, exc);
}

}  // namespace graph
}  // namespace jit
}  // namespace mindspore

namespace mindspore {

using namespace mindspore::jit::graph;

py::bool_ graph_jit_enable() {
  PyInterpreterState *inter = PyInterpreterState_Main();
  _PyFrameEvalFunction prev = _PyInterpreterState_GetEvalFrameFunc(inter);
  if (prev != _PyEval_EvalFrameDefault) {
    return false;
  }
  ensureInitialize();
  _PyInterpreterState_SetEvalFrameFunc(inter, MSJitEvalFrame);
  return true;
}

py::bool_ graph_jit_disable() {
  PyInterpreterState *inter = PyInterpreterState_Main();
  _PyFrameEvalFunction prev = _PyInterpreterState_GetEvalFrameFunc(inter);
  if (prev != MSJitEvalFrame) {
    return false;
  }
  _PyInterpreterState_SetEvalFrameFunc(inter, _PyEval_EvalFrameDefault);
  return true;
}

// belowing code is used for debugging code generate, and will be remove soon
py::object test_graph_ir_code_gen(const py::object &func) {
  Utils::DisFuncObject(func.ptr());
  auto byteCodeParser = std::make_shared<ByteCodeParser>(func);
  ir::FunctionNodePtr func_node = byteCodeParser->Parse();
  auto inliner = std::make_shared<FuncInliner>(func_node);
  inliner->Run();
  auto func_obj = ByteCodeGenerator::GenFunction(func_node);
  Utils::DisFuncObject(func_obj.ptr());
  func_obj.inc_ref();
  return func_obj;
}

py::bool_ graph_jit_should_compile(const py::object &funcHandle, const py::object &tag) {
  ensureInitialize();
  PyObject *func = funcHandle.ptr();
  PyObject *code = NULL;
  if (PyFunction_Check(func)) {
    code = PyFunction_GET_CODE(func);
  } else if (PyMethod_Check(func)) {
    func = PyMethod_GET_FUNCTION(func);
    code = PyFunction_GET_CODE(func);
  } else {
    return false;
  }
  JitCompileResults *c = getJitCompileResults(code);
  if (c == NULL) {
    return false;
  }
  c->stat = JitCompileResults::GRAPH_CANDIATE;
  c->func = func;
  std::string raw_func_name = "";
  if (func != nullptr && PyFunction_Check(func)) {
    raw_func_name = Utils::GetPyName(((PyFunctionObject *)func)->func_name);
  }
  std::string raw_func_info_name = "";
  int raw_code_size = 0;
  if (code) {
    raw_func_info_name = py::str(code).cast<std::string>();
    raw_code_size = (PyBytes_GET_SIZE(((PyCodeObject *)code)->co_code)) / sizeof(_Py_CODEUNIT);
  }
  if (c->conf != nullptr) {
    delete c->conf;
  }
  if (c->tbs != nullptr) {
    delete c->tbs;
  }
  c->conf = new GraphJitConfig(tag);
  c->tbs = new Tracebackes(raw_func_name, raw_func_info_name, raw_code_size);
  c->sub_routine = false;
  return true;
}

}  // namespace mindspore
