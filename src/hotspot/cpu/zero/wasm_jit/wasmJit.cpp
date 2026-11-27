#include "precompiled.hpp"
#include "oops/method.inline.hpp"
#include "runtime/atomic.hpp"
#include "runtime/globals.hpp"
#include "runtime/handles.inline.hpp"
#include "runtime/interfaceSupport.inline.hpp"
#include "runtime/javaThread.hpp"
#include "runtime/mutex.hpp"
#include "runtime/mutexLocker.hpp"
#include "runtime/os.hpp"
#include "utilities/ostream.hpp"
#include "wasm_jit/wasmBinaryEncoder.hpp"
#include "wasm_jit/wasmCfgStructurer.hpp"
#include "wasm_jit/wasmCodegen.hpp"
#include "wasm_jit/wasmIR.hpp"
#include "wasm_jit/wasmJit.hpp"
#include "wasm_jit/wasmLinker.hpp"

#include <stdio.h>
#include <stdlib.h>
#include <string.h>

struct WasmCompiledBatch {
  uint8_t* bytes;
  int32_t  len;
  int32_t  fn_count;
  int32_t  base_jit_id;
};

struct WasmJitSlot {
  WasmCompiledBatch* batch;
  int32_t            export_idx;
};

static const int32_t MAX_JIT_MODULES = 131072;
static WasmJitSlot g_jit_slots[MAX_JIT_MODULES];
static volatile int32_t g_next_jit_id = 1; // 1-based; 0 = not compiled

struct WasmJitTelemetry {
  volatile int32_t compiled_total;
  volatile int32_t excl_method_props;
  volatile int32_t excl_ldc_string;
  volatile int32_t excl_ldc_class;
  volatile int32_t excl_ldc_dynamic;
  volatile int32_t excl_ldc_other;
  volatile int32_t excl_unresolved_field;
  volatile int32_t excl_unresolved_klass;
  volatile int32_t excl_unresolved_invoke;
  volatile int32_t excl_unresolved_indy;
  volatile int32_t excl_unsupported_opcode;
  volatile int32_t excl_invalid_bytecode;
  volatile int32_t excl_simulate_types;
  volatile int32_t excl_codegen;
  volatile int32_t excl_link_failed;
  volatile int32_t excl_max_modules;
  volatile int32_t excl_oom;
  volatile int32_t opcode_counts[256];
  volatile int64_t inv_compiled;
  volatile int64_t inv_excluded;
  volatile int64_t inv_uncompiled;
  volatile int32_t batch_events;
};
static WasmJitTelemetry g_telemetry = {};

void WasmJit::record_exclusion_method_props() { Atomic::inc(&g_telemetry.excl_method_props); }
void WasmJit::record_invocation_compiled()    { Atomic::inc(&g_telemetry.inv_compiled); }
void WasmJit::record_invocation_excluded()    { Atomic::inc(&g_telemetry.inv_excluded); }
void WasmJit::record_invocation_uncompiled()  { Atomic::inc(&g_telemetry.inv_uncompiled); }

static void record_ir_failure(WasmIRFailReason reason, uint8_t op) {
  switch (reason) {
    case WASM_IR_FAIL_LDC_STRING:        Atomic::inc(&g_telemetry.excl_ldc_string); break;
    case WASM_IR_FAIL_LDC_CLASS:         Atomic::inc(&g_telemetry.excl_ldc_class); break;
    case WASM_IR_FAIL_LDC_DYNAMIC:       Atomic::inc(&g_telemetry.excl_ldc_dynamic); break;
    case WASM_IR_FAIL_LDC_OTHER:         Atomic::inc(&g_telemetry.excl_ldc_other); break;
    case WASM_IR_FAIL_UNRESOLVED_FIELD:  Atomic::inc(&g_telemetry.excl_unresolved_field); break;
    case WASM_IR_FAIL_UNRESOLVED_KLASS:  Atomic::inc(&g_telemetry.excl_unresolved_klass); break;
    case WASM_IR_FAIL_UNRESOLVED_INVOKE: Atomic::inc(&g_telemetry.excl_unresolved_invoke); break;
    case WASM_IR_FAIL_UNRESOLVED_INDY:   Atomic::inc(&g_telemetry.excl_unresolved_indy); break;
    case WASM_IR_FAIL_UNSUPPORTED_OPCODE:
      Atomic::inc(&g_telemetry.excl_unsupported_opcode);
      Atomic::inc(&g_telemetry.opcode_counts[op]);
      break;
    case WASM_IR_FAIL_SIMULATE_TYPES:    Atomic::inc(&g_telemetry.excl_simulate_types); break;
    case WASM_IR_FAIL_OOM:               Atomic::inc(&g_telemetry.excl_oom); break;
    case WASM_IR_FAIL_INVALID_BYTECODE:
    default:                             Atomic::inc(&g_telemetry.excl_invalid_bytecode); break;
  }
}

void WasmJit::print_telemetry() {
  int32_t compiled   = Atomic::load(&g_telemetry.compiled_total);
  int32_t props      = Atomic::load(&g_telemetry.excl_method_props);
  int32_t ldc_str    = Atomic::load(&g_telemetry.excl_ldc_string);
  int32_t ldc_cls    = Atomic::load(&g_telemetry.excl_ldc_class);
  int32_t ldc_dyn    = Atomic::load(&g_telemetry.excl_ldc_dynamic);
  int32_t ldc_oth    = Atomic::load(&g_telemetry.excl_ldc_other);
  int32_t unres_fld  = Atomic::load(&g_telemetry.excl_unresolved_field);
  int32_t unres_kls  = Atomic::load(&g_telemetry.excl_unresolved_klass);
  int32_t unres_inv  = Atomic::load(&g_telemetry.excl_unresolved_invoke);
  int32_t unres_indy = Atomic::load(&g_telemetry.excl_unresolved_indy);
  int32_t unsup_op   = Atomic::load(&g_telemetry.excl_unsupported_opcode);
  int32_t inv_bc     = Atomic::load(&g_telemetry.excl_invalid_bytecode);
  int32_t sim_types  = Atomic::load(&g_telemetry.excl_simulate_types);
  int32_t codegen    = Atomic::load(&g_telemetry.excl_codegen);
  int32_t link_fail  = Atomic::load(&g_telemetry.excl_link_failed);
  int32_t max_mods   = Atomic::load(&g_telemetry.excl_max_modules);
  int32_t oom        = Atomic::load(&g_telemetry.excl_oom);
  int64_t inv_c      = Atomic::load(&g_telemetry.inv_compiled);
  int64_t inv_e      = Atomic::load(&g_telemetry.inv_excluded);
  int64_t inv_u      = Atomic::load(&g_telemetry.inv_uncompiled);

  int32_t total_excl = props + ldc_str + ldc_cls + ldc_dyn + ldc_oth +
                       unres_fld + unres_kls + unres_inv + unres_indy +
                       unsup_op + inv_bc + sim_types + codegen + link_fail + max_mods + oom;

  fprintf(stderr,
          "[WasmJIT Telemetry] compiled=%d excluded=%d (slots_used=%d/%d)\n"
          "  Exclusions: method_props=%d ldc(str=%d cls=%d dyn=%d oth=%d) "
          "unresolved(field=%d klass=%d invoke=%d indy=%d)\n"
          "  Exclusions: unsup_op=%d inv_bc=%d sim_types=%d codegen=%d link_fail=%d max_mods=%d oom=%d\n"
          "  Invocations: compiled=%lld excluded=%lld uncompiled=%lld\n",
          compiled, total_excl, Atomic::load(&g_next_jit_id) - 1, MAX_JIT_MODULES - 1,
          props, ldc_str, ldc_cls, ldc_dyn, ldc_oth,
          unres_fld, unres_kls, unres_inv, unres_indy,
          unsup_op, inv_bc, sim_types, codegen, link_fail, max_mods, oom,
          (long long)inv_c, (long long)inv_e, (long long)inv_u);

  if (unsup_op > 0) {
    int top_op[8];
    int32_t top_cnt[8];
    for (int i = 0; i < 8; i++) { top_op[i] = -1; top_cnt[i] = 0; }
    for (int op = 0; op < 256; op++) {
      int32_t c = Atomic::load(&g_telemetry.opcode_counts[op]);
      if (c <= 0) continue;
      for (int i = 0; i < 8; i++) {
        if (c > top_cnt[i]) {
          for (int j = 7; j > i; j--) { top_op[j] = top_op[j - 1]; top_cnt[j] = top_cnt[j - 1]; }
          top_op[i] = op;
          top_cnt[i] = c;
          break;
        }
      }
    }
    fprintf(stderr, "  Top unsupported opcodes:");
    for (int i = 0; i < 8 && top_op[i] >= 0; i++) {
      fprintf(stderr, " 0x%02x=%d", top_op[i], top_cnt[i]);
    }
    fprintf(stderr, "\n");
  }
  fflush(stderr);
}

static void wasm_jit_atexit_telemetry() {
  if (TraceWasmJit) {
    WasmJit::print_telemetry();
  }
}

// Per-pthread table index cache (each Emscripten pthread has its own wasmTable)
static __thread int32_t* tls_table_indices = nullptr;
static __thread int32_t  tls_table_cap = 0;

void WasmJit::initialize() {
  if (DisableWasmJit) {
    if (TraceWasmJit) {
      tty->print_cr("[WasmJIT] Disabled via -XX:+DisableWasmJit");
    }
    return;
  }

  bool ok = run_self_test();
  guarantee(ok, "WasmJit Phase 1 startup self-test failed");
  if (TraceWasmJit) {
    atexit(wasm_jit_atexit_telemetry);
  }
}

bool WasmJit::run_self_test() {
  WasmModuleEncoder enc;
  enc.emit_header();

  static const WasmValType params[3] = { WASM_TYPE_I32, WASM_TYPE_I32, WASM_TYPE_I32 };
  WasmFuncType func_type = { params, 3, nullptr, 0 };
  enc.emit_type_section(&func_type, 1);
  enc.emit_import_section(nullptr, 0);

  uint32_t type_indices[1] = { 0 };
  enc.emit_function_section(type_indices, 1);

  const char* export_names[1] = { "m0" };
  uint32_t export_func_indices[1] = { 0 };
  enc.emit_export_section(export_names, export_func_indices, 1);

  WasmByteBuffer code;
  code.write_u8(0x20); code.write_u32_leb(2);
  code.write_u8(0x41); code.write_s32_leb(42);
  code.write_u8(0x36); code.write_u32_leb(2); code.write_u32_leb(0);

  WasmByteBuffer body;
  WasmModuleEncoder::encode_function_body(nullptr, 0, code.data(), code.size(), body);
  enc.emit_code_section(&body, 1);

  int32_t table_idx = 0;
  int32_t linked = wasm_jit_link_module(enc.data(), (int32_t)enc.size(), &table_idx, 1);
  if (linked != 1 || table_idx == 0) {
    tty->print_cr("[WasmJIT] Self-test link failed (linked=%d, table_idx=%d)", linked, table_idx);
    return false;
  }

  intptr_t test_slot = 0;
  WasmJitEntryFn fn = reinterpret_cast<WasmJitEntryFn>(table_idx);
  fn(nullptr, nullptr, &test_slot);

  if (test_slot != 42) {
    tty->print_cr("[WasmJIT] Self-test call_indirect mismatch: expected 42, got %d", (int)test_slot);
    return false;
  }

  if (TraceWasmJit) {
    tty->print_cr("[WasmJIT] Phase 1 self-test PASSED (table_idx=%d, slot=%d)", table_idx, (int)test_slot);
  }
  return true;
}

static void ensure_tls_capacity(int32_t jit_id) {
  if (jit_id < tls_table_cap) return;
  int32_t new_cap = tls_table_cap == 0 ? 256 : tls_table_cap;
  while (new_cap <= jit_id) new_cap *= 2;
  int32_t* next = (int32_t*)os::realloc(tls_table_indices, (size_t)new_cap * sizeof(int32_t), mtCompiler);
  guarantee(next != nullptr, "WasmJit TLS cache OOM");
  memset(next + tls_table_cap, 0, (size_t)(new_cap - tls_table_cap) * sizeof(int32_t));
  tls_table_indices = next;
  tls_table_cap = new_cap;
}

int32_t WasmJit::resolve_entry_for_current_thread(int32_t jit_id) {
  if (jit_id <= 0 || jit_id >= MAX_JIT_MODULES) return 0;
  if (jit_id < tls_table_cap && tls_table_indices[jit_id] != 0) {
    return tls_table_indices[jit_id];
  }

  WasmCompiledBatch* batch = Atomic::load_acquire(&g_jit_slots[jit_id].batch);
  if (batch == nullptr || batch->bytes == nullptr || batch->len <= 0 || batch->fn_count <= 0) {
    return 0;
  }

  int32_t fn_count = batch->fn_count;
  int32_t stack_indices[32];
  int32_t* out_indices = (fn_count <= 32) ? stack_indices : (int32_t*)os::malloc((size_t)fn_count * sizeof(int32_t), mtCompiler);
  guarantee(out_indices != nullptr, "WasmJit indices OOM");

  int32_t linked = wasm_jit_link_module(batch->bytes, batch->len, out_indices, fn_count);
  if (linked != 1 || out_indices[0] == 0) {
    if (out_indices != stack_indices) os::free(out_indices);
    return 0;
  }

  ensure_tls_capacity(batch->base_jit_id + fn_count - 1);
  for (int32_t i = 0; i < fn_count; i++) {
    tls_table_indices[batch->base_jit_id + i] = out_indices[i];
  }

  int32_t res = tls_table_indices[jit_id];
  if (out_indices != stack_indices) os::free(out_indices);
  return res;
}

int32_t WasmJit::compile_batch(Method** methods, int32_t count) {
  if (DisableWasmJit || methods == nullptr || count <= 0) return 0;

  static const int32_t MAX_BATCH = 32;
  if (count > MAX_BATCH) count = MAX_BATCH;

  Method* compiled_methods[MAX_BATCH];
  WasmByteBuffer bodies[MAX_BATCH];
  uint32_t type_indices[MAX_BATCH];
  char export_name_buf[MAX_BATCH][8];
  const char* export_names[MAX_BATCH];
  uint32_t export_func_indices[MAX_BATCH];
  int32_t k = 0;

  for (int32_t i = 0; i < count; i++) {
    Method* method = methods[i];
    if (method == nullptr) continue;
    if (!WasmMethodIR::is_phase2_supported_method(method)) {
      record_exclusion_method_props();
      Atomic::release_store(&method->_wasm_compile_state, (int32_t)WASM_STATE_EXCLUDED);
      continue;
    }

    WasmMethodIR ir(method);
    if (!ir.build()) {
      WasmIRFailReason reason = ir.fail_reason();
      bool is_unresolved = (reason == WASM_IR_FAIL_UNRESOLVED_FIELD ||
                            reason == WASM_IR_FAIL_UNRESOLVED_KLASS ||
                            reason == WASM_IR_FAIL_UNRESOLVED_INVOKE ||
                            reason == WASM_IR_FAIL_UNRESOLVED_INDY);
      if (is_unresolved && method->_wasm_retry_count < 5) {
        method->_wasm_retry_count++;
        method->_wasm_invocation_count = 0;
        Atomic::release_store(&method->_wasm_compile_state, (int32_t)WASM_STATE_UNCOMPILED);
      } else {
        record_ir_failure(reason, ir.fail_opcode());
        Atomic::release_store(&method->_wasm_compile_state, (int32_t)WASM_STATE_EXCLUDED);
      }
      continue;
    }

    WasmByteBuffer code;
    WasmCodegen cg(ir, code);
    if (!WasmCfgStructurer::emit_cfg(ir, cg, code)) {
      Atomic::inc(&g_telemetry.excl_codegen);
      Atomic::release_store(&method->_wasm_compile_state, (int32_t)WASM_STATE_EXCLUDED);
      continue;
    }

    WasmModuleEncoder::encode_function_body(cg.local_decls(), cg.num_local_decls(),
                                            code.data(), code.size(), bodies[k]);
    compiled_methods[k] = method;
    type_indices[k] = 0;
    snprintf(export_name_buf[k], sizeof(export_name_buf[k]), "m%d", k);
    export_names[k] = export_name_buf[k];
    export_func_indices[k] = (uint32_t)k;
    k++;
  }

  if (k == 0) return 0;

  WasmModuleEncoder enc;
  enc.emit_header();

  static const WasmValType params0[3] = { WASM_TYPE_I32, WASM_TYPE_I32, WASM_TYPE_I32 };
  static const WasmValType params1[1] = { WASM_TYPE_I32 };
  static const WasmValType params2[2] = { WASM_TYPE_I32, WASM_TYPE_I32 };
  static const WasmValType params5[5] = { WASM_TYPE_I32, WASM_TYPE_I32, WASM_TYPE_I32, WASM_TYPE_I32, WASM_TYPE_I32 };
  static const WasmValType params_f2[2] = { WASM_TYPE_F32, WASM_TYPE_F32 };
  static const WasmValType params_d2[2] = { WASM_TYPE_F64, WASM_TYPE_F64 };
  static const WasmValType res_i32[1] = { WASM_TYPE_I32 };
  static const WasmValType res_f32[1] = { WASM_TYPE_F32 };
  static const WasmValType res_d64[1] = { WASM_TYPE_F64 };
  WasmFuncType func_types[9] = {
    { params0,   3, nullptr, 0 }, // 0: (i32, i32, i32) -> ()
    { params1,   1, nullptr, 0 }, // 1: (i32) -> ()
    { params2,   2, nullptr, 0 }, // 2: (i32, i32) -> ()
    { params2,   2, res_i32, 1 }, // 3: (i32, i32) -> i32
    { params0,   3, res_i32, 1 }, // 4: (i32, i32, i32) -> i32
    { params1,   1, res_i32, 1 }, // 5: (i32) -> i32
    { params5,   5, nullptr, 0 }, // 6: (i32, i32, i32, i32, i32) -> ()
    { params_f2, 2, res_f32, 1 }, // 7: (f32, f32) -> f32
    { params_d2, 2, res_d64, 1 }  // 8: (f64, f64) -> f64
  };
  enc.emit_type_section(func_types, 9);
  enc.emit_import_section(nullptr, 0);
  enc.emit_function_section(type_indices, (uint32_t)k);
  enc.emit_export_section(export_names, export_func_indices, (uint32_t)k);
  enc.emit_code_section(bodies, (uint32_t)k);

  int32_t table_indices[MAX_BATCH];
  memset(table_indices, 0, sizeof(table_indices));
  int32_t linked = 0;
  {
    Thread* cur = Thread::current_or_null();
    if (cur != nullptr && cur->is_Java_thread() && JavaThread::cast(cur)->thread_state() == _thread_in_vm) {
      ThreadToNativeFromVM ttn(JavaThread::cast(cur));
      linked = wasm_jit_link_module(enc.data(), (int32_t)enc.size(), table_indices, k);
    } else {
      linked = wasm_jit_link_module(enc.data(), (int32_t)enc.size(), table_indices, k);
    }
  }

  if (linked != 1 || table_indices[0] == 0) {
    if (k > 1) {
      int32_t ok_count = 0;
      for (int32_t i = 0; i < k; i++) {
        ok_count += compile_batch(&compiled_methods[i], 1);
      }
      return ok_count;
    }
    ResourceMark rm;
    fprintf(stderr, "[WasmJIT] Link failed for %s\n", compiled_methods[0]->name_and_sig_as_C_string());
    Atomic::inc(&g_telemetry.excl_link_failed);
    Atomic::release_store(&compiled_methods[0]->_wasm_compile_state, (int32_t)WASM_STATE_EXCLUDED);
    return 0;
  }

  int32_t base_jit_id = Atomic::add(&g_next_jit_id, k) - k;
  if (base_jit_id <= 0 || base_jit_id + k > MAX_JIT_MODULES) {
    Atomic::add(&g_telemetry.excl_max_modules, k);
    for (int32_t i = 0; i < k; i++) {
      Atomic::release_store(&compiled_methods[i]->_wasm_compile_state, (int32_t)WASM_STATE_EXCLUDED);
    }
    return 0;
  }

  uint8_t* stored_bytes = (uint8_t*)os::malloc(enc.size(), mtCompiler);
  guarantee(stored_bytes != nullptr, "WasmJit module store OOM");
  memcpy(stored_bytes, enc.data(), enc.size());

  WasmCompiledBatch* batch = (WasmCompiledBatch*)os::malloc(sizeof(WasmCompiledBatch), mtCompiler);
  guarantee(batch != nullptr, "WasmJit batch struct OOM");
  batch->bytes = stored_bytes;
  batch->len = (int32_t)enc.size();
  batch->fn_count = k;
  batch->base_jit_id = base_jit_id;

  ensure_tls_capacity(base_jit_id + k - 1);
  for (int32_t i = 0; i < k; i++) {
    int32_t jid = base_jit_id + i;
    g_jit_slots[jid].export_idx = i;
    Atomic::release_store(&g_jit_slots[jid].batch, batch);
    tls_table_indices[jid] = table_indices[i];

    Atomic::release_store(&compiled_methods[i]->_wasm_jit_entry, jid);
    Atomic::release_store(&compiled_methods[i]->_wasm_compile_state, (int32_t)WASM_STATE_COMPILED);

    if (TraceWasmJit) {
      ResourceMark rm;
      tty->print_cr("[WasmJIT] Compiled %s (batch=%d, wasm=%zu bytes, jit_id=%d, idx=%d)",
                    compiled_methods[i]->name_and_sig_as_C_string(), k, enc.size(), jid, table_indices[i]);
    }
  }
  Atomic::add(&g_telemetry.compiled_total, k);
  if (TraceWasmJit) {
    int32_t ev = Atomic::add(&g_telemetry.batch_events, 1, memory_order_relaxed);
    if ((ev % 50) == 0) {
      print_telemetry();
    }
  }
  return k;
}

bool WasmJit::compile_method(Method* method) {
  if (DisableWasmJit || method == nullptr) return false;

  int32_t state = Atomic::load_acquire(&method->_wasm_compile_state);
  if (state != WASM_STATE_UNCOMPILED) {
    return state == WASM_STATE_COMPILED;
  }

  if (Atomic::cmpxchg(&method->_wasm_compile_state, (int32_t)WASM_STATE_UNCOMPILED, (int32_t)WASM_STATE_QUEUED) != WASM_STATE_UNCOMPILED) {
    return false;
  }

  return compile_batch(&method, 1) == 1;
}
