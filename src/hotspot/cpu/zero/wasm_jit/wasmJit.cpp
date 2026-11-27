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

static const int32_t MAX_JIT_MODULES = 16384;
static WasmJitSlot g_jit_slots[MAX_JIT_MODULES];
static volatile int32_t g_next_jit_id = 1; // 1-based; 0 = not compiled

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
      Atomic::release_store(&method->_wasm_compile_state, (int32_t)WASM_STATE_EXCLUDED);
      continue;
    }

    WasmMethodIR ir(method);
    if (!ir.build()) {
      Atomic::release_store(&method->_wasm_compile_state, (int32_t)WASM_STATE_EXCLUDED);
      continue;
    }

    WasmByteBuffer code;
    WasmCodegen cg(ir, code);
    if (!WasmCfgStructurer::emit_cfg(ir, cg, code)) {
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
  static const WasmValType res_i32[1] = { WASM_TYPE_I32 };
  WasmFuncType func_types[7] = {
    { params0, 3, nullptr, 0 }, // 0: (i32, i32, i32) -> ()
    { params1, 1, nullptr, 0 }, // 1: (i32) -> ()
    { params2, 2, nullptr, 0 }, // 2: (i32, i32) -> ()
    { params2, 2, res_i32, 1 }, // 3: (i32, i32) -> i32
    { params0, 3, res_i32, 1 }, // 4: (i32, i32, i32) -> i32
    { params1, 1, res_i32, 1 }, // 5: (i32) -> i32
    { params5, 5, nullptr, 0 }  // 6: (i32, i32, i32, i32, i32) -> ()
  };
  enc.emit_type_section(func_types, 7);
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
    Atomic::release_store(&compiled_methods[0]->_wasm_compile_state, (int32_t)WASM_STATE_EXCLUDED);
    return 0;
  }

  int32_t base_jit_id = Atomic::add(&g_next_jit_id, k) - k;
  if (base_jit_id <= 0 || base_jit_id + k > MAX_JIT_MODULES) {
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
