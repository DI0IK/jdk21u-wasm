#ifndef CPU_ZERO_WASM_JIT_WASMRUNTIMEHELPERS_HPP
#define CPU_ZERO_WASM_JIT_WASMRUNTIMEHELPERS_HPP

#include <stdint.h>

class ConstantPoolCacheEntry;
class InstanceKlass;
class JavaThread;
class Klass;
class Method;
class oopDesc;

struct WasmICSlot {
  Klass*  cached_klass;
  Method* cached_method;
  int32_t cached_jit_id;
};

extern "C" {
  void     wasm_throw_npe(JavaThread* thread);
  void     wasm_throw_aioobe(JavaThread* thread, int32_t index);
  int32_t  wasm_aastore_check(JavaThread* thread, oopDesc* array_oop, oopDesc* value_oop);
  void     wasm_initialize_klass(JavaThread* thread, InstanceKlass* klass);
  oopDesc* wasm_new_slowpath(JavaThread* thread, InstanceKlass* klass);
  oopDesc* wasm_newarray_slowpath(JavaThread* thread, int32_t atype, int32_t length);
  oopDesc* wasm_anewarray_slowpath(JavaThread* thread, Klass* elem_klass, int32_t length);
  int32_t  wasm_instanceof(oopDesc* obj, Klass* target_klass);
  int32_t  wasm_checkcast(JavaThread* thread, oopDesc* obj, Klass* target_klass);

  // Phase 5 helpers
  void     wasm_call_interpreter(JavaThread* thread, Method* target_method);
  int32_t  wasm_resolve_jit_entry(int32_t jit_id);
  void     wasm_ic_miss_handler(JavaThread* thread, WasmICSlot* ic_slot, oopDesc* receiver,
                                ConstantPoolCacheEntry* ce, int32_t op);
  void     wasm_invoke_dynamic(JavaThread* thread, Method* caller, uint32_t bci);
  int32_t  wasm_match_exception_handler(JavaThread* thread, Method* caller, uint32_t bci);
  void     wasm_clear_pending_exception(JavaThread* thread);
  void     wasm_athrow(JavaThread* thread, oopDesc* exc);
  void     wasm_monitorenter(JavaThread* thread, oopDesc* obj);
  void     wasm_monitorexit(JavaThread* thread, oopDesc* obj);
  float    wasm_frem(float a, float b);
  double   wasm_drem(double a, double b);
}

class WasmRuntimeHelpers {
 public:
  static int32_t throw_npe_idx();
  static int32_t throw_aioobe_idx();
  static int32_t aastore_check_idx();
  static int32_t initialize_klass_idx();
  static int32_t new_slowpath_idx();
  static int32_t newarray_slowpath_idx();
  static int32_t anewarray_slowpath_idx();
  static int32_t instanceof_idx();
  static int32_t checkcast_idx();

  static int32_t call_interpreter_idx();
  static int32_t resolve_jit_entry_idx();
  static int32_t ic_miss_handler_idx();
  static int32_t invoke_dynamic_idx();
  static int32_t match_exception_handler_idx();
  static int32_t clear_pending_exception_idx();
  static int32_t athrow_idx();
  static int32_t monitorenter_idx();
  static int32_t monitorexit_idx();
  static int32_t frem_idx();
  static int32_t drem_idx();

  static uintptr_t card_table_base();
  static uint32_t  card_shift();
  static uint8_t   dirty_card_val();
};

#endif // CPU_ZERO_WASM_JIT_WASMRUNTIMEHELPERS_HPP
