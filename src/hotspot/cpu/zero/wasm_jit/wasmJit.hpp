#ifndef CPU_ZERO_WASM_JIT_WASMJIT_HPP
#define CPU_ZERO_WASM_JIT_WASMJIT_HPP

#include "memory/allStatic.hpp"
#include "utilities/globalDefinitions.hpp"

class JavaThread;
class Method;

enum WasmCompileState : int32_t {
  WASM_STATE_UNCOMPILED = 0,
  WASM_STATE_QUEUED     = 1,
  WASM_STATE_COMPILED   = 2,
  WASM_STATE_EXCLUDED   = 3
};

// Uniform ABI (v1): (func (param $thread i32) (param $method i32) (param $args_ptr i32))
typedef void (*WasmJitEntryFn)(JavaThread* thread, Method* method, intptr_t* args_ptr);

class WasmJit : public AllStatic {
 public:
  static void initialize();
  static bool run_self_test();
  static bool compile_method(Method* method);
  static int32_t compile_batch(Method** methods, int32_t count);
  static int32_t resolve_entry_for_current_thread(int32_t jit_id);

  static void record_exclusion_method_props();
  static void record_invocation_compiled();
  static void record_invocation_excluded();
  static void record_invocation_uncompiled();
  static void print_telemetry();
};

#endif // CPU_ZERO_WASM_JIT_WASMJIT_HPP
