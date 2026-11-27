#include "precompiled.hpp"
#include "runtime/interfaceSupport.inline.hpp"
#include "runtime/javaThread.hpp"
#include "runtime/safepointMechanism.inline.hpp"
#include "wasm_jit/wasmShadowStack.hpp"

extern "C" void wasm_safepoint_slowpath(JavaThread* thread) {
  if (thread == nullptr) return;
  bool set_anchor = (thread->top_zero_frame() != nullptr && !thread->has_last_Java_frame());
  if (set_anchor) {
    thread->set_last_Java_frame();
  }
  {
    ThreadInVMfromJava tvm(thread);
    SafepointMechanism::process_if_requested_with_exit_check(thread, true);
  }
  if (set_anchor) {
    thread->reset_last_Java_frame();
  }
}

int32_t WasmShadowStack::safepoint_slowpath_fn_idx() {
  return (int32_t)(uintptr_t)&wasm_safepoint_slowpath;
}
