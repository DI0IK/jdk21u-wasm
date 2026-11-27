#include "precompiled.hpp"
#include "wasm_jit/wasmLinker.hpp"

#ifdef __EMSCRIPTEN__
#include <emscripten.h>

EM_JS(int32_t, em_wasm_jit_link_module, (const uint8_t* bytes_ptr, int32_t len, int32_t* out_indices, int32_t fn_count), {
  try {
    const copy = new Uint8Array(len);
    copy.set(HEAPU8.subarray(bytes_ptr, bytes_ptr + len));
    const mod = new WebAssembly.Module(copy);
    const inst = new WebAssembly.Instance(mod, {
      env: {
        memory: wasmMemory,
        __indirect_function_table: wasmTable
      }
    });
    const baseIdx = wasmTable.grow(fn_count);
    for (let i = 0; i < fn_count; i++) {
      wasmTable.set(baseIdx + i, inst.exports["m" + i]);
      HEAP32[(out_indices >> 2) + i] = baseIdx + i;
    }
    return 1; // success
  } catch (e) {
    console.error("[WasmJIT] Module link failed:", e);
    return 0; // failure -> caller marks methods EXCLUDED
  }
});

extern "C" int32_t wasm_jit_link_module(const uint8_t* bytes_ptr, int32_t len, int32_t* out_indices, int32_t fn_count) {
  return em_wasm_jit_link_module(bytes_ptr, len, out_indices, fn_count);
}

#else

extern "C" int32_t wasm_jit_link_module(const uint8_t* bytes_ptr, int32_t len, int32_t* out_indices, int32_t fn_count) {
  return 0;
}

#endif
