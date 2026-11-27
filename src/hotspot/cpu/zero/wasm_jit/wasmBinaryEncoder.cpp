#include "precompiled.hpp"
#include "runtime/os.hpp"
#include "wasm_jit/wasmBinaryEncoder.hpp"

#include <string.h>

WasmByteBuffer::WasmByteBuffer() : _data(nullptr), _size(0), _capacity(0) {}

WasmByteBuffer::~WasmByteBuffer() {
  if (_data != nullptr) {
    os::free(_data);
    _data = nullptr;
  }
}

void WasmByteBuffer::ensure_capacity(size_t extra) {
  size_t needed = _size + extra;
  if (needed <= _capacity) {
    return;
  }
  size_t new_cap = _capacity == 0 ? 256 : _capacity;
  while (new_cap < needed) {
    new_cap *= 2;
  }
  uint8_t* next = (uint8_t*)os::realloc(_data, new_cap, mtCompiler);
  guarantee(next != nullptr, "WasmByteBuffer OOM");
  _data = next;
  _capacity = new_cap;
}

void WasmByteBuffer::write_u8(uint8_t v) {
  ensure_capacity(1);
  _data[_size++] = v;
}

void WasmByteBuffer::write_u32_leb(uint32_t v) {
  do {
    uint8_t byte = v & 0x7F;
    v >>= 7;
    if (v != 0) {
      byte |= 0x80;
    }
    write_u8(byte);
  } while (v != 0);
}

void WasmByteBuffer::write_s32_leb(int32_t v) {
  bool more = true;
  while (more) {
    uint8_t byte = v & 0x7F;
    v >>= 7;
    bool sign_bit = (byte & 0x40) != 0;
    if ((v == 0 && !sign_bit) || (v == -1 && sign_bit)) {
      more = false;
    } else {
      byte |= 0x80;
    }
    write_u8(byte);
  }
}

void WasmByteBuffer::write_s64_leb(int64_t v) {
  bool more = true;
  while (more) {
    uint8_t byte = v & 0x7F;
    v >>= 7;
    bool sign_bit = (byte & 0x40) != 0;
    if ((v == 0 && !sign_bit) || (v == -1 && sign_bit)) {
      more = false;
    } else {
      byte |= 0x80;
    }
    write_u8(byte);
  }
}

void WasmByteBuffer::write_f32(float v) {
  uint8_t bytes[4];
  memcpy(bytes, &v, 4);
  write_bytes(bytes, 4);
}

void WasmByteBuffer::write_f64(double v) {
  uint8_t bytes[8];
  memcpy(bytes, &v, 8);
  write_bytes(bytes, 8);
}

void WasmByteBuffer::write_bytes(const uint8_t* ptr, size_t len) {
  if (len == 0) return;
  ensure_capacity(len);
  memcpy(_data + _size, ptr, len);
  _size += len;
}

void WasmByteBuffer::write_str(const char* str) {
  uint32_t len = (uint32_t)strlen(str);
  write_u32_leb(len);
  write_bytes((const uint8_t*)str, len);
}

void WasmModuleEncoder::emit_header() {
  static const uint8_t header[8] = { 0x00, 'a', 's', 'm', 0x01, 0x00, 0x00, 0x00 };
  _buf.write_bytes(header, sizeof(header));
}

void WasmModuleEncoder::emit_section(WasmSectionId id, const WasmByteBuffer& body) {
  _buf.write_u8((uint8_t)id);
  _buf.write_u32_leb((uint32_t)body.size());
  _buf.write_bytes(body.data(), body.size());
}

void WasmModuleEncoder::emit_type_section(const WasmFuncType* types, uint32_t count) {
  WasmByteBuffer sec;
  sec.write_u32_leb(count);
  for (uint32_t i = 0; i < count; i++) {
    sec.write_u8(0x60); // functype
    sec.write_u32_leb(types[i].num_params);
    for (uint32_t p = 0; p < types[i].num_params; p++) {
      sec.write_u8((uint8_t)types[i].params[p]);
    }
    sec.write_u32_leb(types[i].num_results);
    for (uint32_t r = 0; r < types[i].num_results; r++) {
      sec.write_u8((uint8_t)types[i].results[r]);
    }
  }
  emit_section(WASM_SEC_TYPE, sec);
}

void WasmModuleEncoder::emit_import_section(const WasmFuncImport* func_imports, uint32_t func_import_count) {
  WasmByteBuffer sec;
  uint32_t total_imports = 2 + func_import_count; // memory + __indirect_function_table + helpers
  sec.write_u32_leb(total_imports);

  // 1. (import "env" "memory" (memory ...))
  sec.write_str("env");
  sec.write_str("memory");
  sec.write_u8(0x02); // mem
#ifdef __EMSCRIPTEN_PTHREADS__
  sec.write_u8(0x03); // shared + has_max
  sec.write_u32_leb(1);
  sec.write_u32_leb(65536);
#else
  sec.write_u8(0x00); // min only
  sec.write_u32_leb(1);
#endif

  // 2. (import "env" "__indirect_function_table" (table 0 funcref))
  sec.write_str("env");
  sec.write_str("__indirect_function_table");
  sec.write_u8(0x01); // table
  sec.write_u8((uint8_t)WASM_TYPE_FUNCREF);
  sec.write_u8(0x00); // min only
  sec.write_u32_leb(0);

  // 3. Optional helper function imports
  for (uint32_t i = 0; i < func_import_count; i++) {
    sec.write_str(func_imports[i].module_name);
    sec.write_str(func_imports[i].field_name);
    sec.write_u8(0x00); // func
    sec.write_u32_leb(func_imports[i].type_idx);
  }

  emit_section(WASM_SEC_IMPORT, sec);
}

void WasmModuleEncoder::emit_function_section(const uint32_t* type_indices, uint32_t count) {
  WasmByteBuffer sec;
  sec.write_u32_leb(count);
  for (uint32_t i = 0; i < count; i++) {
    sec.write_u32_leb(type_indices[i]);
  }
  emit_section(WASM_SEC_FUNCTION, sec);
}

void WasmModuleEncoder::emit_export_section(const char* const* names, const uint32_t* func_indices, uint32_t count) {
  WasmByteBuffer sec;
  sec.write_u32_leb(count);
  for (uint32_t i = 0; i < count; i++) {
    sec.write_str(names[i]);
    sec.write_u8(0x00); // func
    sec.write_u32_leb(func_indices[i]);
  }
  emit_section(WASM_SEC_EXPORT, sec);
}

void WasmModuleEncoder::encode_function_body(const WasmLocalDecl* locals, uint32_t local_decl_count,
                                             const uint8_t* code, size_t code_len,
                                             WasmByteBuffer& out_body) {
  out_body.clear();
  out_body.write_u32_leb(local_decl_count);
  for (uint32_t i = 0; i < local_decl_count; i++) {
    out_body.write_u32_leb(locals[i].count);
    out_body.write_u8((uint8_t)locals[i].type);
  }
  out_body.write_bytes(code, code_len);
  out_body.write_u8(0x0B); // end
}

void WasmModuleEncoder::emit_code_section(const WasmByteBuffer* bodies, uint32_t count) {
  WasmByteBuffer sec;
  sec.write_u32_leb(count);
  for (uint32_t i = 0; i < count; i++) {
    sec.write_u32_leb((uint32_t)bodies[i].size());
    sec.write_bytes(bodies[i].data(), bodies[i].size());
  }
  emit_section(WASM_SEC_CODE, sec);
}
