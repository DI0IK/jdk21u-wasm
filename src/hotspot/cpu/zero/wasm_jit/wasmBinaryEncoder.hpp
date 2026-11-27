#ifndef CPU_ZERO_WASM_JIT_WASMBINARYENCODER_HPP
#define CPU_ZERO_WASM_JIT_WASMBINARYENCODER_HPP

#include <stdint.h>
#include <stddef.h>

enum WasmValType : uint8_t {
  WASM_TYPE_I32     = 0x7F,
  WASM_TYPE_I64     = 0x7E,
  WASM_TYPE_F32     = 0x7D,
  WASM_TYPE_F64     = 0x7C,
  WASM_TYPE_FUNCREF = 0x70,
  WASM_TYPE_VOID    = 0x40
};

enum WasmSectionId : uint8_t {
  WASM_SEC_TYPE     = 1,
  WASM_SEC_IMPORT   = 2,
  WASM_SEC_FUNCTION = 3,
  WASM_SEC_EXPORT   = 7,
  WASM_SEC_CODE     = 10
};

class WasmByteBuffer {
 private:
  uint8_t* _data;
  size_t   _size;
  size_t   _capacity;

  void ensure_capacity(size_t extra);

 public:
  WasmByteBuffer();
  ~WasmByteBuffer();

  WasmByteBuffer(const WasmByteBuffer&) = delete;
  WasmByteBuffer& operator=(const WasmByteBuffer&) = delete;

  void write_u8(uint8_t v);
  void write_u32_leb(uint32_t v);
  void write_s32_leb(int32_t v);
  void write_s64_leb(int64_t v);
  void write_f32(float v);
  void write_f64(double v);
  void write_bytes(const uint8_t* ptr, size_t len);
  void write_str(const char* str);

  const uint8_t* data() const { return _data; }
  size_t size() const { return _size; }
  void clear() { _size = 0; }
};

struct WasmFuncType {
  const WasmValType* params;
  uint32_t           num_params;
  const WasmValType* results;
  uint32_t           num_results;
};

struct WasmFuncImport {
  const char* module_name;
  const char* field_name;
  uint32_t    type_idx;
};

struct WasmLocalDecl {
  uint32_t    count;
  WasmValType type;
};

class WasmModuleEncoder {
 private:
  WasmByteBuffer _buf;

 public:
  WasmModuleEncoder() {}

  void emit_header();
  void emit_section(WasmSectionId id, const WasmByteBuffer& body);

  // Standard sections
  void emit_type_section(const WasmFuncType* types, uint32_t count);
  void emit_import_section(const WasmFuncImport* func_imports, uint32_t func_import_count);
  void emit_function_section(const uint32_t* type_indices, uint32_t count);
  void emit_export_section(const char* const* names, const uint32_t* func_indices, uint32_t count);

  // Encodes a single function body (locals + code + 0x0B end) into `out_body`
  static void encode_function_body(const WasmLocalDecl* locals, uint32_t local_decl_count,
                                   const uint8_t* code, size_t code_len,
                                   WasmByteBuffer& out_body);

  void emit_code_section(const WasmByteBuffer* bodies, uint32_t count);

  const uint8_t* data() const { return _buf.data(); }
  size_t size() const { return _buf.size(); }
};

#endif // CPU_ZERO_WASM_JIT_WASMBINARYENCODER_HPP
