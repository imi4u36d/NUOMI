#pragma once

#include "nuomi/types.h"

#include <array>
#include <cstdint>
#include <memory>
#include <optional>
#include <string>
#include <unordered_map>
#include <variant>
#include <vector>

namespace nuomi {

enum class GGUFMetaType : uint32_t {
    UINT8   = 0,
    INT8    = 1,
    UINT16  = 2,
    INT16   = 3,
    UINT32  = 4,
    INT32   = 5,
    FLOAT32 = 6,
    BOOL    = 7,
    STRING  = 8,
    ARRAY   = 9,
    UINT64  = 10,
    INT64   = 11,
    FLOAT64 = 12,
};

struct GGUFMetaValue {
    GGUFMetaType type = GGUFMetaType::UINT32;
    GGUFMetaType elem_type = GGUFMetaType::UINT32; // when type == ARRAY

    // Scalar or array payload
    std::variant<
        uint64_t,
        int64_t,
        double,
        bool,
        std::string,
        std::vector<uint64_t>,
        std::vector<int64_t>,
        std::vector<double>,
        std::vector<bool>,
        std::vector<std::string>
    > data;

    uint64_t as_u64() const;
    int64_t  as_i64() const;
    double   as_f64() const;
    uint32_t as_u32() const { return static_cast<uint32_t>(as_u64()); }
    int32_t  as_i32() const { return static_cast<int32_t>(as_i64()); }
    float    as_f32() const { return static_cast<float>(as_f64()); }
    bool     as_bool() const;
    const std::string& as_str() const;
};

struct GGUFTensorInfo {
    std::string name;
    uint32_t ndims = 0;
    std::array<int64_t, 4> ne = {1, 1, 1, 1};
    GGMLType type = GGMLType::F32;
    uint64_t offset = 0;      // offset relative to data_offset in its owning file
    size_t   nbytes = 0;
    int      file_index = 0;  // index in GGUFModelFiles::files()
    const uint8_t* ptr = nullptr; // direct mmap pointer
};

class GGUFFile {
public:
    GGUFFile() = default;
    ~GGUFFile();

    GGUFFile(const GGUFFile&) = delete;
    GGUFFile& operator=(const GGUFFile&) = delete;
    GGUFFile(GGUFFile&& other) noexcept;
    GGUFFile& operator=(GGUFFile&& other) noexcept;

    static std::unique_ptr<GGUFFile> open(const std::string& path, int file_index = 0);

    const std::string& path() const { return path_; }
    uint32_t version() const { return version_; }
    uint32_t alignment() const { return alignment_; }
    size_t   file_size() const { return file_size_; }
    size_t   aligned_mmap_size() const { return aligned_size_; }
    uint64_t data_offset() const { return data_offset_; }
    const uint8_t* mmap_base() const { return base_; }

    const std::unordered_map<std::string, GGUFMetaValue>& meta() const { return meta_; }
    const std::vector<GGUFTensorInfo>& tensors() const { return tensors_; }
    const GGUFTensorInfo* find_tensor(const std::string& name) const;

    bool has_key(const std::string& key) const;
    const GGUFMetaValue* get_meta(const std::string& key) const;

private:
    void close();

    std::string path_;
    int fd_ = -1;
    uint8_t* base_ = nullptr;
    size_t file_size_ = 0;
    size_t aligned_size_ = 0;
    uint32_t version_ = 0;
    uint32_t alignment_ = 32;
    uint64_t data_offset_ = 0;
    std::unordered_map<std::string, GGUFMetaValue> meta_;
    std::vector<GGUFTensorInfo> tensors_;
    std::unordered_map<std::string, size_t> tensor_map_;
};

class GGUFModelFiles {
public:
    static std::unique_ptr<GGUFModelFiles> open(const std::string& model_path,
                                                const std::string& ple_path = "");

    const std::vector<std::unique_ptr<GGUFFile>>& files() const { return files_; }
    const GGUFFile& primary() const { return *files_.at(0); }
    const GGUFTensorInfo* find_tensor(const std::string& name) const;
    const GGUFTensorInfo& require_tensor(const std::string& name) const;
    std::vector<const GGUFTensorInfo*> all_tensors() const;

    bool has_key(const std::string& key) const;
    std::optional<uint32_t> get_u32(const std::string& key) const;
    std::optional<uint64_t> get_u64(const std::string& key) const;
    std::optional<int32_t>  get_i32(const std::string& key) const;
    std::optional<float>    get_f32(const std::string& key) const;
    std::optional<bool>     get_bool(const std::string& key) const;
    std::optional<std::string> get_str(const std::string& key) const;
    std::vector<uint32_t> get_u32_arr(const std::string& key) const;
    std::vector<uint64_t> get_u64_arr(const std::string& key) const;
    std::vector<int32_t>  get_i32_arr(const std::string& key) const;
    std::vector<float>    get_f32_arr(const std::string& key) const;
    std::vector<bool>     get_bool_arr(const std::string& key) const;
    std::vector<std::string> get_str_arr(const std::string& key) const;

    uint32_t require_u32(const std::string& key) const;
    float    require_f32(const std::string& key) const;
    std::string require_str(const std::string& key) const;

private:
    std::vector<std::unique_ptr<GGUFFile>> files_;
    std::unordered_map<std::string, const GGUFTensorInfo*> tensor_index_;
};

// GGUF v3 writer for synthetic test/benchmark models
class GGUFWriter {
public:
    explicit GGUFWriter(uint32_t alignment = 32) : alignment_(alignment) {}

    void add_u32(const std::string& k, uint32_t v);
    void add_i32(const std::string& k, int32_t v);
    void add_u64(const std::string& k, uint64_t v);
    void add_f32(const std::string& k, float v);
    void add_bool(const std::string& k, bool v);
    void add_str(const std::string& k, const std::string& v);
    void add_u32_arr(const std::string& k, const std::vector<uint32_t>& v);
    void add_u64_arr(const std::string& k, const std::vector<uint64_t>& v);
    void add_i32_arr(const std::string& k, const std::vector<int32_t>& v);
    void add_f32_arr(const std::string& k, const std::vector<float>& v);
    void add_bool_arr(const std::string& k, const std::vector<bool>& v);
    void add_str_arr(const std::string& k, const std::vector<std::string>& v);

    void add_tensor(const std::string& name, GGMLType type,
                    const std::vector<int64_t>& ne, std::vector<uint8_t> data);

    void write_to_file(const std::string& path) const;

private:
    struct KVEntry {
        std::string key;
        GGUFMetaValue val;
    };
    struct TensorEntry {
        std::string name;
        GGMLType type;
        std::vector<int64_t> ne;
        std::vector<uint8_t> data;
    };

    uint32_t alignment_ = 32;
    std::vector<KVEntry> kvs_;
    std::vector<TensorEntry> tensors_;
};

} // namespace nuomi
