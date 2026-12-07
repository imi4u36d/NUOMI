#include "nuomi/gguf.h"

#include <algorithm>
#include <cstdio>
#include <cstring>
#include <fcntl.h>
#include <filesystem>
#include <regex>
#include <stdexcept>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>

namespace nuomi {

namespace {

class BinReader {
public:
    BinReader(const uint8_t* ptr, size_t size) : ptr_(ptr), size_(size) {}

    size_t pos() const { return pos_; }
    size_t remaining() const { return size_ - pos_; }

    template <typename T>
    T read() {
        if (pos_ + sizeof(T) > size_) {
            throw std::runtime_error("GGUF unexpected EOF while reading primitive");
        }
        T val;
        std::memcpy(&val, ptr_ + pos_, sizeof(T));
        pos_ += sizeof(T);
        return val;
    }

    std::string read_string() {
        uint64_t len = read<uint64_t>();
        if (pos_ + len > size_) {
            throw std::runtime_error("GGUF unexpected EOF while reading string");
        }
        std::string s(reinterpret_cast<const char*>(ptr_ + pos_), static_cast<size_t>(len));
        pos_ += static_cast<size_t>(len);
        return s;
    }

private:
    const uint8_t* ptr_;
    size_t size_;
    size_t pos_ = 0;
};

template <typename T>
void write_prim(std::vector<uint8_t>& out, const T& v) {
    const size_t old = out.size();
    out.resize(old + sizeof(T));
    std::memcpy(out.data() + old, &v, sizeof(T));
}

void write_str(std::vector<uint8_t>& out, const std::string& s) {
    uint64_t len = static_cast<uint64_t>(s.size());
    write_prim(out, len);
    out.insert(out.end(), s.begin(), s.end());
}

size_t align_up(size_t x, size_t align) {
    return (x + align - 1) & ~(align - 1);
}

GGUFMetaValue read_meta_value(BinReader& r, GGUFMetaType type) {
    GGUFMetaValue mv;
    mv.type = type;
    switch (type) {
        case GGUFMetaType::UINT8:   mv.data = static_cast<uint64_t>(r.read<uint8_t>()); break;
        case GGUFMetaType::INT8:    mv.data = static_cast<int64_t>(r.read<int8_t>()); break;
        case GGUFMetaType::UINT16:  mv.data = static_cast<uint64_t>(r.read<uint16_t>()); break;
        case GGUFMetaType::INT16:   mv.data = static_cast<int64_t>(r.read<int16_t>()); break;
        case GGUFMetaType::UINT32:  mv.data = static_cast<uint64_t>(r.read<uint32_t>()); break;
        case GGUFMetaType::INT32:   mv.data = static_cast<int64_t>(r.read<int32_t>()); break;
        case GGUFMetaType::FLOAT32: mv.data = static_cast<double>(r.read<float>()); break;
        case GGUFMetaType::BOOL:    mv.data = (r.read<uint8_t>() != 0); break;
        case GGUFMetaType::STRING:  mv.data = r.read_string(); break;
        case GGUFMetaType::UINT64:  mv.data = r.read<uint64_t>(); break;
        case GGUFMetaType::INT64:   mv.data = r.read<int64_t>(); break;
        case GGUFMetaType::FLOAT64: mv.data = r.read<double>(); break;
        case GGUFMetaType::ARRAY: {
            auto et = static_cast<GGUFMetaType>(r.read<uint32_t>());
            uint64_t len = r.read<uint64_t>();
            mv.elem_type = et;
            switch (et) {
                case GGUFMetaType::UINT8:
                case GGUFMetaType::UINT16:
                case GGUFMetaType::UINT32:
                case GGUFMetaType::UINT64: {
                    std::vector<uint64_t> vec(len);
                    for (uint64_t i = 0; i < len; ++i) {
                        vec[i] = read_meta_value(r, et).as_u64();
                    }
                    mv.data = std::move(vec);
                    break;
                }
                case GGUFMetaType::INT8:
                case GGUFMetaType::INT16:
                case GGUFMetaType::INT32:
                case GGUFMetaType::INT64: {
                    std::vector<int64_t> vec(len);
                    for (uint64_t i = 0; i < len; ++i) {
                        vec[i] = read_meta_value(r, et).as_i64();
                    }
                    mv.data = std::move(vec);
                    break;
                }
                case GGUFMetaType::FLOAT32:
                case GGUFMetaType::FLOAT64: {
                    std::vector<double> vec(len);
                    for (uint64_t i = 0; i < len; ++i) {
                        vec[i] = read_meta_value(r, et).as_f64();
                    }
                    mv.data = std::move(vec);
                    break;
                }
                case GGUFMetaType::BOOL: {
                    std::vector<bool> vec(len);
                    for (uint64_t i = 0; i < len; ++i) {
                        vec[i] = (r.read<uint8_t>() != 0);
                    }
                    mv.data = std::move(vec);
                    break;
                }
                case GGUFMetaType::STRING: {
                    std::vector<std::string> vec(len);
                    for (uint64_t i = 0; i < len; ++i) {
                        vec[i] = r.read_string();
                    }
                    mv.data = std::move(vec);
                    break;
                }
                default:
                    throw std::runtime_error("Unsupported GGUF array element type");
            }
            break;
        }
        default:
            throw std::runtime_error("Unsupported GGUF metadata value type");
    }
    return mv;
}

} // namespace

uint64_t GGUFMetaValue::as_u64() const {
    if (std::holds_alternative<uint64_t>(data)) return std::get<uint64_t>(data);
    if (std::holds_alternative<int64_t>(data))  return static_cast<uint64_t>(std::get<int64_t>(data));
    throw std::runtime_error("GGUF meta value is not integer");
}

int64_t GGUFMetaValue::as_i64() const {
    if (std::holds_alternative<int64_t>(data))  return std::get<int64_t>(data);
    if (std::holds_alternative<uint64_t>(data)) return static_cast<int64_t>(std::get<uint64_t>(data));
    throw std::runtime_error("GGUF meta value is not integer");
}

double GGUFMetaValue::as_f64() const {
    if (std::holds_alternative<double>(data))   return std::get<double>(data);
    if (std::holds_alternative<uint64_t>(data)) return static_cast<double>(std::get<uint64_t>(data));
    if (std::holds_alternative<int64_t>(data))  return static_cast<double>(std::get<int64_t>(data));
    throw std::runtime_error("GGUF meta value is not float");
}

bool GGUFMetaValue::as_bool() const {
    if (std::holds_alternative<bool>(data)) return std::get<bool>(data);
    if (std::holds_alternative<uint64_t>(data)) return std::get<uint64_t>(data) != 0;
    throw std::runtime_error("GGUF meta value is not bool");
}

const std::string& GGUFMetaValue::as_str() const {
    if (std::holds_alternative<std::string>(data)) return std::get<std::string>(data);
    throw std::runtime_error("GGUF meta value is not string");
}

GGUFFile::~GGUFFile() { close(); }

GGUFFile::GGUFFile(GGUFFile&& other) noexcept
    : path_(std::move(other.path_)),
      fd_(other.fd_),
      base_(other.base_),
      file_size_(other.file_size_),
      aligned_size_(other.aligned_size_),
      version_(other.version_),
      alignment_(other.alignment_),
      data_offset_(other.data_offset_),
      meta_(std::move(other.meta_)),
      tensors_(std::move(other.tensors_)),
      tensor_map_(std::move(other.tensor_map_)) {
    other.fd_ = -1;
    other.base_ = nullptr;
    other.file_size_ = 0;
    other.aligned_size_ = 0;
}

GGUFFile& GGUFFile::operator=(GGUFFile&& other) noexcept {
    if (this != &other) {
        close();
        path_ = std::move(other.path_);
        fd_ = other.fd_;
        base_ = other.base_;
        file_size_ = other.file_size_;
        aligned_size_ = other.aligned_size_;
        version_ = other.version_;
        alignment_ = other.alignment_;
        data_offset_ = other.data_offset_;
        meta_ = std::move(other.meta_);
        tensors_ = std::move(other.tensors_);
        tensor_map_ = std::move(other.tensor_map_);
        other.fd_ = -1;
        other.base_ = nullptr;
        other.file_size_ = 0;
        other.aligned_size_ = 0;
    }
    return *this;
}

void GGUFFile::close() {
    if (base_ != nullptr && aligned_size_ > 0) {
        munmap(base_, aligned_size_);
    }
    base_ = nullptr;
    aligned_size_ = 0;
    if (fd_ >= 0) {
        ::close(fd_);
        fd_ = -1;
    }
}

std::unique_ptr<GGUFFile> GGUFFile::open(const std::string& path, int file_index) {
    int fd = ::open(path.c_str(), O_RDONLY);
    if (fd < 0) {
        throw std::runtime_error("Failed to open GGUF file: " + path);
    }
    struct stat st {};
    if (fstat(fd, &st) != 0) {
        ::close(fd);
        throw std::runtime_error("Failed to stat GGUF file: " + path);
    }
    const size_t file_size = static_cast<size_t>(st.st_size);
    if (file_size < 24) {
        ::close(fd);
        throw std::runtime_error("GGUF file too small: " + path);
    }
    const size_t page = static_cast<size_t>(getpagesize());
    const size_t aligned_size = align_up(file_size, page);

    void* mapped = mmap(nullptr, aligned_size, PROT_READ, MAP_PRIVATE, fd, 0);
    if (mapped == MAP_FAILED) {
        ::close(fd);
        throw std::runtime_error("Failed to mmap GGUF file: " + path);
    }

    auto f = std::make_unique<GGUFFile>();
    f->path_ = path;
    f->fd_ = fd;
    f->base_ = static_cast<uint8_t*>(mapped);
    f->file_size_ = file_size;
    f->aligned_size_ = aligned_size;

    BinReader r(f->base_, file_size);
    char magic[4];
    for (int i = 0; i < 4; ++i) magic[i] = static_cast<char>(r.read<uint8_t>());
    if (std::memcmp(magic, "GGUF", 4) != 0) {
        throw std::runtime_error("Invalid GGUF magic in " + path);
    }
    f->version_ = r.read<uint32_t>();
    if (f->version_ < 2 || f->version_ > 3) {
        throw std::runtime_error("Unsupported GGUF version in " + path);
    }

    const uint64_t n_tensors = r.read<uint64_t>();
    const uint64_t n_kv      = r.read<uint64_t>();

    f->meta_.reserve(static_cast<size_t>(n_kv));
    for (uint64_t i = 0; i < n_kv; ++i) {
        std::string key = r.read_string();
        auto vtype = static_cast<GGUFMetaType>(r.read<uint32_t>());
        f->meta_.emplace(std::move(key), read_meta_value(r, vtype));
    }

    if (const auto* al = f->get_meta("general.alignment")) {
        f->alignment_ = std::max<uint32_t>(1, al->as_u32());
    }

    f->tensors_.resize(static_cast<size_t>(n_tensors));
    f->tensor_map_.reserve(static_cast<size_t>(n_tensors));
    for (uint64_t i = 0; i < n_tensors; ++i) {
        GGUFTensorInfo info;
        info.name = r.read_string();
        info.ndims = r.read<uint32_t>();
        if (info.ndims == 0 || info.ndims > 4) {
            throw std::runtime_error("Unsupported tensor ndims for " + info.name);
        }
        for (uint32_t d = 0; d < info.ndims; ++d) {
            info.ne[d] = static_cast<int64_t>(r.read<uint64_t>());
        }
        info.type = static_cast<GGMLType>(r.read<uint32_t>());
        info.offset = r.read<uint64_t>();
        info.nbytes = ggml_nbytes(info.type, info.ne[0], info.ne[1], info.ne[2], info.ne[3]);
        info.file_index = file_index;
        f->tensors_[static_cast<size_t>(i)] = std::move(info);
    }

    f->data_offset_ = align_up(r.pos(), f->alignment_);
    for (size_t i = 0; i < f->tensors_.size(); ++i) {
        auto& t = f->tensors_[i];
        const size_t abs_off = static_cast<size_t>(f->data_offset_ + t.offset);
        if (abs_off + t.nbytes > f->file_size_) {
            throw std::runtime_error("Tensor data out of bounds in GGUF: " + t.name);
        }
        t.ptr = f->base_ + abs_off;
        f->tensor_map_.emplace(t.name, i);
    }

    if (file_size > (20ULL << 30) || f->find_tensor("per_layer_token_embd.weight") != nullptr) {
        madvise(mapped, file_size, MADV_RANDOM);
    }

    return f;
}

const GGUFTensorInfo* GGUFFile::find_tensor(const std::string& name) const {
    auto it = tensor_map_.find(name);
    if (it == tensor_map_.end()) return nullptr;
    return &tensors_[it->second];
}

bool GGUFFile::has_key(const std::string& key) const {
    return meta_.find(key) != meta_.end();
}

const GGUFMetaValue* GGUFFile::get_meta(const std::string& key) const {
    auto it = meta_.find(key);
    return it == meta_.end() ? nullptr : &it->second;
}

std::unique_ptr<GGUFModelFiles> GGUFModelFiles::open(const std::string& model_path,
                                                     const std::string& ple_path) {
    auto mf = std::make_unique<GGUFModelFiles>();
    auto primary = GGUFFile::open(model_path, 0);
    mf->files_.push_back(std::move(primary));

    // Check split files (e.g. -00001-of-00002.gguf -> -00002-of-00002.gguf)
    std::regex split_re(R"(^(.*-)(\d{5})-of-(\d{5})\.gguf$)");
    std::smatch m;
    if (std::regex_match(model_path, m, split_re)) {
        const int part_no = std::stoi(m[2].str());
        const int part_cnt = std::stoi(m[3].str());
        for (int p = 1; p <= part_cnt; ++p) {
            if (p == part_no) continue;
            char buf[64];
            std::snprintf(buf, sizeof(buf), "%05d-of-%05d.gguf", p, part_cnt);
            std::string sibling = m[1].str() + buf;
            if (std::filesystem::exists(sibling)) {
                int idx = static_cast<int>(mf->files_.size());
                mf->files_.push_back(GGUFFile::open(sibling, idx));
            }
        }
    }

    // Explicit --ple override takes precedence for per_layer_token_embd
    if (!ple_path.empty()) {
        int idx = static_cast<int>(mf->files_.size());
        mf->files_.push_back(GGUFFile::open(ple_path, idx));
    }

    for (const auto& f : mf->files_) {
        for (const auto& t : f->tensors()) {
            mf->tensor_index_[t.name] = &t; // later files (explicit --ple) override earlier if duplicated
        }
    }
    return mf;
}

const GGUFTensorInfo* GGUFModelFiles::find_tensor(const std::string& name) const {
    auto it = tensor_index_.find(name);
    return it == tensor_index_.end() ? nullptr : it->second;
}

const GGUFTensorInfo& GGUFModelFiles::require_tensor(const std::string& name) const {
    const auto* t = find_tensor(name);
    if (!t) {
        throw std::runtime_error("Missing required GGUF tensor: " + name);
    }
    return *t;
}

std::vector<const GGUFTensorInfo*> GGUFModelFiles::all_tensors() const {
    std::vector<const GGUFTensorInfo*> out;
    out.reserve(tensor_index_.size());
    for (const auto& kv : tensor_index_) out.push_back(kv.second);
    std::sort(out.begin(), out.end(), [](const GGUFTensorInfo* a, const GGUFTensorInfo* b) {
        return a->name < b->name;
    });
    return out;
}

bool GGUFModelFiles::has_key(const std::string& key) const {
    for (const auto& f : files_) {
        if (f->has_key(key)) return true;
    }
    return false;
}

std::optional<uint32_t> GGUFModelFiles::get_u32(const std::string& key) const {
    for (const auto& f : files_) {
        if (const auto* m = f->get_meta(key)) return m->as_u32();
    }
    return std::nullopt;
}

std::optional<uint64_t> GGUFModelFiles::get_u64(const std::string& key) const {
    for (const auto& f : files_) {
        if (const auto* m = f->get_meta(key)) return m->as_u64();
    }
    return std::nullopt;
}

std::optional<int32_t> GGUFModelFiles::get_i32(const std::string& key) const {
    for (const auto& f : files_) {
        if (const auto* m = f->get_meta(key)) return m->as_i32();
    }
    return std::nullopt;
}

std::optional<float> GGUFModelFiles::get_f32(const std::string& key) const {
    for (const auto& f : files_) {
        if (const auto* m = f->get_meta(key)) return m->as_f32();
    }
    return std::nullopt;
}

std::optional<bool> GGUFModelFiles::get_bool(const std::string& key) const {
    for (const auto& f : files_) {
        if (const auto* m = f->get_meta(key)) return m->as_bool();
    }
    return std::nullopt;
}

std::optional<std::string> GGUFModelFiles::get_str(const std::string& key) const {
    for (const auto& f : files_) {
        if (const auto* m = f->get_meta(key)) return m->as_str();
    }
    return std::nullopt;
}

std::vector<uint32_t> GGUFModelFiles::get_u32_arr(const std::string& key) const {
    for (const auto& f : files_) {
        if (const auto* m = f->get_meta(key)) {
            if (m->type != GGUFMetaType::ARRAY) {
                return {m->as_u32()};
            }
            if (std::holds_alternative<std::vector<uint64_t>>(m->data)) {
                const auto& src = std::get<std::vector<uint64_t>>(m->data);
                std::vector<uint32_t> dst(src.size());
                for (size_t i = 0; i < src.size(); ++i) dst[i] = static_cast<uint32_t>(src[i]);
                return dst;
            }
            if (std::holds_alternative<std::vector<int64_t>>(m->data)) {
                const auto& src = std::get<std::vector<int64_t>>(m->data);
                std::vector<uint32_t> dst(src.size());
                for (size_t i = 0; i < src.size(); ++i) dst[i] = static_cast<uint32_t>(src[i]);
                return dst;
            }
        }
    }
    return {};
}

std::vector<uint64_t> GGUFModelFiles::get_u64_arr(const std::string& key) const {
    for (const auto& f : files_) {
        if (const auto* m = f->get_meta(key)) {
            if (m->type != GGUFMetaType::ARRAY) return {m->as_u64()};
            if (std::holds_alternative<std::vector<uint64_t>>(m->data)) {
                return std::get<std::vector<uint64_t>>(m->data);
            }
            if (std::holds_alternative<std::vector<int64_t>>(m->data)) {
                const auto& src = std::get<std::vector<int64_t>>(m->data);
                std::vector<uint64_t> dst(src.size());
                for (size_t i = 0; i < src.size(); ++i) dst[i] = static_cast<uint64_t>(src[i]);
                return dst;
            }
        }
    }
    return {};
}

std::vector<int32_t> GGUFModelFiles::get_i32_arr(const std::string& key) const {
    for (const auto& f : files_) {
        if (const auto* m = f->get_meta(key)) {
            if (m->type != GGUFMetaType::ARRAY) return {m->as_i32()};
            if (std::holds_alternative<std::vector<int64_t>>(m->data)) {
                const auto& src = std::get<std::vector<int64_t>>(m->data);
                std::vector<int32_t> dst(src.size());
                for (size_t i = 0; i < src.size(); ++i) dst[i] = static_cast<int32_t>(src[i]);
                return dst;
            }
            if (std::holds_alternative<std::vector<uint64_t>>(m->data)) {
                const auto& src = std::get<std::vector<uint64_t>>(m->data);
                std::vector<int32_t> dst(src.size());
                for (size_t i = 0; i < src.size(); ++i) dst[i] = static_cast<int32_t>(src[i]);
                return dst;
            }
        }
    }
    return {};
}

std::vector<float> GGUFModelFiles::get_f32_arr(const std::string& key) const {
    for (const auto& f : files_) {
        if (const auto* m = f->get_meta(key)) {
            if (m->type != GGUFMetaType::ARRAY) return {m->as_f32()};
            if (std::holds_alternative<std::vector<double>>(m->data)) {
                const auto& src = std::get<std::vector<double>>(m->data);
                std::vector<float> dst(src.size());
                for (size_t i = 0; i < src.size(); ++i) dst[i] = static_cast<float>(src[i]);
                return dst;
            }
        }
    }
    return {};
}

std::vector<bool> GGUFModelFiles::get_bool_arr(const std::string& key) const {
    for (const auto& f : files_) {
        if (const auto* m = f->get_meta(key)) {
            if (m->type != GGUFMetaType::ARRAY) return {m->as_bool()};
            if (std::holds_alternative<std::vector<bool>>(m->data)) {
                return std::get<std::vector<bool>>(m->data);
            }
        }
    }
    return {};
}

std::vector<std::string> GGUFModelFiles::get_str_arr(const std::string& key) const {
    for (const auto& f : files_) {
        if (const auto* m = f->get_meta(key)) {
            if (m->type != GGUFMetaType::ARRAY) return {m->as_str()};
            if (std::holds_alternative<std::vector<std::string>>(m->data)) {
                return std::get<std::vector<std::string>>(m->data);
            }
        }
    }
    return {};
}

uint32_t GGUFModelFiles::require_u32(const std::string& key) const {
    auto v = get_u32(key);
    if (!v) throw std::runtime_error("Missing required GGUF uint32 key: " + key);
    return *v;
}

float GGUFModelFiles::require_f32(const std::string& key) const {
    auto v = get_f32(key);
    if (!v) throw std::runtime_error("Missing required GGUF float key: " + key);
    return *v;
}

std::string GGUFModelFiles::require_str(const std::string& key) const {
    auto v = get_str(key);
    if (!v) throw std::runtime_error("Missing required GGUF string key: " + key);
    return *v;
}

// ---------------- GGUFWriter ----------------

void GGUFWriter::add_u32(const std::string& k, uint32_t v) {
    GGUFMetaValue mv; mv.type = GGUFMetaType::UINT32; mv.data = static_cast<uint64_t>(v);
    kvs_.push_back({k, std::move(mv)});
}
void GGUFWriter::add_i32(const std::string& k, int32_t v) {
    GGUFMetaValue mv; mv.type = GGUFMetaType::INT32; mv.data = static_cast<int64_t>(v);
    kvs_.push_back({k, std::move(mv)});
}
void GGUFWriter::add_u64(const std::string& k, uint64_t v) {
    GGUFMetaValue mv; mv.type = GGUFMetaType::UINT64; mv.data = v;
    kvs_.push_back({k, std::move(mv)});
}
void GGUFWriter::add_f32(const std::string& k, float v) {
    GGUFMetaValue mv; mv.type = GGUFMetaType::FLOAT32; mv.data = static_cast<double>(v);
    kvs_.push_back({k, std::move(mv)});
}
void GGUFWriter::add_bool(const std::string& k, bool v) {
    GGUFMetaValue mv; mv.type = GGUFMetaType::BOOL; mv.data = v;
    kvs_.push_back({k, std::move(mv)});
}
void GGUFWriter::add_str(const std::string& k, const std::string& v) {
    GGUFMetaValue mv; mv.type = GGUFMetaType::STRING; mv.data = v;
    kvs_.push_back({k, std::move(mv)});
}
void GGUFWriter::add_u32_arr(const std::string& k, const std::vector<uint32_t>& v) {
    GGUFMetaValue mv; mv.type = GGUFMetaType::ARRAY; mv.elem_type = GGUFMetaType::UINT32;
    std::vector<uint64_t> tmp(v.begin(), v.end());
    mv.data = std::move(tmp);
    kvs_.push_back({k, std::move(mv)});
}
void GGUFWriter::add_u64_arr(const std::string& k, const std::vector<uint64_t>& v) {
    GGUFMetaValue mv; mv.type = GGUFMetaType::ARRAY; mv.elem_type = GGUFMetaType::UINT64;
    mv.data = v;
    kvs_.push_back({k, std::move(mv)});
}
void GGUFWriter::add_i32_arr(const std::string& k, const std::vector<int32_t>& v) {
    GGUFMetaValue mv; mv.type = GGUFMetaType::ARRAY; mv.elem_type = GGUFMetaType::INT32;
    std::vector<int64_t> tmp(v.begin(), v.end());
    mv.data = std::move(tmp);
    kvs_.push_back({k, std::move(mv)});
}
void GGUFWriter::add_f32_arr(const std::string& k, const std::vector<float>& v) {
    GGUFMetaValue mv; mv.type = GGUFMetaType::ARRAY; mv.elem_type = GGUFMetaType::FLOAT32;
    std::vector<double> tmp(v.begin(), v.end());
    mv.data = std::move(tmp);
    kvs_.push_back({k, std::move(mv)});
}
void GGUFWriter::add_bool_arr(const std::string& k, const std::vector<bool>& v) {
    GGUFMetaValue mv; mv.type = GGUFMetaType::ARRAY; mv.elem_type = GGUFMetaType::BOOL;
    mv.data = v;
    kvs_.push_back({k, std::move(mv)});
}
void GGUFWriter::add_str_arr(const std::string& k, const std::vector<std::string>& v) {
    GGUFMetaValue mv; mv.type = GGUFMetaType::ARRAY; mv.elem_type = GGUFMetaType::STRING;
    mv.data = v;
    kvs_.push_back({k, std::move(mv)});
}

void GGUFWriter::add_tensor(const std::string& name, GGMLType type,
                            const std::vector<int64_t>& ne, std::vector<uint8_t> data) {
    tensors_.push_back({name, type, ne, std::move(data)});
}

void GGUFWriter::write_to_file(const std::string& path) const {
    std::vector<uint8_t> hdr;
    hdr.reserve(65536);

    const char magic[4] = {'G', 'G', 'U', 'F'};
    hdr.insert(hdr.end(), magic, magic + 4);
    write_prim<uint32_t>(hdr, 3);
    write_prim<uint64_t>(hdr, tensors_.size());
    write_prim<uint64_t>(hdr, kvs_.size() + (alignment_ != 32 ? 1 : 0));

    auto write_kv = [&](const std::string& k, const GGUFMetaValue& mv) {
        write_str(hdr, k);
        write_prim<uint32_t>(hdr, static_cast<uint32_t>(mv.type));
        switch (mv.type) {
            case GGUFMetaType::UINT32:  write_prim<uint32_t>(hdr, mv.as_u32()); break;
            case GGUFMetaType::INT32:   write_prim<int32_t>(hdr, mv.as_i32()); break;
            case GGUFMetaType::UINT64:  write_prim<uint64_t>(hdr, mv.as_u64()); break;
            case GGUFMetaType::FLOAT32: write_prim<float>(hdr, mv.as_f32()); break;
            case GGUFMetaType::BOOL:    write_prim<uint8_t>(hdr, mv.as_bool() ? 1 : 0); break;
            case GGUFMetaType::STRING:  write_str(hdr, mv.as_str()); break;
            case GGUFMetaType::ARRAY: {
                write_prim<uint32_t>(hdr, static_cast<uint32_t>(mv.elem_type));
                switch (mv.elem_type) {
                    case GGUFMetaType::UINT32: {
                        const auto& vec = std::get<std::vector<uint64_t>>(mv.data);
                        write_prim<uint64_t>(hdr, vec.size());
                        for (uint64_t x : vec) write_prim<uint32_t>(hdr, static_cast<uint32_t>(x));
                        break;
                    }
                    case GGUFMetaType::UINT64: {
                        const auto& vec = std::get<std::vector<uint64_t>>(mv.data);
                        write_prim<uint64_t>(hdr, vec.size());
                        for (uint64_t x : vec) write_prim<uint64_t>(hdr, x);
                        break;
                    }
                    case GGUFMetaType::INT32: {
                        const auto& vec = std::get<std::vector<int64_t>>(mv.data);
                        write_prim<uint64_t>(hdr, vec.size());
                        for (int64_t x : vec) write_prim<int32_t>(hdr, static_cast<int32_t>(x));
                        break;
                    }
                    case GGUFMetaType::FLOAT32: {
                        const auto& vec = std::get<std::vector<double>>(mv.data);
                        write_prim<uint64_t>(hdr, vec.size());
                        for (double x : vec) write_prim<float>(hdr, static_cast<float>(x));
                        break;
                    }
                    case GGUFMetaType::BOOL: {
                        const auto& vec = std::get<std::vector<bool>>(mv.data);
                        write_prim<uint64_t>(hdr, vec.size());
                        for (bool x : vec) write_prim<uint8_t>(hdr, x ? 1 : 0);
                        break;
                    }
                    case GGUFMetaType::STRING: {
                        const auto& vec = std::get<std::vector<std::string>>(mv.data);
                        write_prim<uint64_t>(hdr, vec.size());
                        for (const auto& s : vec) write_str(hdr, s);
                        break;
                    }
                    default:
                        throw std::runtime_error("Unsupported array element in GGUFWriter");
                }
                break;
            }
            default:
                throw std::runtime_error("Unsupported KV type in GGUFWriter");
        }
    };

    for (const auto& kv : kvs_) {
        write_kv(kv.key, kv.val);
    }
    if (alignment_ != 32) {
        GGUFMetaValue mv; mv.type = GGUFMetaType::UINT32; mv.data = static_cast<uint64_t>(alignment_);
        write_kv("general.alignment", mv);
    }

    uint64_t cur_off = 0;
    for (const auto& t : tensors_) {
        write_str(hdr, t.name);
        write_prim<uint32_t>(hdr, static_cast<uint32_t>(t.ne.size()));
        for (int64_t d : t.ne) write_prim<uint64_t>(hdr, static_cast<uint64_t>(d));
        write_prim<uint32_t>(hdr, static_cast<uint32_t>(t.type));
        write_prim<uint64_t>(hdr, cur_off);
        cur_off = align_up(cur_off + t.data.size(), alignment_);
    }

    const size_t pad = align_up(hdr.size(), alignment_) - hdr.size();
    hdr.insert(hdr.end(), pad, 0);

    std::FILE* fp = std::fopen(path.c_str(), "wb");
    if (!fp) throw std::runtime_error("Failed to create GGUF file: " + path);
    std::fwrite(hdr.data(), 1, hdr.size(), fp);
    for (const auto& t : tensors_) {
        if (!t.data.empty()) {
            std::fwrite(t.data.data(), 1, t.data.size(), fp);
        }
        const size_t tpad = align_up(t.data.size(), alignment_) - t.data.size();
        for (size_t i = 0; i < tpad; ++i) std::fputc(0, fp);
    }
    std::fclose(fp);
}

} // namespace nuomi
