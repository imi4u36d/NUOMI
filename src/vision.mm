#import <CoreGraphics/CoreGraphics.h>
#import <Foundation/Foundation.h>
#import <ImageIO/ImageIO.h>

#include "nuomi/quant.h"
#include "nuomi/vision.h"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <stdexcept>

namespace nuomi {

namespace {

MetalBufferView make_view(const GGUFFile& f, const std::shared_ptr<MetalBuffer>& buf, const std::string& name,
                          GGMLType* out_type = nullptr) {
    const auto* t = f.find_tensor(name);
    if (!t) throw std::runtime_error("Missing mmproj tensor: " + name);
    if (out_type) *out_type = t->type;
    return MetalBufferView{buf.get(), static_cast<size_t>(t->ptr - f.mmap_base())};
}

std::vector<float> load_f32_tensor(const GGUFFile& f, const std::string& name) {
    const auto* t = f.find_tensor(name);
    if (!t) throw std::runtime_error("Missing mmproj tensor: " + name);
    int64_t ne = t->ne[0] * t->ne[1] * t->ne[2] * t->ne[3];
    std::vector<float> out(static_cast<size_t>(ne));
    if (t->type == GGMLType::F32) {
        std::memcpy(out.data(), t->ptr, out.size() * sizeof(float));
    } else {
        int64_t nr = t->ne[1] * t->ne[2] * t->ne[3];
        size_t rb = ggml_row_size(t->type, t->ne[0]);
        for (int64_t r = 0; r < nr; ++r) {
            dequantize_row(t->type, t->ptr + static_cast<size_t>(r) * rb, out.data() + static_cast<size_t>(r) * t->ne[0], t->ne[0]);
        }
    }
    return out;
}

} // namespace

std::unique_ptr<VisionEncoder> VisionEncoder::load(MetalContext& ctx, const std::string& mmproj_path) {
    auto v = std::make_unique<VisionEncoder>();
    v->ctx_ = &ctx;
    v->file_ = GGUFFile::open(mmproj_path, 0);
    v->file_buf_ = ctx.wrap_nocopy(v->file_->mmap_base(), v->file_->aligned_mmap_size());

    const auto& f = *v->file_;
    auto get_u32 = [&](const char* k, uint32_t def) {
        const auto* m = f.get_meta(k);
        return m ? m->as_u32() : def;
    };
    auto get_f32 = [&](const char* k, float def) {
        const auto* m = f.get_meta(k);
        return m ? m->as_f32() : def;
    };

    v->hp_.n_embd = get_u32("clip.vision.embedding_length", 1152);
    v->hp_.n_ff = get_u32("clip.vision.feed_forward_length", 4304);
    v->hp_.n_block = get_u32("clip.vision.block_count", 27);
    v->hp_.n_head = get_u32("clip.vision.attention.head_count", 16);
    v->hp_.d_head = v->hp_.n_embd / v->hp_.n_head;
    v->hp_.patch_size = get_u32("clip.vision.patch_size", 16);
    v->hp_.image_size = get_u32("clip.vision.image_size", 768);
    v->hp_.spatial_merge = get_u32("clip.vision.spatial_merge_size", 2);
    v->hp_.proj_dim = get_u32("clip.vision.projection_dim", 2048);
    v->hp_.eps = get_f32("clip.vision.attention.layer_norm_epsilon", 1e-6f);

    if (const auto* mean_m = f.get_meta("clip.vision.image_mean")) {
        if (std::holds_alternative<std::vector<double>>(mean_m->data)) {
            const auto& arr = std::get<std::vector<double>>(mean_m->data);
            for (size_t i = 0; i < 3 && i < arr.size(); ++i) v->hp_.image_mean[i] = static_cast<float>(arr[i]);
        }
    }
    if (const auto* std_m = f.get_meta("clip.vision.image_std")) {
        if (std::holds_alternative<std::vector<double>>(std_m->data)) {
            const auto& arr = std::get<std::vector<double>>(std_m->data);
            for (size_t i = 0; i < 3 && i < arr.size(); ++i) v->hp_.image_std[i] = static_cast<float>(arr[i]);
        }
    }

    v->patch_w0_ = load_f32_tensor(f, "v.patch_embd.weight");
    if (f.find_tensor("v.patch_embd.weight.1")) {
        v->patch_w1_ = load_f32_tensor(f, "v.patch_embd.weight.1");
    }
    v->patch_bias_ = load_f32_tensor(f, "v.patch_embd.bias");
    v->pos_embd_ = load_f32_tensor(f, "v.position_embd.weight");

    v->post_ln_w_ = make_view(f, v->file_buf_, "v.post_ln.weight");
    v->post_ln_b_ = make_view(f, v->file_buf_, "v.post_ln.bias");
    v->mm0_w_ = make_view(f, v->file_buf_, "mm.0.weight", &v->mm0_type_);
    v->mm0_b_ = make_view(f, v->file_buf_, "mm.0.bias");
    v->mm2_w_ = make_view(f, v->file_buf_, "mm.2.weight", &v->mm2_type_);
    v->mm2_b_ = make_view(f, v->file_buf_, "mm.2.bias");

    v->blocks_.resize(v->hp_.n_block);
    for (uint32_t il = 0; il < v->hp_.n_block; ++il) {
        auto& B = v->blocks_[il];
        auto bn = [&](const char* s) { return "v.blk." + std::to_string(il) + "." + s; };
        B.ln1_w = make_view(f, v->file_buf_, bn("ln1.weight"));
        B.ln1_b = make_view(f, v->file_buf_, bn("ln1.bias"));
        B.ln2_w = make_view(f, v->file_buf_, bn("ln2.weight"));
        B.ln2_b = make_view(f, v->file_buf_, bn("ln2.bias"));
        B.qkv_w = make_view(f, v->file_buf_, bn("attn_qkv.weight"), &B.qkv_type);
        B.qkv_b = make_view(f, v->file_buf_, bn("attn_qkv.bias"));
        B.out_w = make_view(f, v->file_buf_, bn("attn_out.weight"), &B.out_type);
        B.out_b = make_view(f, v->file_buf_, bn("attn_out.bias"));
        B.ffn_up_w = make_view(f, v->file_buf_, bn("ffn_up.weight"), &B.ffn_up_type);
        B.ffn_up_b = make_view(f, v->file_buf_, bn("ffn_up.bias"));
        B.ffn_dn_w = make_view(f, v->file_buf_, bn("ffn_down.weight"), &B.ffn_dn_type);
        B.ffn_dn_b = make_view(f, v->file_buf_, bn("ffn_down.bias"));
    }
    return v;
}

VisionEncodedImage VisionEncoder::encode_image_file(const std::string& image_path) {
    @autoreleasepool {
        NSData* data = [NSData dataWithContentsOfFile:[NSString stringWithUTF8String:image_path.c_str()]];
        if (!data) throw std::runtime_error("Failed to read image file: " + image_path);
        return encode_image_bytes(static_cast<const uint8_t*>(data.bytes), data.length);
    }
}

VisionEncodedImage VisionEncoder::encode_image_bytes(const uint8_t* data, size_t len) {
    @autoreleasepool {
        CFDataRef cf_data = CFDataCreate(kCFAllocatorDefault, data, static_cast<CFIndex>(len));
        CGImageSourceRef src = CGImageSourceCreateWithData(cf_data, nullptr);
        CFRelease(cf_data);
        if (!src) throw std::runtime_error("CGImageSourceCreateWithData failed");
        CGImageRef img = CGImageSourceCreateImageAtIndex(src, 0, nullptr);
        CFRelease(src);
        if (!img) throw std::runtime_error("CGImageSourceCreateImageAtIndex failed");

        uint32_t orig_w = static_cast<uint32_t>(CGImageGetWidth(img));
        uint32_t orig_h = static_cast<uint32_t>(CGImageGetHeight(img));
        uint32_t align_px = hp_.patch_size * hp_.spatial_merge; // 32
        uint32_t target_w = std::max(align_px, ((orig_w + align_px / 2) / align_px) * align_px);
        uint32_t target_h = std::max(align_px, ((orig_h + align_px / 2) / align_px) * align_px);
        uint32_t max_side = hp_.image_size;
        if (target_w > max_side || target_h > max_side) {
            float sc = static_cast<float>(max_side) / static_cast<float>(std::max(target_w, target_h));
            target_w = std::max(align_px, (static_cast<uint32_t>(target_w * sc) / align_px) * align_px);
            target_h = std::max(align_px, (static_cast<uint32_t>(target_h * sc) / align_px) * align_px);
        }

        std::vector<uint8_t> rgba(static_cast<size_t>(target_w) * target_h * 4, 0);
        CGColorSpaceRef cs = CGColorSpaceCreateDeviceRGB();
        CGContextRef cg = CGBitmapContextCreate(rgba.data(), target_w, target_h, 8, target_w * 4, cs,
                                                kCGImageAlphaPremultipliedLast | kCGBitmapByteOrder32Big);
        CGColorSpaceRelease(cs);
        CGContextSetInterpolationQuality(cg, kCGInterpolationHigh);
        CGContextDrawImage(cg, CGRectMake(0, 0, target_w, target_h), img);
        CGContextRelease(cg);
        CGImageRelease(img);

        std::vector<float> chw(3ULL * target_w * target_h);
        for (uint32_t y = 0; y < target_h; ++y) {
            for (uint32_t x = 0; x < target_w; ++x) {
                size_t p = (static_cast<size_t>(y) * target_w + x) * 4;
                for (int c = 0; c < 3; ++c) {
                    float val = static_cast<float>(rgba[p + c]) / 255.0f;
                    chw[static_cast<size_t>(c) * target_h * target_w + y * target_w + x] =
                        (val - hp_.image_mean[c]) / hp_.image_std[c];
                }
            }
        }
        return encode_rgb_buffer(chw.data(), target_w, target_h);
    }
}

VisionEncodedImage VisionEncoder::encode_rgb_buffer(const float* rgb_chw, uint32_t width, uint32_t height) {
    const uint32_t P = hp_.patch_size;
    const uint32_t M = hp_.spatial_merge;
    const uint32_t E = hp_.n_embd;
    const uint32_t nx = width / P;
    const uint32_t ny = height / P;
    const uint32_t n_pos = nx * ny;
    if (nx % M != 0 || ny % M != 0 || n_pos == 0) {
        throw std::runtime_error("Vision image dimensions must be non-zero multiples of patch*merge");
    }

    // 1. Patch embedding + spatial merge order + bilinear learned pos embedding on CPU (fast, <1ms)
    std::vector<float> patch_in(static_cast<size_t>(n_pos) * E, 0.0f);
    std::vector<int32_t> pos4d(static_cast<size_t>(n_pos) * 4, 0);

    uint32_t base_grid = static_cast<uint32_t>(std::sqrt(static_cast<double>(pos_embd_.size() / E)));
    for (uint32_t by = 0; by < ny / M; ++by) {
        for (uint32_t bx = 0; bx < nx / M; ++bx) {
            for (uint32_t sy = 0; sy < M; ++sy) {
                for (uint32_t sx = 0; sx < M; ++sx) {
                    uint32_t py = by * M + sy;
                    uint32_t px = bx * M + sx;
                    uint32_t tok = ((by * (nx / M) + bx) * M + sy) * M + sx;

                    pos4d[tok * 4 + 0] = static_cast<int32_t>(py);
                    pos4d[tok * 4 + 1] = static_cast<int32_t>(px);
                    pos4d[tok * 4 + 2] = static_cast<int32_t>(py);
                    pos4d[tok * 4 + 3] = static_cast<int32_t>(px);

                    // Bilinear sample from pos_embd_ [E, base_grid*base_grid]
                    float fy = (ny > 1 && base_grid > 1) ? (static_cast<float>(py) * (base_grid - 1) / (ny - 1)) : 0.0f;
                    float fx = (nx > 1 && base_grid > 1) ? (static_cast<float>(px) * (base_grid - 1) / (nx - 1)) : 0.0f;
                    uint32_t y0 = static_cast<uint32_t>(fy), y1 = std::min(y0 + 1, base_grid - 1);
                    uint32_t x0 = static_cast<uint32_t>(fx), x1 = std::min(x0 + 1, base_grid - 1);
                    float wy = fy - y0, wx = fx - x0;

                    float* dst = patch_in.data() + static_cast<size_t>(tok) * E;
                    for (uint32_t d = 0; d < E; ++d) {
                        double acc = patch_bias_[d];
                        for (uint32_t c = 0; c < 3; ++c) {
                            for (uint32_t ky = 0; ky < P; ++ky) {
                                for (uint32_t kx = 0; kx < P; ++kx) {
                                    float pix = rgb_chw[(static_cast<size_t>(c) * height + py * P + ky) * width + px * P + kx];
                                    size_t widx = ((static_cast<size_t>(d) * 3 + c) * P + ky) * P + kx;
                                    float wsum = patch_w0_[widx] + (patch_w1_.empty() ? 0.0f : patch_w1_[widx]);
                                    acc += pix * wsum;
                                }
                            }
                        }
                        float p00 = pos_embd_[(y0 * base_grid + x0) * E + d];
                        float p01 = pos_embd_[(y0 * base_grid + x1) * E + d];
                        float p10 = pos_embd_[(y1 * base_grid + x0) * E + d];
                        float p11 = pos_embd_[(y1 * base_grid + x1) * E + d];
                        float pos_v = (1 - wy) * ((1 - wx) * p00 + wx * p01) + wy * ((1 - wx) * p10 + wx * p11);
                        dst[d] = static_cast<float>(acc) + pos_v;
                    }
                }
            }
        }
    }

    // 2. Run 27 ViT blocks + spatial merger on Metal 4 GPU
    auto buf_x    = ctx_->alloc_shared(n_pos * E * sizeof(float));
    auto buf_cur  = ctx_->alloc_shared(n_pos * E * sizeof(float));
    auto buf_qkv  = ctx_->alloc_shared(n_pos * 3 * E * sizeof(float));
    auto buf_q    = ctx_->alloc_shared(n_pos * E * sizeof(float));
    auto buf_k    = ctx_->alloc_shared(n_pos * E * sizeof(float));
    auto buf_v    = ctx_->alloc_shared(n_pos * E * sizeof(float));
    auto buf_aout = ctx_->alloc_shared(n_pos * E * sizeof(float));
    auto buf_ffn  = ctx_->alloc_shared(n_pos * hp_.n_ff * sizeof(float));
    auto buf_pos  = ctx_->alloc_shared(n_pos * 4 * sizeof(int32_t));
    auto buf_mm0  = ctx_->alloc_shared((n_pos / 4) * (E * 4) * sizeof(float));
    auto buf_mm2  = ctx_->alloc_shared((n_pos / 4) * hp_.proj_dim * sizeof(float));

    std::memcpy(buf_x->cpu_ptr, patch_in.data(), patch_in.size() * sizeof(float));
    std::memcpy(buf_pos->cpu_ptr, pos4d.data(), pos4d.size() * sizeof(int32_t));

    uint32_t sec = hp_.d_head / 4;
    float scale = 1.0f / std::sqrt(static_cast<float>(hp_.d_head));

    ctx_->begin_batch();
    for (uint32_t il = 0; il < hp_.n_block; ++il) {
        const auto& B = blocks_[il];
        k_layernorm(*ctx_, {buf_x.get(), 0}, B.ln1_w, B.ln1_b, {buf_cur.get(), 0}, E, n_pos, hp_.eps);
        k_matmul(*ctx_, scratch_, B.qkv_type, {buf_cur.get(), 0}, B.qkv_w, {buf_qkv.get(), 0}, n_pos, 3 * E, E, true);
        k_add_bias(*ctx_, {buf_qkv.get(), 0}, B.qkv_b, 3 * E, n_pos);
        k_vision_rope_2d(*ctx_, {buf_qkv.get(), 0}, {buf_pos.get(), 0},
                         {buf_q.get(), 0}, {buf_k.get(), 0}, {buf_v.get(), 0},
                         hp_.d_head, hp_.n_head, n_pos, sec, sec, sec, sec, 10000.0f);
        k_vision_attn(*ctx_, {buf_q.get(), 0}, {buf_k.get(), 0}, {buf_v.get(), 0}, {buf_aout.get(), 0},
                      hp_.d_head, hp_.n_head, n_pos, scale);
        k_matmul(*ctx_, scratch_, B.out_type, {buf_aout.get(), 0}, B.out_w, {buf_cur.get(), 0}, n_pos, E, E, true);
        k_add_bias(*ctx_, {buf_cur.get(), 0}, B.out_b, E, n_pos);
        k_add(*ctx_, {buf_x.get(), 0}, {buf_cur.get(), 0}, {buf_x.get(), 0}, n_pos * E);

        k_layernorm(*ctx_, {buf_x.get(), 0}, B.ln2_w, B.ln2_b, {buf_cur.get(), 0}, E, n_pos, hp_.eps);
        k_matmul(*ctx_, scratch_, B.ffn_up_type, {buf_cur.get(), 0}, B.ffn_up_w, {buf_ffn.get(), 0}, n_pos, hp_.n_ff, E, true);
        k_add_bias(*ctx_, {buf_ffn.get(), 0}, B.ffn_up_b, hp_.n_ff, n_pos);
        k_gelu(*ctx_, {buf_ffn.get(), 0}, n_pos * hp_.n_ff);
        k_matmul(*ctx_, scratch_, B.ffn_dn_type, {buf_ffn.get(), 0}, B.ffn_dn_w, {buf_cur.get(), 0}, n_pos, E, hp_.n_ff, true);
        k_add_bias(*ctx_, {buf_cur.get(), 0}, B.ffn_dn_b, E, n_pos);
        k_add(*ctx_, {buf_x.get(), 0}, {buf_cur.get(), 0}, {buf_x.get(), 0}, n_pos * E);
    }

    k_layernorm(*ctx_, {buf_x.get(), 0}, post_ln_w_, post_ln_b_, {buf_x.get(), 0}, E, n_pos, hp_.eps);

    uint32_t n_merged = n_pos / 4;
    k_matmul(*ctx_, scratch_, mm0_type_, {buf_x.get(), 0}, mm0_w_, {buf_mm0.get(), 0}, n_merged, 4 * E, 4 * E, true);
    k_add_bias(*ctx_, {buf_mm0.get(), 0}, mm0_b_, 4 * E, n_merged);
    k_gelu(*ctx_, {buf_mm0.get(), 0}, n_merged * 4 * E);
    k_matmul(*ctx_, scratch_, mm2_type_, {buf_mm0.get(), 0}, mm2_w_, {buf_mm2.get(), 0}, n_merged, hp_.proj_dim, 4 * E, true);
    k_add_bias(*ctx_, {buf_mm2.get(), 0}, mm2_b_, hp_.proj_dim, n_merged);
    ctx_->end_batch_and_wait();

    VisionEncodedImage out;
    out.grid_w = nx / M;
    out.grid_h = ny / M;
    out.n_tokens = n_merged;
    out.embeddings.resize(static_cast<size_t>(n_merged) * hp_.proj_dim);
    std::memcpy(out.embeddings.data(), buf_mm2->cpu_ptr, out.embeddings.size() * sizeof(float));
    for (float val : out.embeddings) {
        if (!std::isfinite(val)) {
            throw std::runtime_error("VisionEncoder produced non-finite embedding");
        }
    }
    return out;
}

} // namespace nuomi
