#pragma once

#include "nuomi/gguf.h"
#include "nuomi/kernels.h"
#include "nuomi/metal_context.h"

#include <cstdint>
#include <memory>
#include <string>
#include <vector>

namespace nuomi {

struct VisionHParams {
    uint32_t n_embd = 1152;
    uint32_t n_ff = 4304;
    uint32_t n_block = 27;
    uint32_t n_head = 16;
    uint32_t d_head = 72;
    uint32_t patch_size = 16;
    uint32_t image_size = 768;
    uint32_t spatial_merge = 2;
    uint32_t proj_dim = 2048;
    float    eps = 1e-6f;
    std::array<float, 3> image_mean = {0.5f, 0.5f, 0.5f};
    std::array<float, 3> image_std  = {0.5f, 0.5f, 0.5f};
};

struct VisionEncodedImage {
    uint32_t grid_w = 0; // merged grid width (n_patches_x / spatial_merge)
    uint32_t grid_h = 0; // merged grid height (n_patches_y / spatial_merge)
    uint32_t n_tokens = 0; // grid_w * grid_h
    std::vector<float> embeddings; // [proj_dim, n_tokens] F32
};

class VisionEncoder {
public:
    static std::unique_ptr<VisionEncoder> load(MetalContext& ctx, const std::string& mmproj_path);

    const VisionHParams& hparams() const { return hp_; }

    // Encode image file (PNG/JPEG/WebP) or raw encoded bytes via Apple ImageIO + Metal 4 ViT
    VisionEncodedImage encode_image_file(const std::string& image_path);
    VisionEncodedImage encode_image_bytes(const uint8_t* data, size_t len);
    VisionEncodedImage encode_rgb_buffer(const float* rgb_chw, uint32_t width, uint32_t height);

private:
    struct BlockWeights {
        MetalBufferView ln1_w, ln1_b, ln2_w, ln2_b;
        MetalBufferView qkv_w, qkv_b, out_w, out_b;
        GGMLType qkv_type = GGMLType::BF16, out_type = GGMLType::BF16;
        MetalBufferView ffn_up_w, ffn_up_b, ffn_dn_w, ffn_dn_b;
        GGMLType ffn_up_type = GGMLType::BF16, ffn_dn_type = GGMLType::BF16;
    };

    MetalContext* ctx_ = nullptr;
    std::unique_ptr<GGUFFile> file_;
    std::shared_ptr<MetalBuffer> file_buf_;
    VisionHParams hp_;

    std::vector<float> patch_w0_, patch_w1_, patch_bias_, pos_embd_;
    MetalBufferView post_ln_w_, post_ln_b_;
    MetalBufferView mm0_w_, mm0_b_, mm2_w_, mm2_b_;
    GGMLType mm0_type_ = GGMLType::BF16, mm2_type_ = GGMLType::BF16;
    std::vector<BlockWeights> blocks_;
    GPUScratch scratch_;
};

} // namespace nuomi
