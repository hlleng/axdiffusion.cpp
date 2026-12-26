// MiniMax-H3 3D Causal CNN Video VAE Encoder on the NPU for Ref2VA reference videos.
// Manifest purpose: "video-vae-encode" (e.g. shape "t17 tile 256" or "t17 tile 128":
//   input  "pixels" [1, 3, T, H_tile, W_tile] FP32 ImageNet-normalized
//   output "latent" [1, 24, (T+3)/4, H_tile/16, W_tile/16] FP32 normalized posterior mean, or 48-ch raw moments).
// Implements exact ComfyUI MiniMaxH3VideoVAE.encode_temporal + tiled_encode (clip_length=17, token_drop=3,
// dynamic tile geometry inferred from manifest/model byte sizes, proportional >=25% overlap, linear latent blending).
#pragma once

#include <memory>
#include <string>
#include <vector>

#include "image_io.hpp"
#include "model_dir.hpp"
#include "npu.hpp"

namespace axd {

class VideoVaeEncoder {
public:
    explicit VideoVaeEncoder(const ModelDir &dir);
    ~VideoVaeEncoder();

    static bool available(const ModelDir &dir);

    // Encode N aligned reference video frames (N = 17*k + 5, all width x height multiples of 32)
    // into normalized [24, out_t, height/16, width/16] channel-major float32 latents.
    std::vector<float> encode(const std::vector<Image> &frames, int &out_t, int &out_h, int &out_w);

    int clip_length() const { return clip_len_; }
    int tile_size() const { return tile_h_; }
    int tile_height() const { return tile_h_; }
    int tile_width() const { return tile_w_; }

private:
    std::vector<float> encode_tile(const std::vector<float> &tile_pixels);

    std::unique_ptr<Model> model_;
    std::unique_ptr<Stream> stream_;
    std::string in_name_, out_name_;
    int clip_len_ = 17;
    int tile_h_ = 256;
    int tile_w_ = 256;
    int tile_lat_h_ = 16;
    int tile_lat_w_ = 16;
    int min_overlap_h_ = 64;
    int min_overlap_w_ = 64;
    int clip_out_t_ = 5;
    int token_drop_ = 3;
    int out_channels_ = 24;        // 24 (already normalized mean) or 48 (raw mean+logvar moments)
    bool already_normalized_ = true;
    DeviceBuffer in_buf_, out_buf_;
};

}  // namespace axd
