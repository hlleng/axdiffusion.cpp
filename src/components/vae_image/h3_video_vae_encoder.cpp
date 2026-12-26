#include "h3_video_vae_encoder.hpp"

#include <algorithm>
#include <cmath>
#include <cstring>

#include "common.hpp"
#include "edit_host.hpp"
#include "video_host.hpp"

namespace axd {

namespace {
constexpr float kImageNetMean[3] = {0.485f, 0.456f, 0.406f};
constexpr float kImageNetStd[3] = {0.229f, 0.224f, 0.225f};
constexpr int kVaeSpatialRatio = 16;

// Proportional tile overlap (~25% of tile, rounded down to multiple of 16, >= 16 and <= tile/2 - 16 when tile >= 64)
// so tile=256 uses 64px (exact ComfyUI default), tile=208 uses 48px, tile=128 uses 32px without exceeding tile/2.
int tile_min_overlap(int tile) {
    int ov = ((tile / 4) / kVaeSpatialRatio) * kVaeSpatialRatio;
    ov = std::max(kVaeSpatialRatio, ov);
    if (tile >= 4 * kVaeSpatialRatio) ov = std::min(ov, (tile / 2 / kVaeSpatialRatio) * kVaeSpatialRatio);
    return ov;
}
}  // namespace

bool VideoVaeEncoder::available(const ModelDir &dir) { return dir.has_axmodel("video-vae-encode"); }

VideoVaeEncoder::VideoVaeEncoder(const ModelDir &dir) {
    auto entries = dir.entries("video-vae-encode");
    if (entries.empty()) fail("model directory has no video-vae-encode kernel in axmodels/manifest.json");
    const auto &e = entries.front();
    model_ = std::make_unique<Model>(dir.file("axmodels/" + e.file));
    auto ins = model_->input_names(), outs = model_->output_names();
    if (ins.size() != 1 || outs.size() != 1)
        fail("video-vae-encode must have one input and one output");
    in_name_ = ins[0];
    out_name_ = outs[0];

    const size_t in_bytes = model_->input_size(in_name_);
    const size_t out_bytes = model_->output_size(out_name_);

    // Parse geometry from manifest signature or shape string, with exact byte-size inference fallback for square tiles.
    if (!e.inputs.empty() && e.inputs[0].size() == 5) {
        clip_len_ = int(e.inputs[0][2]);
        tile_h_ = int(e.inputs[0][3]);
        tile_w_ = int(e.inputs[0][4]);
    } else {
        const int t = ModelDir::shape_int(e.shape, "t", 17);
        int tile = ModelDir::shape_int(e.shape, "tile ", 0);
        if (tile <= 0) tile = ModelDir::shape_int(e.shape, "tile", 0);
        if (t > 0) clip_len_ = t;
        if (tile > 0) {
            tile_h_ = tile_w_ = tile;
        } else {
            const size_t denom = size_t(3) * size_t(clip_len_) * sizeof(float);
            if (denom > 0 && in_bytes % denom == 0) {
                const int inferred = int(std::lround(std::sqrt(double(in_bytes / denom))));
                if (inferred > 0 && size_t(inferred) * size_t(inferred) * denom == in_bytes) {
                    tile_h_ = tile_w_ = inferred;
                }
            }
        }
    }
    if (tile_h_ <= 0 || tile_w_ <= 0 || (tile_h_ % kVaeSpatialRatio) != 0 || (tile_w_ % kVaeSpatialRatio) != 0)
        fail("video-vae-encode tile size must be positive multiples of 16, got " + std::to_string(tile_w_) + "x" +
             std::to_string(tile_h_));

    tile_lat_h_ = tile_h_ / kVaeSpatialRatio;
    tile_lat_w_ = tile_w_ / kVaeSpatialRatio;
    min_overlap_h_ = tile_min_overlap(tile_h_);
    min_overlap_w_ = tile_min_overlap(tile_w_);
    clip_out_t_ = (clip_len_ + 3) / 4;  // 17 -> 5
    token_drop_ = 3;

    const size_t want_in = size_t(3) * size_t(clip_len_) * size_t(tile_h_) * size_t(tile_w_) * sizeof(float);
    if (in_bytes != want_in)
        fail("video-vae-encode input bytes " + std::to_string(in_bytes) + " != expected " + std::to_string(want_in));

    const size_t lat_unit = size_t(clip_out_t_) * size_t(tile_lat_h_) * size_t(tile_lat_w_) * sizeof(float);
    if (out_bytes == size_t(24) * lat_unit) {
        out_channels_ = 24;
        already_normalized_ = (e.shape.find("raw") == std::string::npos &&
                               e.shape.find("unnormalized") == std::string::npos);
    } else if (out_bytes == size_t(48) * lat_unit) {
        out_channels_ = 48;
        already_normalized_ = false;
    } else {
        fail("video-vae-encode output bytes " + std::to_string(out_bytes) + " do not match 24 or 48 channels");
    }

    AXD_LOG("video-vae-encode: %s (t=%d, tile=%dx%d, overlap>=%dx%d, ch=%d, norm=%d)", e.file.c_str(), clip_len_,
            tile_w_, tile_h_, min_overlap_w_, min_overlap_h_, out_channels_, int(already_normalized_));
    in_buf_ = DeviceBuffer(in_bytes, "video-vae-enc-in");
    out_buf_ = DeviceBuffer(out_bytes, "video-vae-enc-out");
}

VideoVaeEncoder::~VideoVaeEncoder() = default;

std::vector<float> VideoVaeEncoder::encode_tile(const std::vector<float> &tile_pixels) {
    const size_t in_bytes = in_buf_.size();
    const size_t out_bytes = out_buf_.size();
    if (tile_pixels.size() * sizeof(float) != in_bytes) fail("video-vae-encode tile size mismatch");
    in_buf_.buf().upload(tile_pixels.data(), in_bytes);
    if (!stream_) stream_ = std::make_unique<Stream>();
    model_->submit(*stream_, {{in_name_, in_buf_.buf()}}, {{out_name_, out_buf_.buf()}});
    stream_->sync();
    std::vector<float> out(out_bytes / sizeof(float));
    out_buf_.buf().download(out.data(), out_bytes);
    return out;
}

std::vector<float> VideoVaeEncoder::encode(const std::vector<Image> &frames, int &out_t, int &out_h, int &out_w) {
    if (frames.empty()) fail("VideoVaeEncoder: reference video has no frames");
    const int n_frames = int(frames.size());
    const int h = frames[0].height;
    const int w = frames[0].width;
    if (h <= 0 || w <= 0 || h % 32 || w % 32)
        fail("VideoVaeEncoder: frame size must be positive multiples of 32, got " + std::to_string(w) + "x" +
             std::to_string(h));
    for (const auto &fr : frames)
        if (fr.width != w || fr.height != h || fr.rgb.size() != size_t(w) * size_t(h) * 3)
            fail("VideoVaeEncoder: inconsistent frame dimensions");

    out_h = h / kVaeSpatialRatio;
    out_w = w / kVaeSpatialRatio;
    const int num_clips = (n_frames + clip_len_ - 1) / clip_len_;
    const int raw_t = num_clips * clip_out_t_;
    const int drop = std::min(token_drop_, std::max(0, raw_t - 1));
    out_t = raw_t - drop;

    std::vector<int> ys, yo, xs, xo;
    edit::split_tiles(h, tile_h_, min_overlap_h_, kVaeSpatialRatio, ys, yo);
    edit::split_tiles(w, tile_w_, min_overlap_w_, kVaeSpatialRatio, xs, xo);
    std::vector<int> yo_lat = yo, xo_lat = xo;
    for (int &v : yo_lat) v /= kVaeSpatialRatio;
    for (int &v : xo_lat) v /= kVaeSpatialRatio;

    // Stitch [C=24*clip_out_t, H_lat, W_lat] per clip (same contiguous (c, t, y, x) layout),
    // then assemble into [24, out_t, out_h, out_w].
    const size_t hw = size_t(out_h) * size_t(out_w);
    std::vector<float> result(size_t(vhost::kLatentChannels) * size_t(out_t) * hw, 0.0f);
    std::vector<float> tile_in(size_t(3) * size_t(clip_len_) * size_t(tile_h_) * size_t(tile_w_));

    for (int ci = 0; ci < num_clips; ++ci) {
        const int f_base = ci * clip_len_;
        std::vector<std::vector<float>> tile_outs;
        tile_outs.reserve(ys.size() * xs.size());
        for (int ty : ys) {
            for (int tx : xs) {
                // Fill [3, clip_len_, tile_h_, tile_w_] with ImageNet-normalized pixels
                // (edge-clamped if frame < tile, last frame repeated if clip < clip_len_).
                for (int c = 0; c < 3; ++c) {
                    const float mean = kImageNetMean[c], inv_std = 1.0f / kImageNetStd[c];
                    for (int t = 0; t < clip_len_; ++t) {
                        const Image &fr = frames[size_t(std::min(f_base + t, n_frames - 1))];
                        float *dst_plane =
                            &tile_in[((size_t(c) * size_t(clip_len_) + size_t(t)) * size_t(tile_h_)) * size_t(tile_w_)];
                        for (int y = 0; y < tile_h_; ++y) {
                            const int sy = std::min(ty + y, h - 1);
                            const uint8_t *src_row = &fr.rgb[size_t(sy) * size_t(w) * 3];
                            float *dst_row = dst_plane + size_t(y) * size_t(tile_w_);
                            for (int x = 0; x < tile_w_; ++x) {
                                const int sx = std::min(tx + x, w - 1);
                                const float v = float(src_row[size_t(sx) * 3 + size_t(c)]) / 255.0f;
                                dst_row[x] = (v - mean) * inv_std;
                            }
                        }
                    }
                }
                auto raw_out = encode_tile(tile_in);
                // Keep first 24 channels [24, clip_out_t_, tile_lat_h_, tile_lat_w_] (= 24*clip_out_t_ spatial planes)
                const size_t keep_elems =
                    size_t(vhost::kLatentChannels) * size_t(clip_out_t_) * size_t(tile_lat_h_) * size_t(tile_lat_w_);
                if (raw_out.size() > keep_elems) raw_out.resize(keep_elems);
                tile_outs.push_back(std::move(raw_out));
            }
        }
        auto stitched = edit::stitch_tiles(tile_outs, vhost::kLatentChannels * clip_out_t_, tile_lat_h_, tile_lat_w_,
                                           yo_lat, xo_lat, out_h, out_w);
        const int t_dst_base = ci * clip_out_t_;
        const int t_copy = std::min(clip_out_t_, out_t - t_dst_base);
        for (int c = 0; c < vhost::kLatentChannels; ++c) {
            const float mean = vhost::kSolMean[size_t(c)];
            const float inv_std = 1.0f / vhost::kSolStd[size_t(c)];
            for (int t = 0; t < t_copy; ++t) {
                const float *src = &stitched[(size_t(c) * size_t(clip_out_t_) + size_t(t)) * hw];
                float *dst = &result[(size_t(c) * size_t(out_t) + size_t(t_dst_base + t)) * hw];
                if (already_normalized_) {
                    std::copy_n(src, hw, dst);
                } else {
                    for (size_t i = 0; i < hw; ++i) dst[i] = (src[i] - mean) * inv_std;
                }
            }
        }
    }
    return result;
}

}  // namespace axd
