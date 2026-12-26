// Sol-H3 video VAE decoder host orchestration (24-layer ViT, MXFP8 weights).
#pragma once

#include <cstdint>
#include <deque>
#include <map>
#include <memory>
#include <string>
#include <vector>

#include "model_dir.hpp"
#include "npu.hpp"
#include "safetensors.hpp"
#include "task.hpp"
#include "video_host.hpp"

namespace axd {

struct SolVaeWeights {
    std::unique_ptr<TensorBank> bank;
    // Low-memory serving (bank placed in an arena, loaded per request): sources kept for reloads.
    std::unique_ptr<SafeTensors> file;
    std::deque<std::vector<uint8_t>> host;
};
// deferred: the weights are only described. The caller places the bank in an arena and materializes it.
std::unique_ptr<SolVaeWeights> load_sol_vae_weights(const ModelDir &dir, bool deferred = false);

struct SolVideo {
    int frames = 0, width = 0, height = 0;
    std::vector<uint8_t> rgb;  // frames * height * width * 3
};

class SolVae {
public:
    struct Timing {
        double embed = 0, layers = 0, final = 0, total = 0;
    };
    SolVae(const ModelDir &dir, const SolVaeWeights &w);
    ~SolVae();
    // latent is normalized [24,T,H,W] (the form produced by the DiT).
    // Decodes directly in a single pass when T <= 72 (T % 5 == 2) — zero temporal seams and exact
    // kernel compatibility with compiled sol_22/sol_37 kernels — and automatically falls back to
    // overlap-tiled decoding for ultra-long sequences (T > 72).
    SolVideo decode(const std::vector<float> &latent, int T, int H, int W, Timing &timing,
                    Progress *progress = nullptr, const char *stage = "vae");
    // Overlap-tiled temporal Sol VAE decoding using aligned `window_t` (default 37) windows with
    // smooth cosine crossfade over interior overlap frames (bounded CMM for arbitrarily long T).
    SolVideo decode_tiled(const std::vector<float> &latent, int T, int H, int W, Timing &timing,
                          Progress *progress = nullptr, const char *stage = "vae",
                          int window_t = 37, int overlap_blocks = 2);
    // Returns true iff every Sol kernel signature required by build_sol_geometry(T, H, W) is
    // present in the model directory's manifest.
    bool has_kernels_for(int T, int H, int W) const;
    int max_band_rows() const { return vhost::kSolBandRows; }

private:
    struct Kernel;
    struct Workspace;
    bool has_kernel(const char *purpose, const std::vector<std::pair<std::string, std::vector<int64_t>>> &in) const;
    SolVideo decode_single(const std::vector<float> &latent, int T, int H, int W, Timing &timing,
                           Progress *progress, const char *stage, bool allow_dump);
    Model &model(const char *purpose, const std::vector<std::pair<std::string, std::vector<int64_t>>> &in);
    Workspace &workspace(int T, int H, int W);
    const ModelDir &dir_;
    const SolVaeWeights &w_;
    std::vector<Kernel> kernels_;
    std::map<std::string, std::unique_ptr<Model>> models_;
    std::map<std::string, std::unique_ptr<Workspace>> workspaces_;
};

}  // namespace axd
