// Dynamic LoRA for MiniMax-H3 Video DiT (resident NVFP4 & streamed FP8).
//
// Unlike the image model (uniform rank 64/128 stored resident in CMM), the compiled video LoRA kernels accept
// heterogeneous per-projection ranks:
//   qkv: 384, out: 128, fc1: 128, fc2: 128
// Keeping all 50 blocks' packed A/B in host RAM (~1.84 GiB) and uploading one block (~37.6 MiB) at a time
// into a single reusable NPU buffer costs near-zero CMM, works identically in resident & low-memory modes,
// and never OOMs 768p 5s on 64 GB boards.
//
// Supported features:
// * ComfyUI (blocks.N.attn.{qkv_proj,out_proj}, mlp.{fc1,fc2}), Diffusers (transformer_blocks.N.attn.{to_q,to_k,to_v,to_out.0},
//   ff.net.{0.proj,2} with SwiGLU half-swap), and kohya flat names.
// * Multi-LoRA stacking along the rank axis with exact Cholesky+Jacobi truncated SVD when a projection exceeds
//   its kernel rank cap (384 for qkv, 128 for out/fc1/fc2).
// * Reserved LoRA name "builtin" (or "turbo") to stack custom LoRAs on top of the model bundle's baked turbo LoRA.
// * Token refiner LoRAs (token_refiner.blocks.{0,1}.*) merged on the host into tr.{0,1}.* BF16 weights.
// * DMD / pruned AdaLN LoRAs and bias diffs (blocks.N.adaln_proj.linear.{lora_A,lora_B,alpha,bias.diff} and
//   final_layer.adaln_proj.linear.*) merged on the host into adaln_w / adaln_b.
#pragma once

#include <array>
#include <cstdint>
#include <list>
#include <map>
#include <memory>
#include <string>
#include <vector>

#include "task.hpp"

namespace axd {

constexpr int kVideoLoraLayers = 50;
constexpr int kVideoLoraRanks[4] = {384, 128, 128, 128};  // qkv, out, fc1, fc2
constexpr int kVideoLoraIn[4] = {5376, 7168, 5376, 14336};
constexpr int kVideoLoraOut[4] = {21504, 5376, 28672, 5376};

// Host-side base references needed when a video LoRA merges into token_refiner, AdaLN, or stacks with builtin.
struct VideoLoraBase {
    std::string shared_path;                         // dit/shared.safetensors or dit_fp8/shared.pt
    std::vector<std::string> builtin_block_paths;    // optional 50 block files holding baked *.lora_A/*.lora_B
    const std::vector<std::vector<uint16_t>> *adaln_w = nullptr;       // [50][96768*8] BF16
    const std::vector<std::vector<uint16_t>> *adaln_b = nullptr;       // [50][96768] BF16
    const std::vector<uint16_t> *final_adaln_w = nullptr;              // [10752*8] BF16
    const std::vector<uint16_t> *final_adaln_b = nullptr;              // [10752] BF16
};

// One host-resident video LoRA combination ready for per-layer upload during VideoDit execution.
struct VideoLoraSet {
    std::string key;
    bool has_blocks = false;
    // [50][8] in order: qkv_A, qkv_B, out_A, out_B, fc1_A, fc1_B, fc2_A, fc2_B (BF16, padded to kVideoLoraRanks)
    // Inactive blocks have empty vectors (caller binds zero buffers).
    std::vector<std::array<std::vector<uint16_t>, 8>> block_ab;
    std::vector<bool> block_active;

    // Merged token_refiner BF16 weights keyed by shared.pt tensor names (e.g. "tr.0.attn.qkv_proj").
    bool has_refiner = false;
    std::map<std::string, std::vector<uint16_t>> refiner_weights;

    // Merged AdaLN BF16 weights/biases (non-empty entry overrides VideoDitWeights::adaln_w/b[layer]).
    bool has_adaln = false;
    std::vector<std::vector<uint16_t>> adaln_w;  // [50]
    std::vector<std::vector<uint16_t>> adaln_b;  // [50]
    std::vector<uint16_t> final_adaln_w;
    std::vector<uint16_t> final_adaln_b;

    size_t host_bytes = 0;
};

class VideoLoraManager {
public:
    VideoLoraManager(std::string lora_dir, VideoLoraBase base, int cache_size = 2);
    ~VideoLoraManager();

    const VideoLoraSet &get(const std::vector<LoraSpec> &specs);
    std::vector<std::string> available() const;
    const std::string &dir() const { return dir_; }

private:
    std::string resolve(const std::string &name) const;
    std::unique_ptr<VideoLoraSet> build(const std::vector<LoraSpec> &specs, const std::string &key);

    std::string dir_;
    VideoLoraBase base_;
    int cache_size_;
    std::list<std::unique_ptr<VideoLoraSet>> cache_;
};

// Byte size of one video LoRA tensor slot (0..7: qkv_A, qkv_B, out_A, out_B, fc1_A, fc1_B, fc2_A, fc2_B).
size_t video_lora_slot_bytes(int slot);

}  // namespace axd
