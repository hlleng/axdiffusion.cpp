// MiniMax-H3 Audio VAE Encoder on the NPU for Ref2VA audio conditioning.
// Manifest purpose: "audio-vae-encode" (e.g. shape "t 120" for 3s, "t 200" for 5s).
// Each kernel encodes one mono 32 kHz float32 channel [1, 1, T*800] -> normalized [1, 32, T].
// Stereo audio runs left and right channels independently and packs [32, 2, T] channel-major.
#pragma once

#include <map>
#include <memory>
#include <string>
#include <vector>

#include "model_dir.hpp"
#include "npu.hpp"
#include "task.hpp"

namespace axd {

class AudioVaeEncoder {
public:
    explicit AudioVaeEncoder(const ModelDir &dir);
    ~AudioVaeEncoder();

    static bool available(const ModelDir &dir);

    // Encode 32 kHz stereo (or mono, duplicated to stereo) float32 audio into normalized
    // channel-major [32, 2, out_t] latents matching MiniMaxH3AudioVAE.encode().
    // out_t = ceil(num_samples / 800) (clamped to >= 1).
    std::vector<float> encode(const Audio &audio, int &out_t);

    // Available latent-step tiers (e.g. {120, 200}).
    std::vector<int> tiers() const;

private:
    struct Tier {
        int steps = 0;  // T latent frames (input length = T * 800 samples)
        std::string path;
        std::unique_ptr<Model> model;
        std::string in_name, out_name;
    };
    Tier &load_tier(int steps);
    std::vector<float> encode_mono_window(Tier &tier, const float *samples, size_t count);

    std::map<int, Tier> tiers_;  // keyed by T (latent steps); lazily loaded if shape wasn't in manifest
    std::vector<std::string> unknown_paths_;
    std::unique_ptr<Stream> stream_;
    DeviceBuffer in_buf_, out_buf_;
    int buf_steps_ = 0;
};

}  // namespace axd
