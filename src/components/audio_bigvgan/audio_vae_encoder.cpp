#include "audio_vae_encoder.hpp"

#include <algorithm>
#include <cmath>
#include <cstring>

#include "common.hpp"
#include "video_host.hpp"

namespace axd {

namespace {
constexpr int kAudioHop = vhost::kAudioHop;            // 800 samples / latent frame (32 kHz / 40 Hz)
constexpr int kAudioChannels = vhost::kAudioChannels;  // 32
constexpr int kAudioRate = 32000;
constexpr int kChunkOverlap = 8;  // left context overlap when encoding audio longer than the largest tier

int infer_steps_from_entry(const ModelEntry &e) {
    if (!e.outputs.empty() && !e.outputs[0].empty()) {
        const int64_t t = e.outputs[0].back();
        if (t > 0) return int(t);
    }
    if (!e.inputs.empty() && !e.inputs[0].empty()) {
        const int64_t l = e.inputs[0].back();
        if (l > 0 && l % kAudioHop == 0) return int(l / kAudioHop);
    }
    int t = ModelDir::shape_int(e.shape, "t ", 0);
    if (t > 0) return t;
    t = ModelDir::shape_int(e.shape, "t=", 0);
    if (t > 0) return t;
    // Match "3s" / "5s"
    const size_t s_pos = e.shape.find('s');
    if (s_pos != std::string::npos && s_pos > 0) {
        size_t i = s_pos;
        while (i > 0 && std::isdigit(static_cast<unsigned char>(e.shape[i - 1]))) --i;
        if (i < s_pos) {
            const int sec = std::stoi(e.shape.substr(i, s_pos - i));
            if (sec > 0) return sec * vhost::kAudioT;
        }
    }
    return 0;
}
}  // namespace

bool AudioVaeEncoder::available(const ModelDir &dir) { return !dir.entries("audio-vae-encode").empty(); }

AudioVaeEncoder::AudioVaeEncoder(const ModelDir &dir) {
    auto entries = dir.entries("audio-vae-encode");
    if (entries.empty()) fail("model directory has no audio-vae-encode kernels in axmodels/manifest.json");
    for (const auto &e : entries) {
        const std::string path = dir.file("axmodels/" + e.file);
        const int t = infer_steps_from_entry(e);
        if (t > 0) {
            Tier tier;
            tier.steps = t;
            tier.path = path;
            tiers_[t] = std::move(tier);
        } else {
            unknown_paths_.push_back(path);
        }
    }
    // Resolve any manifest entry whose shape string didn't encode T by probing its IO sizes once.
    for (const auto &path : unknown_paths_) {
        auto m = std::make_unique<Model>(path);
        auto ins = m->input_names(), outs = m->output_names();
        if (ins.size() != 1 || outs.size() != 1)
            fail("audio-vae-encode must have one input and one output: " + path);
        const size_t in_bytes = m->input_size(ins[0]);
        const size_t out_bytes = m->output_size(outs[0]);
        if (out_bytes == 0 || out_bytes % (size_t(kAudioChannels) * sizeof(float)) != 0)
            fail("audio-vae-encode output size must be 32*T float32: " + path);
        const int t = int(out_bytes / (size_t(kAudioChannels) * sizeof(float)));
        if (in_bytes != size_t(t) * kAudioHop * sizeof(float))
            fail("audio-vae-encode input/output length mismatch in " + path);
        Tier tier;
        tier.steps = t;
        tier.path = path;
        tier.in_name = ins[0];
        tier.out_name = outs[0];
        tier.model = std::move(m);
        tiers_[t] = std::move(tier);
    }
    unknown_paths_.clear();
    if (tiers_.empty()) fail("no usable audio-vae-encode kernels found");
}

AudioVaeEncoder::~AudioVaeEncoder() = default;

std::vector<int> AudioVaeEncoder::tiers() const {
    std::vector<int> out;
    out.reserve(tiers_.size());
    for (const auto &kv : tiers_) out.push_back(kv.first);
    return out;
}

AudioVaeEncoder::Tier &AudioVaeEncoder::load_tier(int steps) {
    auto it = tiers_.find(steps);
    if (it == tiers_.end()) fail("audio-vae-encode tier not found: " + std::to_string(steps));
    Tier &t = it->second;
    if (!t.model) {
        t.model = std::make_unique<Model>(t.path);
        auto ins = t.model->input_names(), outs = t.model->output_names();
        if (ins.size() != 1 || outs.size() != 1)
            fail("audio-vae-encode must have one input and one output: " + t.path);
        t.in_name = ins[0];
        t.out_name = outs[0];
        const size_t want_in = size_t(t.steps) * kAudioHop * sizeof(float);
        const size_t want_out = size_t(kAudioChannels) * size_t(t.steps) * sizeof(float);
        if (t.model->input_size(t.in_name) != want_in || t.model->output_size(t.out_name) != want_out) {
            // Reconcile if manifest shape disagreed with the compiled binary.
            const size_t actual_out = t.model->output_size(t.out_name);
            const size_t actual_in = t.model->input_size(t.in_name);
            if (actual_out % (size_t(kAudioChannels) * sizeof(float)) != 0 ||
                actual_in != (actual_out / (size_t(kAudioChannels) * sizeof(float))) * kAudioHop * sizeof(float))
                fail("audio-vae-encode IO byte size mismatch in " + t.path);
            t.steps = int(actual_out / (size_t(kAudioChannels) * sizeof(float)));
        }
    }
    return t;
}

std::vector<float> AudioVaeEncoder::encode_mono_window(Tier &tier, const float *samples, size_t count) {
    const int T = tier.steps;
    const size_t L = size_t(T) * kAudioHop;
    if (T > buf_steps_) {
        in_buf_ = DeviceBuffer(L * sizeof(float), "audio-enc-in");
        out_buf_ = DeviceBuffer(size_t(kAudioChannels) * size_t(T) * sizeof(float), "audio-enc-out");
        buf_steps_ = T;
    }
    std::vector<float> padded(L, 0.0f);
    const size_t copy_n = std::min(count, L);
    for (size_t i = 0; i < copy_n; ++i) padded[i] = std::clamp(samples[i], -1.0f, 1.0f);

    const size_t in_bytes = L * sizeof(float);
    const size_t out_bytes = size_t(kAudioChannels) * size_t(T) * sizeof(float);
    in_buf_.buf().upload(padded.data(), in_bytes);
    if (!stream_) stream_ = std::make_unique<Stream>();
    tier.model->submit(*stream_, {{tier.in_name, in_buf_.buf().view(0, in_bytes)}},
                       {{tier.out_name, out_buf_.buf().view(0, out_bytes)}});
    stream_->sync();
    std::vector<float> out(size_t(kAudioChannels) * size_t(T));
    out_buf_.buf().download(out.data(), out_bytes);
    return out;  // [32, T]
}

std::vector<float> AudioVaeEncoder::encode(const Audio &audio, int &out_t) {
    if (audio.channels <= 0 || audio.samples.empty()) fail("reference audio is empty");
    if (audio.sample_rate != kAudioRate)
        fail("AudioVaeEncoder expects 32000 Hz audio, got " + std::to_string(audio.sample_rate) + " Hz");
    const size_t num_frames = audio.samples.size() / size_t(audio.channels);
    if (num_frames == 0) fail("reference audio has 0 samples");

    // Extract de-interleaved stereo channels [2][num_frames]
    std::vector<float> ch_data[2];
    ch_data[0].resize(num_frames);
    ch_data[1].resize(num_frames);
    for (size_t i = 0; i < num_frames; ++i) {
        ch_data[0][i] = audio.samples[i * size_t(audio.channels) + 0];
        ch_data[1][i] =
            audio.channels >= 2 ? audio.samples[i * size_t(audio.channels) + 1] : ch_data[0][i];
    }

    out_t = int((num_frames + kAudioHop - 1) / kAudioHop);
    if (out_t <= 0) out_t = 1;

    // Pick smallest tier >= out_t; if audio exceeds largest tier, chunk with causal left-context overlap.
    auto it = tiers_.lower_bound(out_t);
    const int chosen_t = (it != tiers_.end()) ? it->first : tiers_.rbegin()->first;
    Tier &tier = load_tier(chosen_t);
    const int T = tier.steps;

    std::vector<float> latent(size_t(kAudioChannels) * 2 * size_t(out_t), 0.0f);
    for (int stereo = 0; stereo < 2; ++stereo) {
        if (out_t <= T) {
            auto mono_lat = encode_mono_window(tier, ch_data[stereo].data(), num_frames);
            for (int c = 0; c < kAudioChannels; ++c)
                std::copy_n(&mono_lat[size_t(c) * size_t(T)], size_t(out_t),
                            &latent[(size_t(c) * 2 + size_t(stereo)) * size_t(out_t)]);
        } else {
            const int overlap = (T > 2 * kChunkOverlap) ? kChunkOverlap : 0;
            const int stride = T - overlap;
            int dst_pos = 0;
            while (dst_pos < out_t) {
                const int win_start = (dst_pos == 0) ? 0 : (dst_pos - overlap);
                const int keep_off = dst_pos - win_start;
                const int keep_len = std::min(T - keep_off, out_t - dst_pos);
                const size_t sample_off = size_t(win_start) * kAudioHop;
                const size_t avail = sample_off < num_frames ? (num_frames - sample_off) : 0;
                auto mono_lat = encode_mono_window(tier, ch_data[stereo].data() + sample_off, avail);
                for (int c = 0; c < kAudioChannels; ++c)
                    std::copy_n(&mono_lat[size_t(c) * size_t(T) + size_t(keep_off)], size_t(keep_len),
                                &latent[(size_t(c) * 2 + size_t(stereo)) * size_t(out_t) + size_t(dst_pos)]);
                dst_pos += keep_len;
                (void)stride;
            }
        }
    }
    return latent;
}

}  // namespace axd
