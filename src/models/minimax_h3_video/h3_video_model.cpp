// MiniMax-H3 video plugin: Qwen3-VL text/vision -> packed H3 DiT -> Sol VAE + BigVGAN.
#include <algorithm>
#include <array>
#include <cmath>
#include <cstring>
#include <fstream>
#include <functional>
#include <limits>
#include <map>
#include <optional>

#include "arena.hpp"
#include "audio_bigvgan.hpp"
#include "audio_vae_encoder.hpp"
#include "cache.hpp"
#include "common.hpp"
#include "debug_io.hpp"
#include "edit_host.hpp"
#include "h3_image_vae_encoder.hpp"
#include "h3_video_vae_encoder.hpp"
#include "h3_latent_bridge.hpp"
#include "ltx_frame_encoder.hpp"
#include "ltx_refiner.hpp"
#include "ltx_video_decoder.hpp"
#include "h3_video_dit.hpp"
#include "json.hpp"
#include "model.hpp"
#include "model_dir.hpp"
#include "qwen_text_encoder.hpp"
#include "qwen_vision.hpp"
#include "random.hpp"
#include "safetensors.hpp"
#include "tokenizer.hpp"
#include "vae_sol.hpp"
#include "video_host.hpp"
#include "video_lora.hpp"

namespace axd {

namespace {

constexpr int kVideoFps = 24;
constexpr int kKeyframeEncodeSeed = 42;

struct Preset {
    std::string name;
    int width = 0, height = 0;
    double duration = 0;
    int frame_count = 0, latent_t = 0, latent_h = 0, latent_w = 0, audio_t = 0;
    bool sol_ready = false;
    bool refined = false;  // stage 1 of the two-stage flow: the latent goes to the refiner, not the Sol VAE
    int out_width = 0, out_height = 0;  // two-stage: size of the finished video, which is what a request names
    std::vector<float> refine_sigmas;   // optional per-preset LTX refiner sigma schedule (e.g. 2-step 5s two-stage)
    std::string not_ready_reason;
};

std::string shape_text(const std::vector<int64_t> &shape) {
    std::string s = "[";
    for (size_t i = 0; i < shape.size(); ++i) {
        if (i) s += ",";
        s += std::to_string(shape[i]);
    }
    return s + "]";
}

std::vector<float> read_float_file(const std::string &path, const std::string &what,
                                   const std::string &preferred = {}) {
    SafeTensors st(path);
    auto names = st.names();
    if (names.empty()) fail(what + ": " + path + " contains no tensors");
    auto it = preferred.empty() ? names.end() : std::find(names.begin(), names.end(), preferred);
    auto &t = st.get(it == names.end() ? names.front() : *it);
    if (t.dtype == "F32") {
        std::vector<float> out(size_t(t.numel()));
        std::memcpy(out.data(), t.data, t.nbytes);
        return out;
    }
    if (t.dtype == "BF16" || t.dtype == "F16") return to_f32(t);
    fail(what + " must be F32/BF16/F16, got " + t.dtype + " in " + path);
}

std::vector<uint16_t> read_bf16_file(const std::string &path, const std::string &what,
                                     const std::string &preferred = {}) {
    SafeTensors st(path);
    auto names = st.names();
    if (names.empty()) fail(what + ": " + path + " contains no tensors");
    auto it = preferred.empty() ? names.end() : std::find(names.begin(), names.end(), preferred);
    auto &t = st.get(it == names.end() ? names.front() : *it);
    if (t.dtype == "BF16") {
        std::vector<uint16_t> out(size_t(t.numel()));
        std::memcpy(out.data(), t.data, t.nbytes);
        return out;
    }
    if (t.dtype == "F32" || t.dtype == "F16") return to_bf16(t);
    fail(what + " must be BF16/F32/F16, got " + t.dtype + " in " + path);
}

void dump_tensor(const std::string &name, const std::string &dtype, const std::vector<int64_t> &shape,
                 const void *data, size_t bytes) {
    if (debug_dump_dir().empty()) return;
    write_safetensors(debug_dump_dir() + "/" + name,
                      {{name.substr(0, name.find('.')), dtype, shape, data, bytes}});
}

void dump_f32(const std::string &name, const std::vector<int64_t> &shape, const std::vector<float> &v) {
    dump_tensor(name, "F32", shape, v.data(), v.size() * 4);
}

void dump_bf16(const std::string &name, const std::vector<int64_t> &shape, const std::vector<uint16_t> &v) {
    dump_tensor(name, "BF16", shape, v.data(), v.size() * 2);
}

std::vector<Preset> load_presets(const ModelDir &dir) {
    std::ifstream f(dir.file("config/presets.json"));
    if (!f) fail("video model directory has no config/presets.json");
    auto j = nlohmann::json::parse(f);
    std::vector<Preset> out;
    for (auto &p : j.at("presets")) {
        Preset v;
        v.name = p.value("name", std::string());
        v.width = p.at("width").get<int>();
        v.height = p.at("height").get<int>();
        v.duration = p.at("duration_seconds").get<double>();
        v.frame_count = p.at("frame_count").get<int>();
        auto lat = p.at("latent").get<std::vector<int>>();
        if (lat.size() != 3 || lat[0] <= 0 || lat[1] <= 0 || lat[2] <= 0) fail(v.name + ": bad latent geometry");
        v.latent_t = lat[0], v.latent_h = lat[1], v.latent_w = lat[2];
        v.audio_t = p.at("audio_t").get<int>();
        v.sol_ready = p.value("sol_ready", false);
        v.refined = p.value("refined", false);
        if (v.refined) {
            auto o = p.at("output").get<std::vector<int>>();
            if (o.size() != 2 || o[0] <= 0 || o[1] <= 0) fail(v.name + ": a two-stage preset needs output [width, height]");
            v.out_width = o[0], v.out_height = o[1];
            if (p.contains("refine_sigmas")) {
                v.refine_sigmas = p.at("refine_sigmas").get<std::vector<float>>();
                if (v.refine_sigmas.size() < 2) fail(v.name + ": refine_sigmas needs at least 2 entries");
            }
        }
        out.push_back(std::move(v));
    }
    if (out.empty()) fail("config/presets.json has no presets");
    return out;
}

struct TextPresentation {
    std::vector<int32_t> ids;
    std::vector<int32_t> tags;       // packed AdaLN tags: 1 text, 0 vision
    std::vector<int32_t> mm_types;   // Qwen M-RoPE image-pad mask
    std::array<int, 3> grid{1, 0, 0};
    std::vector<std::array<int, 3>> grids;
    int prompt_tokens = 0;
    int image_tokens = 0;
    bool truncated = false;
};

TextPresentation make_text_presentation(Tokenizer &tok, const std::string &prompt,
                                        const std::vector<int32_t> &prompt_ids, int width, int height,
                                        bool with_image) {
    TextPresentation p;
    if (with_image) {
        if (width % 32 || height % 32) fail("img2video canvas must be a multiple of 32 pixels");
        auto label = tok.encode("<Picture 1>: ");
        p.grid = {1, height / 16, width / 16};
        p.image_tokens = p.grid[1] * p.grid[2] / (edit::kVitMerge * edit::kVitMerge);
        auto core = vhost::text_presentation(label, prompt_ids, p.image_tokens, edit::kVisionStartId,
                                             edit::kImageTokenId, edit::kVisionEndId);
        p.grids = {p.grid};
        p.ids = std::move(core.ids);
        p.tags = std::move(core.tags);
        p.mm_types = std::move(core.mm_types);
        p.prompt_tokens = core.prompt_tokens;
    } else {
        auto core = vhost::text_presentation({}, prompt_ids, 0, edit::kVisionStartId, edit::kImageTokenId,
                                             edit::kVisionEndId);
        p.ids = std::move(core.ids);
        p.tags = std::move(core.tags);
        p.mm_types = std::move(core.mm_types);
        p.prompt_tokens = core.prompt_tokens;
    }
    if (prompt.empty() && prompt_ids.empty()) fail("prompt produced no tokens");
    return p;
}

TextPresentation make_text_presentation_multi(Tokenizer &tok, const std::string &prompt,
                                              const std::vector<int32_t> &prompt_ids,
                                              const std::vector<std::array<int, 3>> &grids) {
    TextPresentation p;
    std::vector<std::vector<int32_t>> labels;
    std::vector<int> image_tokens;
    p.grids = grids;
    for (size_t i = 0; i < grids.size(); ++i) {
        if (grids[i][1] <= 0 || grids[i][2] <= 0 || grids[i][1] % edit::kVitMerge || grids[i][2] % edit::kVitMerge)
            fail("reference image grid must be a positive multiple of the 2x2 ViT merge");
        labels.push_back(tok.encode("<Picture " + std::to_string(i + 1) + ">: "));
        image_tokens.push_back(grids[i][1] * grids[i][2] / (edit::kVitMerge * edit::kVitMerge));
    }
    auto core = vhost::text_presentation_multi(labels, prompt_ids, image_tokens, edit::kVisionStartId,
                                               edit::kImageTokenId, edit::kVisionEndId);
    p.ids = std::move(core.ids);
    p.tags = std::move(core.tags);
    p.mm_types = std::move(core.mm_types);
    p.prompt_tokens = core.prompt_tokens;
    p.image_tokens = core.image_tokens;
    if (prompt.empty() && prompt_ids.empty()) fail("prompt produced no tokens");
    return p;
}

// Human-readable presentation string matching the GPU golden's
// template_text_utf8.  The special tokens stay as literal text; only the
// tokenizer turns them into ids.
std::string template_text(const std::string &prompt, bool with_image, int image_tokens) {
    if (!with_image) return prompt;
    std::string s = "<Picture 1>: <|vision_start|>";
    s.reserve(s.size() + size_t(image_tokens) * 13 + 32 + prompt.size());
    for (int i = 0; i < image_tokens; ++i) s += "<|image_pad|>";
    s += "<|vision_end|>";
    s += prompt;
    return s;
}

std::string template_text_multi(const std::string &prompt, const std::vector<int> &image_tokens) {
    std::string s;
    for (size_t i = 0; i < image_tokens.size(); ++i) {
        s += "<Picture " + std::to_string(i + 1) + ">: <|vision_start|>";
        s.reserve(s.size() + size_t(image_tokens[i]) * 13 + 32);
        for (int k = 0; k < image_tokens[i]; ++k) s += "<|image_pad|>";
        s += "<|vision_end|>";
    }
    s += prompt;
    return s;
}

std::vector<int32_t> truncate_prompt(Tokenizer &tok, const std::string &prompt, int limit, bool &truncated) {
    auto ids = tok.encode(prompt);
    truncated = false;
    if (int(ids.size()) <= limit) return ids;
    truncated = true;
    if (limit <= 0) return {};
    std::vector<size_t> starts;
    for (size_t i = 0; i < prompt.size(); ++i)
        if ((static_cast<unsigned char>(prompt[i]) & 0xC0) != 0x80) starts.push_back(i);
    size_t lo = 0, hi = starts.size();
    while (lo < hi) {
        size_t mid = (lo + hi + 1) / 2;
        size_t bytes = mid < starts.size() ? starts[mid] : prompt.size();
        if (int(tok.encode(prompt.substr(0, bytes)).size()) <= limit) lo = mid;
        else hi = mid - 1;
    }
    size_t bytes = lo < starts.size() ? starts[lo] : prompt.size();
    ids = tok.encode(prompt.substr(0, bytes));
    while (int(ids.size()) > limit) ids.pop_back();
    return ids;
}

std::vector<float> video_rows_to_latent(const std::vector<float> &rows, const vhost::Geometry &g) {
    return vhost::unpatchify_video(rows, vhost::kLatentChannels, g.latent_t, g.latent_h, g.latent_w);
}

std::vector<float> audio_rows_to_latent(const std::vector<float> &rows, int audio_t) {
    return vhost::audio_latent_from_rows(rows, audio_t);
}

// Centre crop to the aspect ratio of the output, so that the following resize does not stretch the picture.
// An image within 3% of the output aspect ratio is returned unchanged: the reference pipeline resizes such a
// picture straight to the canvas (e.g. 16:9 to 1344x768), and so do we.
Image crop_to_aspect(const Image &in, int out_w, int out_h) {
    int w = in.width, h = in.height;
    const double skew = (double(w) * out_h) / (double(h) * out_w);
    if (skew > 0.97 && skew < 1.03) return in;
    if (int64_t(w) * out_h > int64_t(h) * out_w) w = int((int64_t(h) * out_w + out_h / 2) / out_h);
    else h = int((int64_t(w) * out_h + out_w / 2) / out_w);
    w = std::max(1, std::min(w, in.width));
    h = std::max(1, std::min(h, in.height));
    if (w == in.width && h == in.height) return in;
    const int x0 = (in.width - w) / 2, y0 = (in.height - h) / 2;
    Image out;
    out.width = w;
    out.height = h;
    out.rgb.resize(size_t(w) * h * 3);
    for (int y = 0; y < h; ++y)
        std::memcpy(&out.rgb[size_t(y) * w * 3], &in.rgb[(size_t(y0 + y) * in.width + x0) * 3], size_t(w) * 3);
    return out;
}

struct RefVitInput {
    Image frame0, frame1;
    bool is_video_block = false;
    double timestamp = 0.0;
    std::array<int, 3> grid{1, 0, 0};
    std::vector<float> pixels;
};

struct RefEntry {
    vhost::Layout::RefKind kind = vhost::Layout::RefKind::image;
    Image prepared;
    std::vector<Image> prepared_frames;
    std::vector<RefVitInput> vit_inputs;
    Audio prepared_audio;
    bool has_audio = false;
    int ref_audio_t = 0;
    int height = 0, width = 0;
    int latent_t = 0, latent_h = 0, latent_w = 0;
    int rows = 0, audio_rows = 0;
    std::vector<float> latent, audio_latent;
    std::vector<float> clean_rows, noisy_rows, clean_audio_rows;
};

TextPresentation make_text_presentation_ref(Tokenizer &tok, const std::string &prompt,
                                            const std::vector<int32_t> &prompt_ids,
                                            const std::vector<RefEntry> &refs, std::string *tmpl_out = nullptr) {
    TextPresentation p;
    std::vector<vhost::PresentationPart> parts;
    std::string tmpl;
    int pic_idx = 0, aud_idx = 0, vid_idx = 0;
    auto add_label = [&](const std::string &label, int vision_tokens) {
        parts.push_back({tok.encode(label), vision_tokens});
        if (tmpl_out) {
            tmpl += label;
            if (vision_tokens > 0) {
                tmpl += "<|vision_start|>";
                for (int k = 0; k < vision_tokens; ++k) tmpl += "<|image_pad|>";
                tmpl += "<|vision_end|>";
            }
        }
    };
    for (const auto &ref : refs) {
        if (ref.kind == vhost::Layout::RefKind::image) {
            ++pic_idx;
            const auto &g = ref.vit_inputs.at(0).grid;
            if (g[1] <= 0 || g[2] <= 0 || g[1] % edit::kVitMerge || g[2] % edit::kVitMerge)
                fail("reference image grid must be a positive multiple of the 2x2 ViT merge");
            const int nv = g[1] * g[2] / (edit::kVitMerge * edit::kVitMerge);
            add_label("<Picture " + std::to_string(pic_idx) + ">: ", nv);
            p.grids.push_back(g);
        } else if (ref.kind == vhost::Layout::RefKind::audio) {
            ++aud_idx;
            add_label("<Audio " + std::to_string(aud_idx) + ">: ", 0);
        } else {  // video or video_audio
            if (ref.has_audio) {
                ++aud_idx;
                add_label("<Audio " + std::to_string(aud_idx) + ">: ", 0);
            }
            ++vid_idx;
            add_label("<Video " + std::to_string(vid_idx) + ">: ", 0);
            for (const auto &vi : ref.vit_inputs) {
                const auto &g = vi.grid;
                if (g[1] <= 0 || g[2] <= 0 || g[1] % edit::kVitMerge || g[2] % edit::kVitMerge)
                    fail("reference video ViT grid must be a positive multiple of the 2x2 ViT merge");
                char ts_buf[32];
                std::snprintf(ts_buf, sizeof(ts_buf), "<%.1f seconds>", vi.timestamp);
                const int nv = g[1] * g[2] / (edit::kVitMerge * edit::kVitMerge);
                add_label(ts_buf, nv);
                p.grids.push_back(g);
            }
        }
    }
    auto core = vhost::text_presentation_parts(parts, prompt_ids, edit::kVisionStartId, edit::kImageTokenId,
                                               edit::kVisionEndId);
    p.ids = std::move(core.ids);
    p.tags = std::move(core.tags);
    p.mm_types = std::move(core.mm_types);
    p.prompt_tokens = core.prompt_tokens;
    p.image_tokens = core.image_tokens;
    if (tmpl_out) {
        tmpl += prompt;
        *tmpl_out = std::move(tmpl);
    }
    if (prompt.empty() && prompt_ids.empty()) fail("prompt produced no tokens");
    return p;
}

class H3VideoModel : public ModelPlugin {
public:
    H3VideoModel(const std::string &model_dir, const ModelOptions &opt) {
        const double t0 = now_s();
        rt_ = std::make_unique<Runtime>(opt.device);
        dir_ = std::make_unique<ModelDir>(model_dir);
        {
            std::ifstream cfg(dir_->file("axdiffusion.json"));
            if (!cfg) fail("model directory has no axdiffusion.json");
            auto j = nlohmann::json::parse(cfg);
            if (j.contains("tasks")) {
                for (auto &s : j["tasks"]) {
                    Task t;
                    if (!parse_task(s.get<std::string>(), t))
                        fail("unsupported task in axdiffusion.json: " + s.get<std::string>());
                    configured_tasks_.push_back(t);
                }
            }
            if (configured_tasks_.empty()) configured_tasks_ = {Task::txt2video, Task::img2video};
            reference_short_edge_ = j.value("reference_short_edge", reference_short_edge_);
            if (reference_short_edge_ <= 0) fail("axdiffusion.json reference_short_edge must be positive");
            adaln_override_path_ = j.value("adaln_override", std::string());
        }
        presets_ = load_presets(*dir_);
        tok_ = std::make_unique<Tokenizer>(dir_->file("text_encoder/tokenizer/tokenizer.json"));
        double tp = now_s();
        auto phase = [&](const char *what) {
            AXD_LOG("%s: %.1f s", what, now_s() - tp);
            tp = now_s();
        };
        low_memory_ = opt.low_memory;
        text_w_ = load_text_weights(*dir_, low_memory_);
        phase("text encoder weights");
        dit_w_ = load_video_dit_weights(*dir_, low_memory_);
        if (!adaln_override_path_.empty()) {
            const std::string p = adaln_override_path_[0] == '/' ? adaln_override_path_ : dir_->file(adaln_override_path_);
            SafeTensors ov(p);
            int overridden = 0;
            for (int b = 0; b < kVideoLoraLayers; ++b) {
                const std::string kw1 = "blocks." + std::to_string(b) + ".adaln_proj.linear.weight";
                const std::string kb1 = "blocks." + std::to_string(b) + ".adaln_proj.linear.bias";
                const std::string kw2 = "b" + std::to_string(b) + ".adaln_w";
                const std::string kb2 = "b" + std::to_string(b) + ".adaln_b";
                const std::string kw = ov.has(kw1) ? kw1 : (ov.has(kw2) ? kw2 : std::string());
                const std::string kb = ov.has(kb1) ? kb1 : (ov.has(kb2) ? kb2 : std::string());
                if (!kw.empty() && !kb.empty()) {
                    dit_w_->adaln_w[size_t(b)] = to_bf16(to_f32(ov.get(kw)));
                    dit_w_->adaln_b[size_t(b)] = to_bf16(to_f32(ov.get(kb)));
                    ++overridden;
                }
            }
            if (ov.has("final_layer.adaln_proj.linear.weight") && ov.has("final_layer.adaln_proj.linear.bias")) {
                dit_w_->final_adaln_w = to_bf16(to_f32(ov.get("final_layer.adaln_proj.linear.weight")));
                dit_w_->final_adaln_b = to_bf16(to_f32(ov.get("final_layer.adaln_proj.linear.bias")));
            }
            AXD_LOG("adaln_override (%s): replaced %d block AdaLN projections", p.c_str(), overridden);
        }
        phase("video DiT weights");
        sol_w_ = load_sol_vae_weights(*dir_, low_memory_);
        phase("Sol VAE weights");
        audio_w_ = load_audio_vae_weights(*dir_, low_memory_);
        phase("audio VAE weights");
        // The two-stage preset streams the LTX refiner from disk, so its parts load only in low memory mode; a
        // resident process serves the single-stage presets and refuses the two-stage one.
        if (low_memory_ && dir_->exists("refine/stage15.safetensors")) {
            bridge_w_ = load_latent_bridge_weights(*dir_, low_memory_);
            phase("latent bridge weights");
        }
        if (low_memory_ && dir_->exists("refine/ltx_vae.safetensors")) {
            ltx_vae_w_ = load_ltx_vae_weights(*dir_, low_memory_);
            phase("LTX VAE weights");
        }
        if (low_memory_ && dir_->exists("refine/ltx_vae_encoder.safetensors")) {
            frame_enc_w_ = load_ltx_frame_encoder_weights(*dir_, low_memory_);
            phase("LTX frame encoder weights");
        }
        if (low_memory_ && dir_->exists("refine/ltx_dit/shared.safetensors")) {
            refiner_w_ = load_ltx_refiner_weights(*dir_, true);
            phase("LTX refiner weights");
        }
        if (low_memory_) {
            // One arena, as large as the largest phase; the phases of a request use it in turn.
            const size_t text = text_w_->embed_bank->bytes() + text_w_->stream_bytes();
            const size_t dit = dit_w_->shared->bytes() + dit_w_->stream_bytes();
            const size_t decode = sol_w_->bank->bytes() + audio_w_->bank->bytes();
            const size_t bridge = bridge_w_ ? bridge_w_->bank->bytes() : 0;
            const size_t ltx_vae = ltx_vae_w_ ? ltx_vae_w_->bank->bytes() : 0;
            const size_t refine = refiner_w_ ? refiner_w_->shared->bytes() + refiner_w_->stream_bytes() : 0;
            const size_t frame_enc = frame_enc_w_ ? frame_enc_w_->bank->bytes() : 0;
            const size_t need = std::max({text, dit, decode, bridge, ltx_vae, refine, frame_enc});
            // room for alignment and for the ends of slabs that the next tensor does not fit into
            const size_t bytes = (need + need / 16 + (size_t(256) << 20) + 4095) / 4096 * 4096;
            arena_ = std::make_unique<Arena>("weights", bytes, size_t(2) << 30);
            text_w_->embed_bank->place_in(*arena_);
            dit_w_->shared->place_in(*arena_);
            sol_w_->bank->place_in(*arena_);
            audio_w_->bank->place_in(*arena_);
            if (bridge_w_) bridge_w_->bank->place_in(*arena_);
            if (ltx_vae_w_) ltx_vae_w_->bank->place_in(*arena_);
            if (refiner_w_) refiner_w_->shared->place_in(*arena_);
            if (frame_enc_w_) frame_enc_w_->bank->place_in(*arena_);
            AXD_LOG("low memory: weight arena %.2f GiB in %zu slabs (text %.2f, DiT %.2f, decoders %.2f GiB)",
                    arena_->capacity() / 1073741824.0, arena_->slabs(), text / 1073741824.0, dit / 1073741824.0,
                    decode / 1073741824.0);
            phase("weight arena");
        }
        text_ = std::make_unique<TextEncoder>(*dir_, *text_w_);
        dit_ = std::make_unique<VideoDit>(*dir_, *dit_w_);
        sol_ = std::make_unique<SolVae>(*dir_, *sol_w_);
        audio_ = std::make_unique<AudioBigVGAN>(*dir_, *audio_w_);
        if (bridge_w_) bridge_ = std::make_unique<LatentBridge>(*dir_, *bridge_w_);
        if (ltx_vae_w_) ltx_vae_ = std::make_unique<LtxVideoDecoder>(*dir_, *ltx_vae_w_);
        if (refiner_w_) refiner_ = std::make_unique<LtxRefiner>(*dir_, *refiner_w_);
        if (frame_enc_w_) frame_enc_ = std::make_unique<LtxFrameEncoder>(*dir_, *frame_enc_w_);
        register_native_long_presets();
        {
            VideoLoraBase base;
            base.shared_path = dir_->file(dit_w_->fp8 ? "dit_fp8/shared.pt" : "dit/shared.safetensors");
            base.adaln_w = &dit_w_->adaln_w;
            base.adaln_b = &dit_w_->adaln_b;
            base.final_adaln_w = &dit_w_->final_adaln_w;
            base.final_adaln_b = &dit_w_->final_adaln_b;
            base.builtin_block_paths.reserve(kVideoLoraLayers);
            for (int b = 0; b < kVideoLoraLayers; ++b) {
                char rel[64];
                if (dit_w_->fp8) std::snprintf(rel, sizeof(rel), "dit_fp8/blocks/block%d.pt", b);
                else std::snprintf(rel, sizeof(rel), "dit/blocks/block%02d.safetensors", b);
                base.builtin_block_paths.push_back(dir_->file(rel));
            }
            video_lora_ = std::make_unique<VideoLoraManager>(opt.lora_dir, std::move(base),
                                                             std::max(1, std::min(opt.lora_cache, 2)));
        }
        phase("video kernels");
        load_s_ = now_s() - t0;
        size_t used = 0, total = 0;
        rt_->cmm(used, total);
        AXD_LOG("video ready in %.1f s, CMM %.2f / %.2f GiB", load_s_, used / 1073741824.0,
                total / 1073741824.0);
    }

    ~H3VideoModel() override {
        frame_enc_.reset();
        refiner_.reset();
        ltx_vae_.reset();
        bridge_.reset();
        frame_enc_w_.reset();
        refiner_w_.reset();
        ltx_vae_w_.reset();
        bridge_w_.reset();
        sol_.reset();
        audio_.reset();
        audio_vae_enc_.reset();
        video_vae_enc_.reset();
        vae_enc_.reset();
        vit_.reset();
        dit_.reset();
        text_.reset();
        audio_w_.reset();
        sol_w_.reset();
        dit_w_.reset();
        text_w_.reset();
        arena_.reset();
        dir_.reset();
        rt_.reset();
    }

    ModelInfo info() const override {
        ModelInfo i;
        i.arch = "minimax-h3-video";
        i.name = "minimax-h3-video";
        i.tasks = configured_tasks_;
        auto add_unique_size = [&](int w, int h) {
            for (const auto &sz : i.sizes)
                if (sz[0] == w && sz[1] == h) return;
            i.sizes.push_back({w, h});
        };
        for (auto &p : presets_) {
            if (p.refined) {  // listed by the size of the finished video
                const bool ready = two_stage_ready();
                if (ready) add_unique_size(p.out_width, p.out_height);
                const std::string why =
                    ready ? std::string()
                          : (p.name + (low_memory_ ? " needs the refine/ files in the model directory"
                                                   : " runs in low memory mode only (--memory low)"));
                i.presets.push_back({p.name, p.out_width, p.out_height, p.duration, ready, why});
                continue;
            }
            if (p.sol_ready) add_unique_size(p.width, p.height);
            i.presets.push_back({p.name, p.width, p.height, p.duration, p.sol_ready, p.not_ready_reason});
        }
        auto g = vhost::video_geometry(3.0, 864, 480);
        if (supports_ref2video())
            i.max_prompt_tokens = std::min(
                text_->max_tokens(),
                dit_->max_text_rows(g, std::vector<std::array<int, 2>>{{reference_short_edge_ / 16,
                                                                       reference_short_edge_ / 16}},
                                    true));
        else
            i.max_prompt_tokens = std::min(text_->max_tokens(), dit_->max_text_rows(g, 0, true));
        i.max_references = supports_ref2video() ? 3 : 1;
        i.lora = dit_->max_sequence_rows(true) > 0;
        i.multi_seed = true;
        i.stop_step = true;
        i.embedding_cache = true;
        i.seed_modes = {"native", "pyramid"};
        return i;
    }

    std::vector<std::string> loras() const override {
        return video_lora_ ? video_lora_->available() : std::vector<std::string>{};
    }

    PromptBudget prompt_budget(const std::string &prompt, int width, int height,
                               const std::vector<std::array<int, 2>> &reference_sizes) const override {
        PromptBudget b;
        auto g = vhost::video_geometry(3.0, width, height);
        int overhead = 0;
        std::vector<std::array<int, 2>> latent_hw;
        if (supports_ref2video()) {
            for (auto s : reference_sizes) {
                auto prepared = vhost::reference_image_size(s[0], s[1], reference_short_edge_);
                const int lh = prepared[1] / 16, lw = prepared[0] / 16;
                latent_hw.push_back({lh, lw});
                overhead += int(tok_->encode("<Picture " + std::to_string(latent_hw.size()) + ">: ").size()) + 2;
                overhead += (lh / 2) * (lw / 2);
            }
        } else if (!reference_sizes.empty()) {
            auto label = tok_->encode("<Picture 1>: ");
            overhead = int(label.size()) + 2 + (height / 16) * (width / 16) / 4;
        }
        const int max_text = std::min(
            text_->max_tokens(),
            supports_ref2video() ? dit_->max_text_rows(g, latent_hw, true)
                                 : dit_->max_text_rows(g, reference_sizes.empty() ? 0 : 1, true));
        b.limit = std::max(0, max_text - overhead);
        b.tokens = int(tok_->encode(prompt).size());
        if (b.tokens > b.limit) {
            bool truncated = false;
            truncate_prompt(*tok_, prompt, b.limit, truncated);
            b.cut_chars = 0;
            std::vector<size_t> starts;
            for (size_t i = 0; i < prompt.size(); ++i)
                if ((static_cast<unsigned char>(prompt[i]) & 0xC0) != 0x80) starts.push_back(i);
            size_t lo = 0, hi = starts.size();
            while (lo < hi) {
                size_t mid = (lo + hi + 1) / 2;
                size_t bytes = mid < starts.size() ? starts[mid] : prompt.size();
                if (int(tok_->encode(prompt.substr(0, bytes)).size()) <= b.limit) lo = mid;
                else hi = mid - 1;
            }
            b.cut_chars = int(lo);
        }
        return b;
    }

    double load_seconds() const override { return load_s_; }
    bool two_stage_ready() const { return refiner_ && bridge_ && ltx_vae_; }
    Runtime &runtime() override { return *rt_; }

    // A two-stage preset is requested by the size of the finished video; stage 1 then runs on the preset's own
    // (half-size) canvas. When a single-stage Sol preset also exists for the same output size/duration (e.g.
    // 768p/16:9/5s), low-memory txt2video / single-first-frame img2video prefer two-stage while resident mode,
    // dual/last-frame img2video, and ref2video fall back cleanly to the single-stage preset.
    Request resolve_canvas_request(const Request &req) const {
        const int frame_count = req.frames > 1 ? req.frames : int(std::llround(3.0 * kVideoFps));
        auto has_single_stage = [&](int w, int h) {
            const int fc = vhost::video_geometry_frames(frame_count, w, h).frame_count;
            for (const auto &sp : presets_)
                if (!sp.refined && sp.sol_ready && sp.width == w && sp.height == h && sp.frame_count == fc)
                    return true;
            return false;
        };
        const bool two_stage_task_ok =
            req.task == Task::txt2video ||
            (req.task == Task::img2video && req.images.size() <= 1 &&
             (req.keyframe_indices.empty() || req.keyframe_indices[0] == 0));
        for (auto &p : presets_) {
            if (!p.refined) continue;
            const bool frames_match =
                vhost::video_geometry_frames(frame_count, p.width, p.height).frame_count == p.frame_count;
            if (p.out_width == req.width && p.out_height == req.height && frames_match) {
                const bool fallback = has_single_stage(req.width, req.height);
                if (!two_stage_ready()) {
                    if (fallback) continue;
                    fail("preset " + p.name + (low_memory_ ? " needs the refine/ files in the model directory"
                                                           : " runs in low memory mode only (--memory low)"));
                }
                if ((req.single_stage || !two_stage_task_ok) && fallback) continue;
                Request canvas = req;
                canvas.width = p.width;
                canvas.height = p.height;
                return canvas;
            }
            if (p.width == req.width && p.height == req.height && frames_match)
                fail("preset " + p.name + " makes a " + std::to_string(p.out_width) + "x" +
                     std::to_string(p.out_height) + " video; request that size");
        }
        return req;
    }

    Result run(const Request &req, Progress &progress) override {
        const Request canvas = resolve_canvas_request(req);
        Result out;
        run_canvas_batch(canvas, {canvas.seed}, progress, [&](size_t, Result &&res) { out = std::move(res); });
        return out;
    }

    std::vector<Result> run_batch(
        const Request &req, Progress &progress,
        const std::function<void(size_t index, Result &&result)> &on_item_done = {}) override {
        const Request canvas = resolve_canvas_request(req);
        const std::vector<uint64_t> seeds = canvas.seeds.empty() ? std::vector<uint64_t>{canvas.seed} : canvas.seeds;
        std::vector<Result> out;
        if (!on_item_done) out.resize(seeds.size());
        run_canvas_batch(canvas, seeds, progress, [&](size_t idx, Result &&res) {
            if (on_item_done) on_item_done(idx, std::move(res));
            else out[idx] = std::move(res);
        });
        return out;
    }

    void run_canvas_batch(const Request &req, const std::vector<uint64_t> &seeds, Progress &progress,
                          const std::function<void(size_t index, Result &&result)> &emit) {
        if (seeds.empty() || seeds.size() > 8) fail("video batch seeds count must be between 1 and 8");
        const size_t K = seeds.size();
        const bool is_batch = K > 1;
        if (std::find(configured_tasks_.begin(), configured_tasks_.end(), req.task) == configured_tasks_.end())
            fail(std::string("task ") + task_name(req.task) + " is not supported by this model");
        const bool is_ref = req.task == Task::ref2video;
        if (req.task == Task::img2video && req.images.empty()) fail("img2video needs --image first.png");
        if (is_ref && req.images.empty() && req.videos.empty() && req.audios.empty())
            fail("ref2video needs at least one reference (--image, --ref-video, or --ref-audio)");
        if (req.task == Task::txt2video && (!req.images.empty() || !req.videos.empty() || !req.audios.empty()))
            fail("txt2video does not accept images/videos/audios; use --task img2video or --task ref2video");
        if (req.task == Task::img2video && (!req.videos.empty() || !req.audios.empty()))
            fail("img2video does not accept reference videos/audios; use --task ref2video");
        if (req.prompt.empty()) fail("prompt is empty");
        std::vector<int> keyframe_indices;
        if (req.task == Task::img2video) {
            if (req.images.size() > 2) fail("img2video takes a first frame, a last frame, or both");
            keyframe_indices = !req.keyframe_indices.empty() ? req.keyframe_indices
                               : req.images.size() == 2       ? std::vector<int>{0, -1}
                                                              : std::vector<int>{0};
            if (keyframe_indices.size() != req.images.size() || !vhost::valid_keyframe_indices(keyframe_indices))
                fail("img2video keyframes must be the first frame, the last frame, or both (in that order)");
        }
        if (is_ref) {
            if (req.images.size() > 3)
                fail("ref2video accepts at most three reference images, got " + std::to_string(req.images.size()));
            if (req.videos.size() > 3)
                fail("ref2video accepts at most three reference videos, got " + std::to_string(req.videos.size()));
            if (req.audios.size() > 3)
                fail("ref2video accepts at most three reference audios, got " + std::to_string(req.audios.size()));
        }
        const int steps = req.steps ? req.steps : 4;
        if (steps < 1 || steps > 50) fail("video steps must be between 1 and 50");
        if (req.stop_step < 0 || req.stop_step > steps) fail("stop_step must be between 0 and steps");
        const int eff_steps = (req.stop_step > 0 && req.stop_step < steps) ? req.stop_step : steps;
        if (req.blocks) fail("--blocks is not supported by the video model");
        const VideoLoraSet *lora_set = nullptr;
        if (!req.loras.empty()) {
            if (!video_lora_) fail("video LoRA manager is not initialized");
            lora_set = &video_lora_->get(req.loras);
        }
        const bool use_lora = lora_set ? lora_set->has_blocks : (steps == 4);

        const int frame_count = req.frames > 1 ? req.frames : int(std::llround(3.0 * kVideoFps));
        auto g = vhost::video_geometry_frames(frame_count, req.width, req.height);
        const Preset &preset = select_preset(req.width, req.height, g);
        if (!preset.sol_ready && !preset.refined)
            fail(preset.not_ready_reason.empty()
                     ? "preset " + preset.name + " has no Sol VAE decoder kernels in this model directory"
                     : preset.not_ready_reason);
        if (preset.refined) progress("two-stage");  // lets the server weigh the stages of the two-stage flow
        if (preset.frame_count == g.frame_count) {
            if (g.latent_t != preset.latent_t || g.latent_h != preset.latent_h || g.latent_w != preset.latent_w ||
                g.audio_t != preset.audio_t)
                fail("config/presets.json geometry disagrees with host video geometry for " + preset.name);
        }

        rt_->bind_thread();
        Result r;
        const double t_all = now_s();
        const int cond_frames = req.task == Task::img2video ? int(req.images.size()) : 0;
        // Every keyframe is cropped/resized to the target canvas and shown to Qwen as its own picture.
        std::vector<std::array<int, 3>> keyframe_grids(size_t(cond_frames),
                                                       std::array<int, 3>{1, req.height / 16, req.width / 16});
        std::vector<RefEntry> refs;
        std::vector<vhost::RefBlockSpec> ref_blocks;
        bool is_image_only_ref = is_ref && req.videos.empty() && req.audios.empty();
        int ref_image_count = 0, ref_video_count = 0, ref_audio_count = 0;
        if (is_ref) {
            std::vector<RefItem> ordered = req.ref_items;
            if (ordered.empty()) {
                for (size_t i = 0; i < req.images.size(); ++i) ordered.push_back({RefKind::image, i, false});
                for (size_t i = 0; i < req.videos.size(); ++i) ordered.push_back({RefKind::video, i, true});
                for (size_t i = 0; i < req.audios.size(); ++i) ordered.push_back({RefKind::audio, i, false});
            }
            auto normalize_ref_audio = [](const Audio &src, double max_seconds) -> Audio {
                if (src.channels <= 0 || src.samples.empty()) return {};
                Audio out = src;
                if (out.sample_rate != 32000)
                    fail("reference audio must be 32000 Hz, got " + std::to_string(out.sample_rate) + " Hz");
                size_t frames = out.samples.size() / size_t(out.channels);
                if (max_seconds > 0.0) {
                    const size_t cap = size_t(std::ceil(max_seconds * 32000.0));
                    if (frames > cap) {
                        frames = cap;
                        out.samples.resize(frames * size_t(out.channels));
                    }
                }
                if (out.channels != 2) {
                    std::vector<float> stereo(frames * 2);
                    for (size_t i = 0; i < frames; ++i) {
                        const float l = out.samples[i * size_t(out.channels)];
                        const float r = out.channels >= 2 ? out.samples[i * size_t(out.channels) + 1] : l;
                        stereo[i * 2 + 0] = l;
                        stereo[i * 2 + 1] = r;
                    }
                    out.channels = 2;
                    out.samples = std::move(stereo);
                }
                return out;
            };
            for (const auto &item : ordered) {
                if (item.kind == RefKind::image) {
                    if (item.index >= req.images.size()) fail("ref_items image index out of range");
                    RefEntry ref;
                    ref.kind = vhost::Layout::RefKind::image;
                    auto target = vhost::reference_image_size(req.images[item.index].width,
                                                              req.images[item.index].height, reference_short_edge_);
                    ref.width = target[0];
                    ref.height = target[1];
                    ref.prepared = edit::resize_lanczos(req.images[item.index], ref.width, ref.height);
                    ref.latent_t = 1;
                    ref.latent_h = ref.height / 16;
                    ref.latent_w = ref.width / 16;
                    ref.rows = (ref.latent_h / 2) * (ref.latent_w / 2);
                    RefVitInput vi;
                    vi.frame0 = ref.prepared;
                    vi.is_video_block = false;
                    vi.grid = {1, ref.height / edit::kVitPatch, ref.width / edit::kVitPatch};
                    ref.vit_inputs.push_back(std::move(vi));
                    ref_blocks.push_back({vhost::Layout::RefKind::image, 1, ref.latent_h, ref.latent_w, 0});
                    refs.push_back(std::move(ref));
                    ++ref_image_count;
                } else if (item.kind == RefKind::audio) {
                    if (item.index >= req.audios.size()) fail("ref_items audio index out of range");
                    RefEntry ref;
                    ref.kind = vhost::Layout::RefKind::audio;
                    ref.prepared_audio = normalize_ref_audio(req.audios[item.index], 0.0);
                    if (ref.prepared_audio.samples.empty()) fail("reference audio is empty");
                    const size_t nf = ref.prepared_audio.samples.size() / 2;
                    ref.has_audio = true;
                    ref.ref_audio_t = std::max(1, int((nf + vhost::kAudioHop - 1) / vhost::kAudioHop));
                    ref.audio_rows = 2 * ref.ref_audio_t;
                    ref_blocks.push_back({vhost::Layout::RefKind::audio, 0, 0, 0, ref.ref_audio_t});
                    refs.push_back(std::move(ref));
                    ++ref_audio_count;
                } else if (item.kind == RefKind::video) {
                    if (item.index >= req.videos.size()) fail("ref_items video index out of range");
                    const Video &vid = req.videos[item.index];
                    if (vid.frames.empty()) fail("reference video has no frames");
                    const int vw = vid.width > 0 ? vid.width : vid.frames.front().width;
                    const int vh = vid.height > 0 ? vid.height : vid.frames.front().height;
                    auto canvas = vhost::ref_video_canvas(vw, vh, reference_short_edge_);
                    const int avail_n = std::min<int>(int(vid.frames.size()), g.frame_count);
                    const int aligned_n = vhost::align_ref_video_frames(avail_n);
                    RefEntry ref;
                    ref.width = canvas[0];
                    ref.height = canvas[1];
                    ref.prepared_frames.reserve(size_t(aligned_n));
                    for (int fi = 0; fi < aligned_n; ++fi) {
                        const auto &src_f = vid.frames[size_t(fi)];
                        if (src_f.width == ref.width && src_f.height == ref.height)
                            ref.prepared_frames.push_back(src_f);
                        else
                            ref.prepared_frames.push_back(edit::resize_lanczos(src_f, ref.width, ref.height));
                    }
                    ref.latent_t = vhost::video_latent_t(aligned_n);
                    ref.latent_h = ref.height / 16;
                    ref.latent_w = ref.width / 16;
                    ref.rows = ref.latent_t * (ref.latent_h / 2) * (ref.latent_w / 2);
                    const auto vblocks = vhost::ref_video_vit_blocks(aligned_n, kVideoFps);
                    ref.vit_inputs.reserve(vblocks.size());
                    for (const auto &vb : vblocks) {
                        RefVitInput vi;
                        vi.frame0 = ref.prepared_frames[size_t(vb.frame0)];
                        vi.frame1 = ref.prepared_frames[size_t(vb.frame1)];
                        vi.is_video_block = true;
                        vi.timestamp = vb.timestamp;
                        vi.grid = {1, ref.height / edit::kVitPatch, ref.width / edit::kVitPatch};
                        ref.vit_inputs.push_back(std::move(vi));
                    }
                    if (item.include_audio && !vid.audio.samples.empty()) {
                        ref.prepared_audio =
                            normalize_ref_audio(vid.audio, double(aligned_n) / double(kVideoFps) + 0.05);
                        if (!ref.prepared_audio.samples.empty()) {
                            const size_t nf = ref.prepared_audio.samples.size() / 2;
                            ref.has_audio = true;
                            ref.ref_audio_t = std::max(1, int((nf + vhost::kAudioHop - 1) / vhost::kAudioHop));
                            ref.audio_rows = 2 * ref.ref_audio_t;
                            ++ref_audio_count;
                        }
                    }
                    ref.kind = ref.has_audio ? vhost::Layout::RefKind::video_audio : vhost::Layout::RefKind::video;
                    ref_blocks.push_back({ref.kind, ref.latent_t, ref.latent_h, ref.latent_w, ref.ref_audio_t});
                    refs.push_back(std::move(ref));
                    ++ref_video_count;
                }
            }
            if (refs.empty()) fail("ref2video produced no reference blocks");
        }
        // Keep the host-side tensors that feed the sampler so AXD_DUMP_DIR can write
        // the same keys as the GPU golden cases.
        std::vector<float> keyframe_latent, keyframe_clean_rows, keyframe_noisy_rows;
        std::vector<uint16_t> keyframe_clean_hidden, keyframe_noisy_hidden;
        std::vector<float> initial_video_noise_raw, initial_video_noise_rows, initial_audio_noise_rows;
        std::vector<float> vit_pixels;
        std::array<int, 3> image_grid{1, 0, 0};

        // stages 1.5 and 2 of a two-stage preset: bridge into the refiner latent space, then refine
        auto refine_stages = [&](const std::vector<float> &latent, uint64_t refine_seed, Result &res_out,
                                 std::vector<float> &ltx, int &ltx_t) {
            if (!preset.refined) return;
            if (!bridge_ || !ltx_vae_ || !refiner_)
                fail("preset " + preset.name +
                     " needs the refiner files (refine/stage15.safetensors, refine/ltx_dit, refine/ltx_prompt.safetensors, "
                     "refine/ltx_vae.safetensors)");
            const std::string injected_ltx = debug_load_path("stage15_ltx_latent");
            if (!injected_ltx.empty()) {
                // debugging: start the refiner from a saved stage 1.5 result
                ltx = read_float_file(injected_ltx, "AXD_LOAD_stage15_ltx_latent", "stage15_ltx_latent");
                ltx_t = int(ltx.size() / (size_t(128) * g.latent_h * g.latent_w));
            } else {
                // stage 1.5: 2x latent upscaler, then the adapter into the refiner's latent space
                progress("bridge", 0, 1);
                PhaseScope phase = bridge_phase(res_out);
                LatentBridge::Timing bt;
                std::vector<float> upscaled;
                ltx = bridge_->run(latent, g.latent_t, g.latent_h, g.latent_w, g.frame_count, ltx_t, bt,
                                   debug_dump_dir().empty() ? nullptr : &upscaled);
                phase.end();
                res_out.seconds["upscale"] = bt.upscale;
                res_out.seconds["adapt"] = bt.adapt;
                AXD_LOG("video bridge: upscale %.2f s, adapter %.2f s, refiner latent %dx%dx%d", bt.upscale, bt.adapt,
                        ltx_t, g.latent_h, g.latent_w);
                if (!upscaled.empty())
                    dump_f32("stage15_upscaled.safetensors",
                             {1, vhost::kLatentChannels, g.latent_t, 2 * g.latent_h, 2 * g.latent_w}, upscaled);
                dump_f32("stage15_ltx_latent.safetensors", {1, 128, ltx_t, g.latent_h, g.latent_w}, ltx);
            }
            // An image-conditioned video that starts from a given picture: that picture, encoded at the size of the
            // finished video, becomes the first latent frame and stays fixed while the refiner works on the rest.
            const auto first = std::find(keyframe_indices.begin(), keyframe_indices.end(), 0);
            const bool keep_first = cond_frames > 0 && first != keyframe_indices.end();
            if (keep_first) {
                if (!frame_enc_)
                    fail("preset " + preset.name +
                         " needs refine/ltx_vae_encoder.safetensors for an image-to-video request");
                const Image &src = req.images[size_t(first - keyframe_indices.begin())];
                const double te = now_s();
                PhaseScope enc_phase = frame_encoder_phase(res_out);
                const Image frame0 = edit::resize_lanczos(crop_to_aspect(src, preset.out_width, preset.out_height),
                                                          preset.out_width, preset.out_height);
                dump_tensor("first_frame_image.safetensors", "U8", {frame0.height, frame0.width, 3}, frame0.rgb.data(),
                            frame0.rgb.size());
                const auto f0 = frame_enc_->encode(frame0);
                dump_f32("first_frame_latent.safetensors", {128, g.latent_h, g.latent_w}, f0);
                enc_phase.end();
                const size_t hw = size_t(g.latent_h) * g.latent_w;
                if (f0.size() != size_t(128) * hw) fail("the first-frame latent does not match the refiner canvas");
                for (int c = 0; c < 128; ++c)
                    std::copy(&f0[size_t(c) * hw], &f0[size_t(c + 1) * hw], &ltx[size_t(c) * ltx_t * hw]);
                res_out.seconds["first_frame_encode"] = now_s() - te;
                AXD_LOG("video first frame encoded at %dx%d: %.2f s", preset.out_width, preset.out_height,
                        now_s() - te);
            }
            // stage 2: the refiner denoises the adapter's latent
            const int refine_steps = preset.refine_sigmas.size() >= 2 ? int(preset.refine_sigmas.size()) - 1 : 3;
            progress("refine", 0, refine_steps);
            PhaseScope refine = refine_phase(res_out);
            LtxRefiner::Timing rt;
            // a video that starts from a given image keeps its first latent frame as the refiner's clean condition
            ltx = refiner_->run(ltx, ltx_t, g.latent_h, g.latent_w, refine_seed, keep_first, preset.refine_sigmas, rt,
                                &progress, "refine");
            refine.end();
            res_out.seconds["refine"] = rt.steps;
            res_out.metrics["refine_prepare_s"] = rt.prepare;
            res_out.metrics["refine_blocks_s"] = rt.blocks;
            res_out.metrics["refine_weight_wait_s"] = rt.wait;
            AXD_LOG("video refine: %d steps %.2f s (blocks %.2f s, waited %.2f s for weights, read time %.2f s), "
                    "prepare %.2f s",
                    rt.step_count, rt.steps, rt.blocks, rt.wait, rt.io, rt.prepare);
            dump_f32("stage2_ltx_latent.safetensors", {1, 128, ltx_t, g.latent_h, g.latent_w}, ltx);
        };

        // Final-latent injection is a decoder-only debugging path.  It is useful when a failure has
        // already been localized past the sampler.
        const std::string injected_video = debug_load_path("final_video_latent");
        const std::string injected_audio = debug_load_path("final_audio_latent");
        if (!injected_video.empty() || !injected_audio.empty()) {
            if (injected_video.empty() || injected_audio.empty())
                fail("AXD_LOAD_final_video_latent and AXD_LOAD_final_audio_latent must be supplied together");
            auto latent = read_float_file(injected_video, "AXD_LOAD_final_video_latent", "final_video_latent");
            auto alat = read_float_file(injected_audio, "AXD_LOAD_final_audio_latent", "final_audio_latent");
            if (int(latent.size()) != size_t(vhost::kLatentChannels) * g.latent_t * g.latent_h * g.latent_w)
                fail("final video latent has " + std::to_string(latent.size()) + " values, expected " +
                     std::to_string(size_t(vhost::kLatentChannels) * g.latent_t * g.latent_h * g.latent_w));
            if (int(alat.size()) != size_t(vhost::kAudioChannels) * 2 * g.audio_t)
                fail("final audio latent has " + std::to_string(alat.size()) + " values, expected " +
                     std::to_string(size_t(vhost::kAudioChannels) * 2 * g.audio_t));
            std::vector<float> ltx;
            int ltx_t = 0;
            refine_stages(latent, seeds[0], r, ltx, ltx_t);
            progress("vae", 0, 1);
            decode_and_finish(latent, alat, g, r, progress, t_all, preset.refined ? &ltx : nullptr, ltx_t);
            emit(0, std::move(r));
            return;
        }

        if (progress.cancel) throw Cancelled();
        progress("text_encoder");
        double t0 = now_s();
        auto text_capacity = [&]() {
            const int dit_rows = is_ref ? dit_->max_text_rows(g, ref_blocks, use_lora)
                                        : dit_->max_text_rows(g, cond_frames, use_lora);
            int cap = std::min(text_->max_tokens(), dit_rows);
            if (dit_->max_refiner_rows() > 0) cap = std::min(cap, dit_->max_refiner_rows());
            return cap;
        };
        // If reference videos push the Qwen ViT token count past the token-refiner capacity, downscale ONLY the
        // ViT copies of reference video frames (keeping multiples of 32) so the prompt & refiner stay in budget.
        if (is_ref && ref_video_count > 0) {
            const int cap = text_capacity();
            int non_vid_tokens = 128;  // reserve room for prompt + labels
            int vid_tokens = 0;
            for (const auto &ref : refs) {
                if (ref.kind == vhost::Layout::RefKind::image) {
                    const auto &gr = ref.vit_inputs[0].grid;
                    non_vid_tokens += (gr[1] / edit::kVitMerge) * (gr[2] / edit::kVitMerge) + 12;
                } else if (ref.kind == vhost::Layout::RefKind::audio) {
                    non_vid_tokens += 12;
                } else {
                    non_vid_tokens += 12 + int(ref.vit_inputs.size()) * 12;
                    for (const auto &vi : ref.vit_inputs)
                        vid_tokens += (vi.grid[1] / edit::kVitMerge) * (vi.grid[2] / edit::kVitMerge);
                }
            }
            const int vid_budget = cap - non_vid_tokens;
            if (vid_budget > 0 && vid_tokens > vid_budget) {
                const double scale = std::sqrt(double(vid_budget) / double(vid_tokens));
                for (auto &ref : refs) {
                    if (ref.kind != vhost::Layout::RefKind::video && ref.kind != vhost::Layout::RefKind::video_audio)
                        continue;
                    const int vw = std::max(64, int(std::floor(ref.width * scale / 32.0)) * 32);
                    const int vh = std::max(64, int(std::floor(ref.height * scale / 32.0)) * 32);
                    for (auto &vi : ref.vit_inputs) {
                        vi.frame0 = edit::resize_lanczos(vi.frame0, vw, vh);
                        vi.frame1 = edit::resize_lanczos(vi.frame1, vw, vh);
                        vi.grid = {1, vh / edit::kVitPatch, vw / edit::kVitPatch};
                    }
                }
                AXD_LOG("ref2video: scaled reference video ViT frames to fit %d-row text budget", cap);
            }
        }
        std::string tmpl_text;
        auto build_presentation = [&](const std::vector<int32_t> &ids) {
            if (is_ref) return make_text_presentation_ref(*tok_, req.prompt, ids, refs, &tmpl_text);
            if (cond_frames > 1) return make_text_presentation_multi(*tok_, req.prompt, ids, keyframe_grids);
            return make_text_presentation(*tok_, req.prompt, ids, req.width, req.height, cond_frames != 0);
        };
        auto prompt_ids = truncate_prompt(*tok_, req.prompt, text_capacity(), r.truncated);
        auto pres = build_presentation(prompt_ids);
        const int max_text = text_capacity();
        if (int(pres.ids.size()) > max_text) {
            const int overhead = int(pres.ids.size()) - int(prompt_ids.size());
            prompt_ids = truncate_prompt(*tok_, req.prompt, max_text - overhead, r.truncated);
            pres = build_presentation(prompt_ids);
            if (int(pres.ids.size()) > max_text) {
                if (cond_frames > 1)
                    fail("first+last keyframes at " + std::to_string(req.width) + "x" + std::to_string(req.height) +
                         " for " + std::to_string(frame_count) +
                         " frames exceed the longest video sequence; use 3 s, a 4:3/1:1/3:4 canvas, or 480p");
                fail("prompt template exceeds the DiT text budget");
            }
        }
        r.token_ids = pres.ids;
        if (!is_ref) {
            if (cond_frames > 1) {
                std::vector<int> per_image;
                for (auto grid : keyframe_grids)
                    per_image.push_back(grid[1] * grid[2] / (edit::kVitMerge * edit::kVitMerge));
                tmpl_text = template_text_multi(req.prompt, per_image);
            } else {
                tmpl_text = template_text(req.prompt, cond_frames != 0, pres.image_tokens);
            }
        }
        std::vector<int64_t> ids64(pres.ids.begin(), pres.ids.end());
        dump_tensor("input_ids.safetensors", "I64", {int64_t(ids64.size())}, ids64.data(),
                    ids64.size() * sizeof(int64_t));
        std::vector<int64_t> tags64(pres.tags.begin(), pres.tags.end());
        dump_tensor("token_tags.safetensors", "I64", {int64_t(tags64.size())}, tags64.data(),
                    tags64.size() * sizeof(int64_t));
        Image prepared;
        std::vector<Image> keyframes_prepared;
        for (int i = 0; i < cond_frames; ++i)
            keyframes_prepared.push_back(
                edit::resize_lanczos(crop_to_aspect(req.images[i], req.width, req.height), req.width, req.height));
        if (cond_frames) prepared = keyframes_prepared[0];

        // Cache #1 (host RAM, 0 CMM): key = SHA256(task, width, height, prompt, presentation, prepared images)
        std::vector<const Image *> prepared_ptrs;
        if (is_ref) {
            for (const auto &ref : refs) {
                for (const auto &vi : ref.vit_inputs) {
                    prepared_ptrs.push_back(&vi.frame0);
                    if (vi.is_video_block) prepared_ptrs.push_back(&vi.frame1);
                }
            }
        } else {
            for (const auto &kf : keyframes_prepared) prepared_ptrs.push_back(&kf);
        }
        const std::string text_load = debug_load_path("text_hidden");
        const bool use_text_cache = debug_dump_dir().empty() && text_load.empty();
        const Sha256Digest text_key = video_text_cache_key(req.task, req.width, req.height, req.prompt, pres.ids,
                                                           pres.tags, pres.mm_types, prepared_ptrs);

        std::shared_ptr<const TextCacheEntry> cached_text = use_text_cache ? text_cache_.get(text_key) : nullptr;
        std::vector<uint16_t> owned_text_hidden, owned_refined_text;
        const std::vector<uint16_t> *text_hidden_ptr = nullptr;
        const std::vector<uint16_t> *refined_text_ptr = nullptr;
        std::optional<PhaseScope> dit_phase;

        const std::string cur_refiner_key = (lora_set && lora_set->has_refiner) ? lora_set->key : std::string();
        if (cached_text) {
            AXD_LOG("text cache hit");
            text_hidden_ptr = &cached_text->text_hidden;
            r.seconds["text_encoder"] = 0.0;
            r.metrics["text_cache_hit"] = 1.0;
            if (cached_text->refiner_lora_key == cur_refiner_key) {
                refined_text_ptr = &cached_text->refined_text;
                r.seconds["text_refiner"] = 0.0;
            } else {
                progress("text_refiner");
                t0 = now_s();
                dit_phase.emplace(this->dit_phase(r));
                owned_refined_text = dit_->refine_text_rows(cached_text->text_hidden, int(pres.ids.size()), lora_set);
                r.seconds["text_refiner"] = now_s() - t0;
                AXD_LOG("video text_refiner (LoRA): %.2f s", r.seconds["text_refiner"]);
                refined_text_ptr = &owned_refined_text;
            }
        } else {
            r.metrics["text_cache_hit"] = 0.0;
            if (!text_load.empty()) {
                owned_text_hidden = read_bf16_file(text_load, "AXD_LOAD_text_hidden", "text_encoder_hidden_states");
                if (owned_text_hidden.size() != pres.ids.size() * size_t(kDitTextDim))
                    fail("AXD_LOAD_text_hidden has " + std::to_string(owned_text_hidden.size() / kDitTextDim) +
                         " rows, expected " + std::to_string(pres.ids.size()));
            } else if (is_ref) {
                if (pres.grids.empty()) {
                    // Audio-only Ref2VA: no vision blocks enter Qwen3-VL.
                    PhaseScope phase = text_phase(r);
                    owned_text_hidden = text_->encode(pres.ids);
                } else {
                    if (!VisionEncoder::available(*dir_) || !text_->supports_vision())
                        fail("ref2video text encoding needs the image model's ViT/deepstack kernels");
                    if (!vit_) vit_ = std::make_unique<VisionEncoder>(*dir_);
                    std::vector<uint16_t> merger, ds[3];
                    TextVision tv;
                    for (int i = 0; i < int(pres.mm_types.size()); ++i)
                        if (pres.mm_types[i] == 1) tv.rows.push_back(i);
                    for (auto &ref : refs) {
                        for (auto &vi : ref.vit_inputs) {
                            std::array<int, 3> grid{};
                            vi.pixels = vi.is_video_block
                                            ? edit::vit_pixel_values_video_block(vi.frame0, vi.frame1, grid)
                                            : edit::vit_pixel_values(vi.frame0, grid);
                            if (grid != vi.grid) fail("reference ViT grid disagrees with the presentation grid");
                            auto f = vit_->encode(vi.pixels, grid[1], grid[2]);
                            const size_t tokens = size_t(grid[1] / edit::kVitMerge) * (grid[2] / edit::kVitMerge);
                            if (f.merger.size() != tokens * kDitTextDim)
                                fail("vision token count does not match its reference grid");
                            merger.insert(merger.end(), f.merger.begin(), f.merger.end());
                            for (int k = 0; k < 3; ++k)
                                ds[k].insert(ds[k].end(), f.deepstack[k].begin(), f.deepstack[k].end());
                        }
                    }
                    if (merger.size() != tv.rows.size() * size_t(kDitTextDim))
                        fail("vision tokens do not match the text presentation");
                    tv.merger = merger.data();
                    for (int k = 0; k < 3; ++k) tv.deepstack[k] = ds[k].data();
                    auto mrope =
                        edit::mrope_positions(edit::Presentation{pres.ids, pres.tags, pres.mm_types}, pres.grids);
                    {
                        PhaseScope phase = text_phase(r);
                        owned_text_hidden = text_->encode(pres.ids, &mrope, &tv);
                    }
                }
            } else if (cond_frames) {
                if (!VisionEncoder::available(*dir_) || !text_->supports_vision())
                    fail("img2video text encoding needs the image model's ViT/deepstack kernels");
                if (!vit_) vit_ = std::make_unique<VisionEncoder>(*dir_);
                std::vector<uint16_t> merger, ds[3];
                std::vector<std::array<int, 3>> grids;
                for (int k = 0; k < cond_frames; ++k) {
                    std::array<int, 3> grid{};
                    auto px = edit::vit_pixel_values(keyframes_prepared[k], grid);
                    auto f = vit_->encode(px, grid[1], grid[2]);
                    if (k == 0) {
                        vit_pixels = std::move(px);
                        image_grid = grid;
                    }
                    grids.push_back(grid);
                    merger.insert(merger.end(), f.merger.begin(), f.merger.end());
                    for (int d = 0; d < 3; ++d) ds[d].insert(ds[d].end(), f.deepstack[d].begin(), f.deepstack[d].end());
                }
                if (cond_frames > 1 && grids != keyframe_grids) fail("keyframe ViT grid disagrees with the presentation");
                TextVision tv;
                for (int i = 0; i < int(pres.mm_types.size()); ++i)
                    if (pres.mm_types[i] == 1) tv.rows.push_back(i);
                if (merger.size() != tv.rows.size() * size_t(kDitTextDim))
                    fail("vision tokens do not match the text presentation");
                tv.merger = merger.data();
                for (int i = 0; i < 3; ++i) tv.deepstack[i] = ds[i].data();
                auto mrope = edit::mrope_positions(edit::Presentation{pres.ids, pres.tags, pres.mm_types}, grids);
                {
                    PhaseScope phase = text_phase(r);
                    owned_text_hidden = text_->encode(pres.ids, &mrope, &tv);
                }
            } else {
                PhaseScope phase = text_phase(r);
                owned_text_hidden = text_->encode(pres.ids);
            }
            if (owned_text_hidden.size() != pres.ids.size() * size_t(kDitTextDim))
                fail("text encoder returned the wrong hidden shape");
            dump_bf16("text_encoder_hidden_states.safetensors", {int64_t(pres.ids.size()), kDitTextDim},
                      owned_text_hidden);
            if (is_ref) {
                std::vector<float> all_pixels;
                std::vector<int64_t> grids;
                size_t img_i = 0;
                for (auto &ref : refs) {
                    for (auto &vi : ref.vit_inputs) {
                        all_pixels.insert(all_pixels.end(), vi.pixels.begin(), vi.pixels.end());
                        grids.insert(grids.end(), vi.grid.begin(), vi.grid.end());
                    }
                    if (ref.kind == vhost::Layout::RefKind::image) {
                        dump_tensor("prepared_image_" + std::to_string(img_i++) + "_uint8.safetensors", "U8",
                                    {ref.height, ref.width, 3}, ref.prepared.rgb.data(), ref.prepared.rgb.size());
                    }
                }
                if (!all_pixels.empty()) {
                    auto px_bf16 = to_bf16(all_pixels);
                    dump_bf16("pixel_values.safetensors", {int64_t(px_bf16.size() / 1536), 1536}, px_bf16);
                    dump_tensor("image_grid_thw.safetensors", "I64", {int64_t(grids.size() / 3), 3}, grids.data(),
                                grids.size() * 8);
                }
            } else if (cond_frames == 1 && !vit_pixels.empty()) {
                auto px_bf16 = to_bf16(vit_pixels);
                dump_bf16("pixel_values.safetensors", {int64_t(px_bf16.size() / 1536), 1536}, px_bf16);
                std::vector<int64_t> grid64(image_grid.begin(), image_grid.end());
                dump_tensor("image_grid_thw.safetensors", "I64", {1, 3}, grid64.data(), grid64.size() * 8);
                dump_tensor("prepared_image_uint8.safetensors", "U8", {prepared.height, prepared.width, 3},
                            prepared.rgb.data(), prepared.rgb.size());
            }
            r.seconds["text_encoder"] = now_s() - t0;
            AXD_LOG("video text_encoder: %.2f s", r.seconds["text_encoder"]);

            if (progress.cancel) throw Cancelled();
            progress("text_refiner");
            t0 = now_s();
            // The DiT phase lasts until the latents are final: the shared weights and the two block slots.
            dit_phase.emplace(this->dit_phase(r));
            owned_refined_text = dit_->refine_text_rows(owned_text_hidden, int(pres.ids.size()), lora_set);
            r.seconds["text_refiner"] = now_s() - t0;
            AXD_LOG("video text_refiner: %.2f s", r.seconds["text_refiner"]);

            if (use_text_cache) {
                TextCacheEntry entry;
                entry.pres = pres;
                entry.refiner_lora_key = cur_refiner_key;
                entry.text_hidden = std::move(owned_text_hidden);
                entry.refined_text = std::move(owned_refined_text);
                cached_text = text_cache_.put(text_key, std::move(entry));
                text_hidden_ptr = &cached_text->text_hidden;
                refined_text_ptr = &cached_text->refined_text;
            } else {
                text_hidden_ptr = &owned_text_hidden;
                refined_text_ptr = &owned_refined_text;
            }
        }
        const std::vector<uint16_t> &text_hidden = *text_hidden_ptr;
        const std::vector<uint16_t> &refined_text = *refined_text_ptr;

        if (progress.cancel) throw Cancelled();
        progress(is_ref ? "reference" : "keyframe");
        t0 = now_s();
        std::vector<std::vector<float>> cond_rows_batch(K), cond_audio_rows_batch(K);
        std::vector<uint16_t> reference_condition_hidden;
        int kf_cache_hits = 0;
        if (is_ref) {
            const std::string load_combined = debug_load_path("reference_condition_rows");
            size_t img_idx = 0, vid_idx = 0, aud_idx = 0;
            for (size_t i = 0; i < refs.size(); ++i) {
                auto &ref = refs[i];
                if (ref.kind == vhost::Layout::RefKind::image) {
                    const std::string ref_load = debug_load_path("reference_" + std::to_string(img_idx) + "_latent");
                    const bool use_kf_cache = debug_dump_dir().empty() && ref_load.empty() && load_combined.empty();
                    const Sha256Digest kf_key = video_keyframe_cache_key(req.task, req.width, req.height, ref.prepared);
                    std::shared_ptr<const KeyframeCacheEntry> cached_kf =
                        use_kf_cache ? keyframe_cache_.get(kf_key) : nullptr;
                    if (cached_kf) {
                        AXD_LOG("keyframe cache hit");
                        ++kf_cache_hits;
                        ref.latent = cached_kf->latent;
                        ref.clean_rows = cached_kf->clean_rows;
                    } else {
                        ref.latent = encode_or_load_reference(ref, img_idx, req, r);
                        ref.clean_rows =
                            vhost::patchify_video(ref.latent, vhost::kLatentChannels, 1, ref.latent_h, ref.latent_w);
                        if (use_kf_cache) keyframe_cache_.put(kf_key, KeyframeCacheEntry{ref.latent, ref.clean_rows});
                    }
                    ++img_idx;
                } else if (ref.kind == vhost::Layout::RefKind::video ||
                           ref.kind == vhost::Layout::RefKind::video_audio) {
                    const std::string vload = debug_load_path("ref_video_" + std::to_string(vid_idx) + "_latent");
                    const bool use_vc = debug_dump_dir().empty() && vload.empty() && load_combined.empty();
                    const Sha256Digest vkey = ref_video_cache_key(ref.prepared_frames);
                    auto cached_v = use_vc ? ref_video_cache_.get(vkey) : nullptr;
                    if (cached_v) {
                        AXD_LOG("ref video latent cache hit");
                        ++kf_cache_hits;
                        ref.latent = cached_v->latent;
                        ref.clean_rows = cached_v->clean_rows;
                    } else {
                        ref.latent = encode_or_load_ref_video(ref, vid_idx, r);
                        ref.clean_rows = vhost::patchify_video(ref.latent, vhost::kLatentChannels, ref.latent_t,
                                                               ref.latent_h, ref.latent_w);
                        if (use_vc) ref_video_cache_.put(vkey, KeyframeCacheEntry{ref.latent, ref.clean_rows});
                    }
                    ++vid_idx;
                    if (ref.has_audio) {
                        const std::string aload = debug_load_path("ref_audio_" + std::to_string(aud_idx) + "_latent");
                        const bool use_ac = debug_dump_dir().empty() && aload.empty();
                        const Sha256Digest akey = ref_audio_cache_key(ref.prepared_audio);
                        auto cached_a = use_ac ? ref_audio_cache_.get(akey) : nullptr;
                        if (cached_a) {
                            AXD_LOG("ref audio latent cache hit");
                            ++kf_cache_hits;
                            ref.audio_latent = cached_a->latent;
                            ref.clean_audio_rows = cached_a->clean_rows;
                        } else {
                            ref.audio_latent = encode_or_load_ref_audio(ref, aud_idx, r);
                            ref.clean_audio_rows = vhost::audio_rows(ref.audio_latent, ref.ref_audio_t);
                            if (use_ac)
                                ref_audio_cache_.put(akey, KeyframeCacheEntry{ref.audio_latent, ref.clean_audio_rows});
                        }
                        ++aud_idx;
                    }
                } else if (ref.kind == vhost::Layout::RefKind::audio) {
                    const std::string aload = debug_load_path("ref_audio_" + std::to_string(aud_idx) + "_latent");
                    const bool use_ac = debug_dump_dir().empty() && aload.empty();
                    const Sha256Digest akey = ref_audio_cache_key(ref.prepared_audio);
                    auto cached_a = use_ac ? ref_audio_cache_.get(akey) : nullptr;
                    if (cached_a) {
                        AXD_LOG("ref audio latent cache hit");
                        ++kf_cache_hits;
                        ref.audio_latent = cached_a->latent;
                        ref.clean_audio_rows = cached_a->clean_rows;
                    } else {
                        ref.audio_latent = encode_or_load_ref_audio(ref, aud_idx, r);
                        ref.clean_audio_rows = vhost::audio_rows(ref.audio_latent, ref.ref_audio_t);
                        if (use_ac)
                            ref_audio_cache_.put(akey, KeyframeCacheEntry{ref.audio_latent, ref.clean_audio_rows});
                    }
                    ++aud_idx;
                }
            }
            if (!load_combined.empty()) {
                auto loaded = read_float_file(load_combined, "AXD_LOAD_reference_condition_rows",
                                              "reference_condition_rows_noisy");
                for (size_t k = 0; k < K; ++k) cond_rows_batch[k] = loaded;
            } else {
                for (size_t k = 0; k < K; ++k) {
                    for (auto &ref : refs) {
                        if (ref.kind == vhost::Layout::RefKind::image) {
                            // Upstream draws latent_t + image_count frames from a fresh
                            // seed-per-image generator and keeps only frame zero.
                            TorchGenerator gen(seeds[k]);
                            const size_t draw_frames = size_t(g.latent_t) + size_t(ref_image_count);
                            auto noise_raw =
                                gen.randn(size_t(vhost::kLatentChannels) * draw_frames * ref.latent_h * ref.latent_w);
                            auto first = vhost::first_frame_of_noise(noise_raw, vhost::kLatentChannels,
                                                                     int(draw_frames), ref.latent_h, ref.latent_w);
                            auto noise =
                                vhost::patchify_video(first, vhost::kLatentChannels, 1, ref.latent_h, ref.latent_w);
                            auto noisy = vhost::condition_noise_aug(ref.clean_rows, noise, 0.999);
                            if (k == 0) ref.noisy_rows = noisy;
                            cond_rows_batch[k].insert(cond_rows_batch[k].end(), noisy.begin(), noisy.end());
                        } else if (ref.kind == vhost::Layout::RefKind::video ||
                                   ref.kind == vhost::Layout::RefKind::video_audio) {
                            // ComfyUI _cond_video_rows: visual_cond_noise_aug = 0.999 with fresh seed per condition.
                            TorchGenerator gen(seeds[k]);
                            auto noise = gen.randn(ref.clean_rows.size());
                            auto noisy = vhost::condition_noise_aug(ref.clean_rows, noise, 0.999);
                            if (k == 0) ref.noisy_rows = noisy;
                            cond_rows_batch[k].insert(cond_rows_batch[k].end(), noisy.begin(), noisy.end());
                        }
                        if (ref.has_audio) {
                            // ComfyUI _cond_audio_rows: AUDIO_COND_TIMESTEP = 1.0 (clean, no noise added).
                            cond_audio_rows_batch[k].insert(cond_audio_rows_batch[k].end(),
                                                            ref.clean_audio_rows.begin(), ref.clean_audio_rows.end());
                        }
                    }
                }
            }
            int expected_vis_rows = 0, expected_aud_rows = 0;
            for (const auto &ref : refs) {
                expected_vis_rows += ref.rows;
                expected_aud_rows += ref.audio_rows;
            }
            for (size_t k = 0; k < K; ++k) {
                if (cond_rows_batch[k].size() != size_t(expected_vis_rows) * vhost::kPatchDim)
                    fail("reference visual condition rows have the wrong shape");
                if (cond_audio_rows_batch[k].size() != size_t(expected_aud_rows) * vhost::kAudioPatchDim)
                    fail("reference audio condition rows have the wrong shape");
            }
            if (!is_batch && !debug_dump_dir().empty() && expected_vis_rows > 0) {
                reference_condition_hidden = vhost::linear_bf16(cond_rows_batch[0], vhost::kPatchDim, dit_w_->video_w,
                                                                dit_w_->video_b, kDitHidden);
                std::vector<int32_t> sizes, rows;
                size_t vi = 0;
                for (auto &ref : refs) {
                    if (ref.rows == 0) continue;
                    sizes.push_back(ref.height);
                    sizes.push_back(ref.width);
                    rows.push_back(ref.rows);
                    dump_f32("reference_" + std::to_string(vi) + "_latent_normalized.safetensors",
                             {1, vhost::kLatentChannels, ref.latent_t, ref.latent_h, ref.latent_w}, ref.latent);
                    dump_f32("reference_" + std::to_string(vi) + "_latent_rows.safetensors",
                             {int64_t(ref.rows), vhost::kPatchDim}, ref.clean_rows);
                    ++vi;
                }
                dump_tensor("reference_image_sizes_hw.safetensors", "I32", {int64_t(rows.size()), 2}, sizes.data(),
                            sizes.size() * 4);
                dump_tensor("reference_image_rows.safetensors", "I32", {int64_t(rows.size())}, rows.data(),
                            rows.size() * 4);
                dump_f32("reference_condition_rows_noisy.safetensors", {int64_t(expected_vis_rows), vhost::kPatchDim},
                         cond_rows_batch[0]);
                dump_bf16("reference_condition_hidden_rows.safetensors", {int64_t(expected_vis_rows), kDitHidden},
                          reference_condition_hidden);
            }
        } else if (cond_frames) {
            const std::string load_rows = debug_load_path("keyframe_cond_rows");
            if (!load_rows.empty()) {
                auto loaded = read_float_file(load_rows, "AXD_LOAD_keyframe_cond_rows", "keyframe_noisy_latent_rows");
                for (size_t k = 0; k < K; ++k) cond_rows_batch[k] = loaded;
            } else {
                const std::string load_kf_lat = debug_load_path("keyframe_latent");
                if (cond_frames > 1 && !load_kf_lat.empty())
                    fail("AXD_LOAD_keyframe_latent supports a single keyframe");
                std::vector<std::vector<float>> clean_per_frame(static_cast<size_t>(cond_frames));
                for (int c = 0; c < cond_frames; ++c) {
                    const bool use_kf_cache = debug_dump_dir().empty() && load_kf_lat.empty();
                    const Sha256Digest kf_key =
                        video_keyframe_cache_key(req.task, req.width, req.height, keyframes_prepared[size_t(c)]);
                    std::shared_ptr<const KeyframeCacheEntry> cached_kf =
                        use_kf_cache ? keyframe_cache_.get(kf_key) : nullptr;
                    if (cached_kf) {
                        AXD_LOG("keyframe cache hit");
                        ++kf_cache_hits;
                        clean_per_frame[size_t(c)] = cached_kf->clean_rows;
                        if (!is_batch && !debug_dump_dir().empty()) {
                            keyframe_latent.insert(keyframe_latent.end(), cached_kf->latent.begin(),
                                                   cached_kf->latent.end());
                            keyframe_clean_rows.insert(keyframe_clean_rows.end(), cached_kf->clean_rows.begin(),
                                                       cached_kf->clean_rows.end());
                        }
                    } else {
                        auto latent = encode_or_load_keyframe(keyframes_prepared[size_t(c)], g, r);
                        auto clean = vhost::patchify_video(latent, vhost::kLatentChannels, 1, g.latent_h, g.latent_w);
                        if (!is_batch && !debug_dump_dir().empty()) {
                            keyframe_latent.insert(keyframe_latent.end(), latent.begin(), latent.end());
                            keyframe_clean_rows.insert(keyframe_clean_rows.end(), clean.begin(), clean.end());
                        }
                        if (use_kf_cache) keyframe_cache_.put(kf_key, KeyframeCacheEntry{std::move(latent), clean});
                        clean_per_frame[size_t(c)] = std::move(clean);
                    }
                }
                const int draw = g.latent_t + cond_frames;
                for (size_t k = 0; k < K; ++k) {
                    for (int c = 0; c < cond_frames; ++c) {
                        // The visual-condition noise uses the request seed (upstream condition_noise.py): a fresh
                        // generator per keyframe drawing latent_t + keyframe-count frames, keeping frame zero.
                        TorchGenerator gen(seeds[k]);
                        auto noise_raw =
                            gen.randn(size_t(vhost::kLatentChannels) * draw * g.latent_h * g.latent_w);
                        auto first = vhost::first_frame_of_noise(noise_raw, vhost::kLatentChannels, draw, g.latent_h,
                                                                 g.latent_w);
                        auto noise = vhost::patchify_video(first, vhost::kLatentChannels, 1, g.latent_h, g.latent_w);
                        auto noisy = vhost::condition_noise_aug(clean_per_frame[size_t(c)], noise, 0.999);
                        cond_rows_batch[k].insert(cond_rows_batch[k].end(), noisy.begin(), noisy.end());
                    }
                }
                if (!is_batch && !debug_dump_dir().empty()) {
                    keyframe_noisy_rows = cond_rows_batch[0];
                    keyframe_clean_hidden = vhost::linear_bf16(keyframe_clean_rows, vhost::kPatchDim, dit_w_->video_w,
                                                               dit_w_->video_b, kDitHidden);
                    keyframe_noisy_hidden = vhost::linear_bf16(keyframe_noisy_rows, vhost::kPatchDim, dit_w_->video_w,
                                                               dit_w_->video_b, kDitHidden);
                }
            }
            for (size_t k = 0; k < K; ++k)
                if (cond_rows_batch[k].size() != size_t(cond_frames) * g.frame_rows * vhost::kPatchDim)
                    fail("keyframe condition rows have the wrong shape");
            if (!is_batch && !keyframe_clean_rows.empty()) {
                dump_f32("keyframe_latent_rows.safetensors", {int64_t(cond_frames) * g.frame_rows, vhost::kPatchDim},
                         keyframe_clean_rows);
                dump_f32("keyframe_noisy_latent_rows.safetensors",
                         {int64_t(cond_frames) * g.frame_rows, vhost::kPatchDim}, keyframe_noisy_rows);
                dump_bf16("keyframe_clean_hidden_rows.safetensors", {int64_t(cond_frames) * g.frame_rows, kDitHidden},
                          keyframe_clean_hidden);
                dump_bf16("keyframe_hidden_rows.safetensors", {int64_t(cond_frames) * g.frame_rows, kDitHidden},
                          keyframe_noisy_hidden);
            }
        }
        r.metrics["keyframe_cache_hits"] = double(kf_cache_hits);
        r.seconds[is_ref ? "reference" : "keyframe"] = now_s() - t0;
        AXD_LOG("video %s: %.2f s", is_ref ? "reference" : "keyframe", r.seconds[is_ref ? "reference" : "keyframe"]);

        progress("noise");
        t0 = now_s();
        std::vector<std::vector<float>> video_rows_batch(K), audio_rows_batch(K);
        const std::string vn = debug_load_path("video_noise");
        const std::string an = debug_load_path("audio_noise");
        const std::array<int, 2> pyramid_hw =
            req.seed_mode == SeedMode::pyramid ? canonical_pyramid_hw(g) : std::array<int, 2>{g.latent_h, g.latent_w};
        for (size_t k = 0; k < K; ++k) {
            if (!vn.empty() && !is_batch) {
                video_rows_batch[k] = read_float_file(vn, "AXD_LOAD_video_noise", "initial_video_noise_rows");
            } else {
                std::vector<float> raw;
                if (req.seed_mode == SeedMode::pyramid) {
                    raw = vhost::pyramid_video_noise(seeds[k], g.latent_t, g.latent_h, g.latent_w, pyramid_hw[0],
                                                     pyramid_hw[1]);
                } else {
                    TorchGenerator gen(seeds[k]);
                    raw = gen.randn(size_t(vhost::kLatentChannels) * g.latent_t * g.latent_h * g.latent_w);
                }
                video_rows_batch[k] = vhost::patchify_video(raw, vhost::kLatentChannels, g.latent_t, g.latent_h,
                                                            g.latent_w);
                if (k == 0 && !is_batch && !debug_dump_dir().empty()) {
                    initial_video_noise_raw = std::move(raw);
                    initial_video_noise_rows = video_rows_batch[0];
                }
            }
            if (!an.empty() && !is_batch) {
                audio_rows_batch[k] = read_float_file(an, "AXD_LOAD_audio_noise", "initial_audio_noise_rows");
            } else {
                TorchGenerator gen(seeds[k]);
                audio_rows_batch[k] = gen.randn(size_t(g.audio_t) * 2 * vhost::kAudioChannels);
                if (k == 0 && !is_batch && !debug_dump_dir().empty()) initial_audio_noise_rows = audio_rows_batch[0];
            }
            if (video_rows_batch[k].size() != size_t(g.video_rows) * vhost::kPatchDim)
                fail("video noise row count mismatch");
            if (audio_rows_batch[k].size() != size_t(g.audio_rows) * vhost::kAudioPatchDim)
                fail("audio noise row count mismatch");
        }
        if (!is_batch && !initial_video_noise_raw.empty())
            dump_f32("initial_video_noise_raw.safetensors",
                     {1, vhost::kLatentChannels, g.latent_t, g.latent_h, g.latent_w}, initial_video_noise_raw);
        if (!is_batch && !initial_video_noise_rows.empty())
            dump_f32("initial_video_noise_rows.safetensors", {int64_t(g.video_rows), vhost::kPatchDim},
                     initial_video_noise_rows);
        if (!is_batch && !initial_audio_noise_rows.empty())
            dump_f32("initial_audio_noise_rows.safetensors", {int64_t(g.audio_rows), vhost::kAudioPatchDim},
                     initial_audio_noise_rows);
        const auto sigmas_video = vhost::time_shift_sigmas(steps, 12.0f);
        const auto sigmas_audio = vhost::time_shift_sigmas(steps, 3.0f);
        if (!is_batch) {
            dump_f32("video_sigmas.safetensors", {int64_t(sigmas_video.size())}, sigmas_video);
            dump_f32("audio_sigmas.safetensors", {int64_t(sigmas_audio.size())}, sigmas_audio);
        }
        r.seconds["noise"] = now_s() - t0;
        AXD_LOG("video noise: %.2f s", r.seconds["noise"]);

        if (!is_batch && !debug_dump_dir().empty()) {
            std::vector<DumpTensor> batch;
            auto add = [&](const std::string &name, const std::string &dtype, std::vector<int64_t> shape,
                           const void *data, size_t bytes) {
                batch.push_back({name, dtype, std::move(shape), data, bytes});
            };
            add("input_ids", "I64", {int64_t(ids64.size())}, ids64.data(), ids64.size() * 8);
            add("token_tags", "I64", {int64_t(tags64.size())}, tags64.data(), tags64.size() * 8);
            add("text_encoder_hidden_states", "BF16", {int64_t(pres.ids.size()), kDitTextDim}, text_hidden.data(),
                text_hidden.size() * 2);
            add("refined_text_rows", "BF16", {int64_t(refined_text.size() / kDitHidden), kDitHidden},
                refined_text.data(), refined_text.size() * 2);
            if (!req.prompt.empty())
                add("prompt_utf8", "U8", {int64_t(req.prompt.size())}, req.prompt.data(), req.prompt.size());
            if (!tmpl_text.empty())
                add("template_text_utf8", "U8", {int64_t(tmpl_text.size())}, tmpl_text.data(), tmpl_text.size());
            // referenced by `batch` until it is written, so they must outlive the block below
            std::vector<uint16_t> px_bf16;
            std::vector<int64_t> grid64;
            std::vector<int32_t> sizes, rows;
            if (is_ref) {
                std::vector<float> all_pixels;
                size_t img_i = 0;
                for (auto &ref : refs) {
                    for (auto &vi : ref.vit_inputs) {
                        all_pixels.insert(all_pixels.end(), vi.pixels.begin(), vi.pixels.end());
                        grid64.insert(grid64.end(), vi.grid.begin(), vi.grid.end());
                    }
                    if (ref.rows > 0) {
                        sizes.push_back(ref.height);
                        sizes.push_back(ref.width);
                        rows.push_back(ref.rows);
                    }
                    if (ref.kind == vhost::Layout::RefKind::image) {
                        const std::string suffix = std::to_string(img_i++);
                        add("prepared_image_" + suffix + "_uint8", "U8", {ref.height, ref.width, 3},
                            ref.prepared.rgb.data(), ref.prepared.rgb.size());
                    }
                }
                if (!all_pixels.empty()) {
                    px_bf16 = to_bf16(all_pixels);
                    add("pixel_values", "BF16", {int64_t(px_bf16.size() / 1536), 1536}, px_bf16.data(),
                        px_bf16.size() * 2);
                }
                if (!grid64.empty())
                    add("image_grid_thw", "I64", {int64_t(grid64.size() / 3), 3}, grid64.data(), grid64.size() * 8);
                if (!rows.empty()) {
                    add("reference_image_sizes_hw", "I32", {int64_t(rows.size()), 2}, sizes.data(), sizes.size() * 4);
                    add("reference_image_rows", "I32", {int64_t(rows.size())}, rows.data(), rows.size() * 4);
                    size_t vi = 0;
                    int ref_rows = 0;
                    for (auto &ref : refs) {
                        if (ref.rows == 0) continue;
                        const std::string suffix = std::to_string(vi++);
                        add("reference_" + suffix + "_latent_normalized", "F32",
                            {1, vhost::kLatentChannels, ref.latent_t, ref.latent_h, ref.latent_w}, ref.latent.data(),
                            ref.latent.size() * 4);
                        add("reference_" + suffix + "_latent_rows", "F32", {int64_t(ref.rows), vhost::kPatchDim},
                            ref.clean_rows.data(), ref.clean_rows.size() * 4);
                        ref_rows += ref.rows;
                    }
                    add("reference_condition_rows_noisy", "F32", {int64_t(ref_rows), vhost::kPatchDim},
                        cond_rows_batch[0].data(), cond_rows_batch[0].size() * 4);
                    if (!reference_condition_hidden.empty())
                        add("reference_condition_hidden_rows", "BF16", {int64_t(ref_rows), kDitHidden},
                            reference_condition_hidden.data(), reference_condition_hidden.size() * 2);
                }
                if (!cond_audio_rows_batch[0].empty()) {
                    add("reference_audio_condition_rows", "F32",
                        {int64_t(cond_audio_rows_batch[0].size() / vhost::kAudioPatchDim), vhost::kAudioPatchDim},
                        cond_audio_rows_batch[0].data(), cond_audio_rows_batch[0].size() * 4);
                }
            } else if (cond_frames) {
                if (!vit_pixels.empty()) {
                    px_bf16 = to_bf16(vit_pixels);
                    add("pixel_values", "BF16", {int64_t(px_bf16.size() / 1536), 1536}, px_bf16.data(),
                        px_bf16.size() * 2);
                }
                grid64.assign(image_grid.begin(), image_grid.end());
                add("image_grid_thw", "I64", {1, 3}, grid64.data(), grid64.size() * 8);
                add("prepared_image_uint8", "U8", {prepared.height, prepared.width, 3}, prepared.rgb.data(),
                    prepared.rgb.size());
                if (!keyframe_latent.empty())
                    add("keyframe_latent_normalized", "F32",
                        {int64_t(cond_frames), vhost::kLatentChannels, 1, g.latent_h, g.latent_w},
                        keyframe_latent.data(), keyframe_latent.size() * 4);
                if (!keyframe_clean_rows.empty()) {
                    add("keyframe_latent_rows", "F32", {int64_t(cond_frames) * g.frame_rows, vhost::kPatchDim},
                        keyframe_clean_rows.data(), keyframe_clean_rows.size() * 4);
                    add("keyframe_noisy_latent_rows", "F32", {int64_t(cond_frames) * g.frame_rows, vhost::kPatchDim},
                        keyframe_noisy_rows.data(), keyframe_noisy_rows.size() * 4);
                    add("keyframe_clean_hidden_rows", "BF16", {int64_t(cond_frames) * g.frame_rows, kDitHidden},
                        keyframe_clean_hidden.data(), keyframe_clean_hidden.size() * 2);
                    add("keyframe_hidden_rows", "BF16", {int64_t(cond_frames) * g.frame_rows, kDitHidden},
                        keyframe_noisy_hidden.data(), keyframe_noisy_hidden.size() * 2);
                }
            }
            if (!initial_video_noise_raw.empty())
                add("initial_video_noise_raw", "F32",
                    {1, vhost::kLatentChannels, g.latent_t, g.latent_h, g.latent_w},
                    initial_video_noise_raw.data(), initial_video_noise_raw.size() * 4);
            if (!initial_video_noise_rows.empty())
                add("initial_video_noise_rows", "F32", {int64_t(g.video_rows), vhost::kPatchDim},
                    initial_video_noise_rows.data(), initial_video_noise_rows.size() * 4);
            if (!initial_audio_noise_rows.empty())
                add("initial_audio_noise_rows", "F32", {int64_t(g.audio_rows), vhost::kAudioPatchDim},
                    initial_audio_noise_rows.data(), initial_audio_noise_rows.size() * 4);
            add("video_sigmas", "F32", {int64_t(sigmas_video.size())}, sigmas_video.data(), sigmas_video.size() * 4);
            add("audio_sigmas", "F32", {int64_t(sigmas_audio.size())}, sigmas_audio.data(), sigmas_audio.size() * 4);
            write_safetensors(debug_dump_dir() + "/inputs.safetensors", batch);
        }

        if (progress.cancel) throw Cancelled();
        if (!dit_phase) dit_phase.emplace(this->dit_phase(r));
        progress("denoise", 0, eff_steps);
        VideoDit::Timing dt;
        t0 = now_s();
        std::vector<std::vector<float>> final_video_rows(K), final_audio_rows(K);
        int dit_used = 0, dit_padded = 0;
        if (!is_batch) {
            auto dres = is_ref
                            ? dit_->run_ref(text_hidden, int(pres.ids.size()), g, ref_blocks, pres.tags,
                                            cond_rows_batch[0], cond_audio_rows_batch[0], video_rows_batch[0],
                                            audio_rows_batch[0], steps, use_lora, dt, &progress, "denoise",
                                            &refined_text, req.stop_step, lora_set)
                            : dit_->run(text_hidden, int(pres.ids.size()), g, cond_frames, {}, pres.tags,
                                        cond_rows_batch[0], video_rows_batch[0], audio_rows_batch[0], steps, use_lora,
                                        dt, &progress, "denoise", &refined_text,
                                        cond_frames ? &keyframe_indices : nullptr, req.stop_step, lora_set);
            dit_used = dres.used;
            dit_padded = dres.padded;
            final_video_rows[0] = std::move(dres.video_rows);
            final_audio_rows[0] = std::move(dres.audio_rows);
        } else {
            auto dres = is_ref
                            ? dit_->run_batch_ref(text_hidden, int(pres.ids.size()), g, ref_blocks, pres.tags,
                                                  cond_rows_batch, cond_audio_rows_batch, video_rows_batch,
                                                  audio_rows_batch, steps, use_lora, dt, &progress, "denoise",
                                                  &refined_text, req.stop_step, lora_set)
                            : dit_->run_batch(text_hidden, int(pres.ids.size()), g, cond_frames, {}, pres.tags,
                                              cond_rows_batch, video_rows_batch, audio_rows_batch, steps, use_lora, dt,
                                              &progress, "denoise", &refined_text,
                                              cond_frames ? &keyframe_indices : nullptr, req.stop_step, lora_set);
            dit_used = dres.used;
            dit_padded = dres.padded;
            final_video_rows = std::move(dres.video_rows);
            final_audio_rows = std::move(dres.audio_rows);
        }
        (void)is_image_only_ref;
        r.seconds["dit"] = now_s() - t0;
        r.seconds["dit_prepare"] = dt.prepare;
        r.seconds["dit_steps"] = dt.steps;
        r.metrics["sequence"] = dit_used;
        r.metrics["padded"] = dit_padded;
        r.metrics["tokens"] = double(pres.ids.size());
        r.metrics["vision_tokens"] = pres.image_tokens;
        if (is_ref) {
            r.metrics["reference_images"] = ref_image_count;
            if (ref_video_count) r.metrics["reference_videos"] = ref_video_count;
            if (ref_audio_count) r.metrics["reference_audios"] = ref_audio_count;
        }
        if (cond_frames) r.metrics["keyframes"] = cond_frames;
        r.metrics["steps"] = steps;
        if (req.stop_step > 0) r.metrics["stop_step"] = eff_steps;
        if (is_batch) r.metrics["batch_size"] = double(K);
        r.metrics["lora"] = use_lora ? 1.0 : 0.0;
        for (size_t i = 0; i < dt.step_seconds.size(); ++i)
            r.metrics["step_" + std::to_string(i + 1) + "_s"] = dt.step_seconds[i];
        AXD_LOG("video dit: %.2f s (prepare %.2f s, steps %.2f s)", r.seconds["dit"], r.seconds["dit_prepare"],
                r.seconds["dit_steps"]);

        dit_phase->end();
        dit_phase.reset();

        if (!is_batch) {
            auto latent = video_rows_to_latent(final_video_rows[0], g);
            auto alatent = audio_rows_to_latent(final_audio_rows[0], g.audio_t);
            dump_f32("final_video_latent.safetensors",
                     {1, vhost::kLatentChannels, g.latent_t, g.latent_h, g.latent_w}, latent);
            dump_f32("final_audio_latent.safetensors", {1, vhost::kAudioChannels, 2, g.audio_t}, alatent);
            std::vector<float> ltx;
            int ltx_t = 0;
            refine_stages(latent, seeds[0], r, ltx, ltx_t);
            decode_and_finish(latent, alatent, g, r, progress, t_all, preset.refined ? &ltx : nullptr, ltx_t);
            emit(0, std::move(r));
            return;
        }

        // Multi-seed decode: materialize Sol VAE + Audio BigVGAN ONCE for all K seeds (non-refined presets).
        if (!preset.refined) {
            PhaseScope dec_phase = this->decode_phase(r);
            for (size_t k = 0; k < K; ++k) {
                if (progress.cancel) throw Cancelled();
                auto latent = video_rows_to_latent(final_video_rows[k], g);
                auto alatent = audio_rows_to_latent(final_audio_rows[k], g.audio_t);
                Result rk = r;
                decode_one_sol_and_audio(latent, alatent, g, rk, progress, t_all, int(k), int(K));
                emit(k, std::move(rk));
            }
            dec_phase.end();
            progress("done", 1, 1);
            return;
        }

        for (size_t k = 0; k < K; ++k) {
            if (progress.cancel) throw Cancelled();
            auto latent = video_rows_to_latent(final_video_rows[k], g);
            auto alatent = audio_rows_to_latent(final_audio_rows[k], g.audio_t);
            Result rk = r;
            std::vector<float> ltx;
            int ltx_t = 0;
            refine_stages(latent, seeds[k], rk, ltx, ltx_t);
            decode_and_finish(latent, alatent, g, rk, progress, t_all, &ltx, ltx_t);
            emit(k, std::move(rk));
        }
    }

private:
    // One phase of a low-memory request: its weights are loaded into the arena on entry and dropped on end()
    // (or when the scope is left by an exception). A no-op when the weights are resident.
    class PhaseScope {
    public:
        PhaseScope() = default;
        PhaseScope(H3VideoModel *m, const char *name, Result &r, std::function<void()> load, std::function<void()> drop)
            : m_(m), name_(name), drop_(std::move(drop)), mark_(m->arena_->mark()) {
            const double t0 = now_s();
            try {
                load();
            } catch (...) {
                drop_();
                m_->arena_->reset_to(mark_);
                throw;
            }
            const double s = now_s() - t0;
            r.seconds[std::string("load_") + name_] = s;
            size_t used = 0, total = 0;
            m_->rt_->cmm(used, total);
            m_->cmm_peak_ = std::max(m_->cmm_peak_, used);
            AXD_LOG("low memory: %s phase loaded in %.2f s, arena %.2f / %.2f GiB, CMM %.2f GiB", name_, s,
                    m_->arena_->used() / 1073741824.0, m_->arena_->capacity() / 1073741824.0, used / 1073741824.0);
        }
        PhaseScope(PhaseScope &&o) noexcept : m_(o.m_), name_(o.name_), drop_(std::move(o.drop_)), mark_(std::move(o.mark_)) {
            o.m_ = nullptr;
        }
        PhaseScope &operator=(PhaseScope &&) = delete;
        ~PhaseScope() { end(); }
        void end() {
            if (!m_) return;
            // every launch of this model is synchronous, so nothing still reads the weights here
            size_t used = 0, total = 0;
            m_->rt_->cmm(used, total);
            m_->cmm_peak_ = std::max(m_->cmm_peak_, used);
            drop_();
            m_->arena_->reset_to(mark_);
            m_ = nullptr;
        }

    private:
        H3VideoModel *m_ = nullptr;
        const char *name_ = "";
        std::function<void()> drop_;
        Arena::Mark mark_;
    };

    PhaseScope text_phase(Result &r) {
        if (!low_memory_) return {};
        return PhaseScope(
            this, "text", r,
            [this] {
                text_w_->embed_bank->materialize();
                text_w_->begin_stream(*arena_);
            },
            [this] {
                text_w_->end_stream();
                text_w_->embed_bank->unload();
            });
    }
    PhaseScope dit_phase(Result &r) {
        if (!low_memory_) return {};
        return PhaseScope(
            this, "dit", r,
            [this] {
                dit_w_->shared->materialize();
                dit_w_->begin_stream(*arena_);
            },
            [this] {
                dit_w_->end_stream();
                dit_w_->shared->unload();
            });
    }
    PhaseScope bridge_phase(Result &r) {
        if (!low_memory_) return {};
        return PhaseScope(
            this, "bridge", r, [this] { bridge_w_->bank->materialize(); }, [this] { bridge_w_->bank->unload(); });
    }
    PhaseScope frame_encoder_phase(Result &r) {
        if (!low_memory_) return {};
        return PhaseScope(
            this, "ltx frame encoder", r, [this] { frame_enc_w_->bank->materialize(); }, [this] { frame_enc_w_->bank->unload(); });
    }
    PhaseScope refine_phase(Result &r) {
        return PhaseScope(
            this, "refine", r,
            [this] {
                refiner_w_->shared->materialize();
                refiner_w_->begin_stream(*arena_);
            },
            [this] {
                refiner_w_->end_stream();
                refiner_w_->shared->unload();
            });
    }
    PhaseScope ltx_vae_phase(Result &r) {
        if (!low_memory_) return {};
        return PhaseScope(
            this, "ltx vae", r, [this] { ltx_vae_w_->bank->materialize(); }, [this] { ltx_vae_w_->bank->unload(); });
    }
    PhaseScope audio_phase(Result &r) {
        if (!low_memory_) return {};
        return PhaseScope(
            this, "audio decoder", r, [this] { audio_w_->bank->materialize(); }, [this] { audio_w_->bank->unload(); });
    }
    PhaseScope decode_phase(Result &r) {
        if (!low_memory_) return {};
        return PhaseScope(
            this, "decoders", r,
            [this] { materialize_parallel({sol_w_->bank.get(), audio_w_->bank.get()}); },
            [this] {
                sol_w_->bank->unload();
                audio_w_->bank->unload();
            });
    }

    bool supports_ref2video() const {
        return std::find(configured_tasks_.begin(), configured_tasks_.end(), Task::ref2video) !=
               configured_tasks_.end();
    }

    // Native Sol VAE long-shot presets (6s/8s/10s): SolVae's period-5 modulo-RoPE Swin-3D kernel
    // signatures are invariant for any T = 5*k + 2 (T=47/57/72 reuse the existing sol_22/sol_37
    // kernels with zero temporal seams). Each candidate preset is dynamically verified against
    // both SolVae::has_kernels_for() and the active DiT sequence-length cap (40960 resident NVFP4
    // vs 51200 low-memory FP8 stream).
    void register_native_long_presets() {
        struct CanvasEntry {
            int width = 0, height = 0;
            std::string prefix;
        };
        std::vector<CanvasEntry> canvases;
        for (const auto &p : presets_) {
            if (p.refined || !p.sol_ready) continue;
            bool seen = false;
            for (const auto &c : canvases)
                if (c.width == p.width && c.height == p.height) {
                    seen = true;
                    break;
                }
            if (seen) continue;
            const auto slash = p.name.rfind('/');
            std::string prefix = (slash != std::string::npos)
                                     ? p.name.substr(0, slash)
                                     : (std::to_string(p.width) + "x" + std::to_string(p.height));
            canvases.push_back({p.width, p.height, std::move(prefix)});
        }
        const int dit_max = dit_->max_sequence_rows(true);
        const bool is_fp8 = dit_w_->fp8;
        int ready_count = 0;
        for (const auto &c : canvases) {
            for (double dur : {6.0, 8.0, 10.0}) {
                bool exists = false;
                for (const auto &existing : presets_)
                    if (!existing.refined && existing.width == c.width && existing.height == c.height &&
                        existing.duration == dur) {
                        exists = true;
                        break;
                    }
                if (exists) continue;
                const auto g = vhost::video_geometry(dur, c.width, c.height);
                Preset np;
                np.name = c.prefix + "/" + std::to_string(int(dur)) + "s";
                np.width = c.width;
                np.height = c.height;
                np.duration = dur;
                np.frame_count = g.frame_count;
                np.latent_t = g.latent_t;
                np.latent_h = g.latent_h;
                np.latent_w = g.latent_w;
                np.audio_t = g.audio_t;
                np.refined = false;

                const bool sol_ok = sol_->has_kernels_for(g.latent_t, g.latent_h, g.latent_w);
                constexpr int kMinPromptTokens = 128;
                constexpr int kTemplateOverhead = 8;
                const int base_i2v = g.video_rows + g.audio_rows + 2 * g.frame_rows + kTemplateOverhead;
                const int min_i2v_used = base_i2v + kMinPromptTokens;
                const int max_txt = dit_->max_text_rows(g, 1, true);
                const bool dit_ok =
                    (max_txt >= g.frame_rows + kTemplateOverhead + kMinPromptTokens) &&
                    (dit_->pick_padded(min_i2v_used, true) > 0);
                np.sol_ready = sol_ok && dit_ok;
                if (np.sol_ready) {
                    ++ready_count;
                } else if (!sol_ok) {
                    np.not_ready_reason = "missing Sol VAE decoder kernels for " + np.name + " (" +
                                          std::to_string(c.width) + "x" + std::to_string(c.height) + ", T=" +
                                          std::to_string(g.latent_t) + ")";
                } else {
                    std::string msg = np.name + " (" + std::to_string(c.width) + "x" + std::to_string(c.height) +
                                      ", " + std::to_string(g.frame_count) + " frames, T=" +
                                      std::to_string(g.latent_t) + ") requires ~" + std::to_string(base_i2v) +
                                      " DiT sequence rows (1-keyframe I2V), exceeding active " +
                                      std::string(is_fp8 ? "--memory low FP8 stream" : "--memory resident NVFP4") +
                                      " DiT limit (" + std::to_string(dit_max) + " rows)";
                    if (!is_fp8 && min_i2v_used <= 51200) {
                        msg += "; restart with --memory low (51200-row FP8 DiT), or use a smaller canvas/duration";
                    } else {
                        msg += "; use a smaller canvas (e.g. 480p or 4:3/1:1) or shorter duration (see GET /health presets)";
                    }
                    np.not_ready_reason = std::move(msg);
                }
                presets_.push_back(std::move(np));
            }
        }
        AXD_LOG("native Sol VAE long-shot presets: %d ready (DiT max %d rows, %s)", ready_count, dit_max,
                is_fp8 ? "low/fp8" : "resident/nvfp4");
    }

    const Preset &select_preset(int width, int height, const vhost::Geometry &g) const {
        for (auto &p : presets_) {
            if (p.width != width || p.height != height) continue;
            if (p.frame_count == g.frame_count) return p;
        }
        fail("unsupported video preset " + std::to_string(width) + "x" + std::to_string(height) + " (" +
             std::to_string(g.frame_count) + " frames); config/presets.json lists the available canvases");
    }

    // Mean/logvar moments of one frame, encoded like the official pipeline (vae_encoder_tiling): 256 px tiles
    // with at least 64 px overlap, blended in latent space. One tile kernel serves every frame size.
    std::vector<float> tiled_moments(const std::vector<float> &px, int h, int w) {
        if (!dir_->has_axmodel("image-vae-encode"))
            fail("the model directory has no image-vae-encode kernel (256 px VAE encoder tile)");
        if (h < kVaeEncTile || w < kVaeEncTile) fail("image is smaller than one VAE tile");
        if (!vae_enc_) vae_enc_ = std::make_unique<VaeEncoder>(*dir_);
        std::vector<int> ys, yo, xs, xo;
        edit::split_tiles(h, kVaeEncTile, 64, 16, ys, yo);
        edit::split_tiles(w, kVaeEncTile, 64, 16, xs, xo);
        std::vector<std::vector<float>> tiles;
        for (int ty : ys)
            for (int tx : xs) {
                std::vector<float> t(size_t(3) * kVaeEncTile * kVaeEncTile);
                for (int c = 0; c < 3; ++c)
                    for (int y = 0; y < kVaeEncTile; ++y)
                        std::copy_n(&px[(size_t(c) * h + ty + y) * w + tx], kVaeEncTile,
                                    &t[(size_t(c) * kVaeEncTile + y) * kVaeEncTile]);
                tiles.push_back(std::move(t));
            }
        auto moments_tiles = vae_enc_->encode_tiles(tiles);
        for (auto &v : yo) v /= 16;
        for (auto &v : xo) v /= 16;
        return edit::stitch_tiles(moments_tiles, kVaeEncMoments, kVaeEncTileLatent, kVaeEncTileLatent, yo, xo, h / 16,
                                  w / 16);
    }

    std::vector<float> encode_or_load_reference(RefEntry &ref, size_t index, const Request &req, Result &r) {
        (void)req;
        const std::string load = debug_load_path("reference_" + std::to_string(index) + "_latent");
        if (!load.empty()) {
            auto v = read_float_file(load, "AXD_LOAD_reference_" + std::to_string(index) + "_latent",
                                     "reference_" + std::to_string(index) + "_latent_normalized");
            if (v.size() != size_t(vhost::kLatentChannels) * ref.latent_h * ref.latent_w)
                fail("AXD_LOAD_reference_" + std::to_string(index) + "_latent has the wrong shape");
            return v;
        }
        const double t0 = now_s();
        int h = 0, w = 0;
        auto px = edit::vae_pixels(ref.prepared, h, w);
        if (h != ref.height || w != ref.width || h % 32 || w % 32)
            fail("reference VAE pixels do not match the prepared image size");
        auto moments = tiled_moments(px, h, w);
        TorchGenerator gen(kKeyframeEncodeSeed);
        auto eps = gen.randn(size_t(vhost::kLatentChannels) * ref.latent_h * ref.latent_w);
        auto latent = edit::posterior_latent(moments, eps, ref.latent_h, ref.latent_w, vhost::kSolMean.data(),
                                             vhost::kSolStd.data());
        r.seconds["reference_encode_" + std::to_string(index)] = now_s() - t0;
        return latent;
    }

    std::vector<float> encode_or_load_ref_video(RefEntry &ref, size_t index, Result &r) {
        const std::string load = debug_load_path("ref_video_" + std::to_string(index) + "_latent");
        const size_t want = size_t(vhost::kLatentChannels) * size_t(ref.latent_t) * size_t(ref.latent_h) *
                            size_t(ref.latent_w);
        if (!load.empty()) {
            auto v = read_float_file(load, "AXD_LOAD_ref_video_" + std::to_string(index) + "_latent",
                                     "ref_video_" + std::to_string(index) + "_latent");
            if (v.size() != want)
                fail("AXD_LOAD_ref_video_" + std::to_string(index) + "_latent has the wrong shape");
            return v;
        }
        if (!VideoVaeEncoder::available(*dir_))
            fail("ref2video with reference videos needs a video-vae-encode kernel in axmodels/manifest.json");
        if (!video_vae_enc_) video_vae_enc_ = std::make_unique<VideoVaeEncoder>(*dir_);
        const double t0 = now_s();
        int out_t = 0, out_h = 0, out_w = 0;
        auto latent = video_vae_enc_->encode(ref.prepared_frames, out_t, out_h, out_w);
        if (out_t != ref.latent_t || out_h != ref.latent_h || out_w != ref.latent_w || latent.size() != want)
            fail("VideoVaeEncoder returned unexpected shape for reference video " + std::to_string(index));
        r.seconds["ref_video_encode_" + std::to_string(index)] = now_s() - t0;
        AXD_LOG("ref video %zu encoded (%dx%d, %zu frames -> [24,%d,%d,%d]): %.2f s", index, ref.width, ref.height,
                ref.prepared_frames.size(), out_t, out_h, out_w,
                r.seconds["ref_video_encode_" + std::to_string(index)]);
        return latent;
    }

    std::vector<float> encode_or_load_ref_audio(RefEntry &ref, size_t index, Result &r) {
        const std::string load = debug_load_path("ref_audio_" + std::to_string(index) + "_latent");
        const size_t want = size_t(vhost::kAudioChannels) * 2 * size_t(ref.ref_audio_t);
        if (!load.empty()) {
            auto v = read_float_file(load, "AXD_LOAD_ref_audio_" + std::to_string(index) + "_latent",
                                     "ref_audio_" + std::to_string(index) + "_latent");
            if (v.size() != want)
                fail("AXD_LOAD_ref_audio_" + std::to_string(index) + "_latent has the wrong shape");
            return v;
        }
        if (!AudioVaeEncoder::available(*dir_))
            fail("ref2video with reference audio needs an audio-vae-encode kernel in axmodels/manifest.json");
        if (!audio_vae_enc_) audio_vae_enc_ = std::make_unique<AudioVaeEncoder>(*dir_);
        const double t0 = now_s();
        int out_t = 0;
        auto latent = audio_vae_enc_->encode(ref.prepared_audio, out_t);
        if (out_t != ref.ref_audio_t || latent.size() != want)
            fail("AudioVaeEncoder returned unexpected length for reference audio " + std::to_string(index));
        r.seconds["ref_audio_encode_" + std::to_string(index)] = now_s() - t0;
        AXD_LOG("ref audio %zu encoded (%zu samples -> [32,2,%d]): %.2f s", index, ref.prepared_audio.samples.size() / 2,
                out_t, r.seconds["ref_audio_encode_" + std::to_string(index)]);
        return latent;
    }

    std::vector<float> encode_or_load_keyframe(const Image &prepared, const vhost::Geometry &g, Result &r) {
        const std::string load = debug_load_path("keyframe_latent");
        if (!load.empty()) {
            auto v = read_float_file(load, "AXD_LOAD_keyframe_latent", "keyframe_latent_normalized");
            if (v.size() != size_t(vhost::kLatentChannels) * g.latent_h * g.latent_w)
                fail("AXD_LOAD_keyframe_latent must contain 24*T*H*W floats with T=1");
            dump_f32("keyframe_latent_normalized.safetensors",
                     {1, vhost::kLatentChannels, 1, g.latent_h, g.latent_w}, v);
            return v;
        }
        const double t0 = now_s();
        int h = 0, w = 0;
        auto px = edit::vae_pixels(prepared, h, w);
        const int lh = h / 16, lw = w / 16;
        if (lh != g.latent_h || lw != g.latent_w) fail("keyframe latent grid does not match the target canvas");
        auto moments = tiled_moments(px, h, w);
        TorchGenerator gen(kKeyframeEncodeSeed);
        auto eps = gen.randn(size_t(vhost::kLatentChannels) * lh * lw);
        auto latent = edit::posterior_latent(moments, eps, lh, lw, vhost::kSolMean.data(), vhost::kSolStd.data());
        r.seconds["keyframe_encode"] = now_s() - t0;
        dump_f32("keyframe_latent_normalized.safetensors", {1, vhost::kLatentChannels, 1, lh, lw}, latent);
        return latent;
    }

    void decode_and_finish(const std::vector<float> &latent, const std::vector<float> &audio_latent,
                           const vhost::Geometry &g, Result &r, Progress &progress, double t_all,
                           const std::vector<float> *refiner_latent = nullptr, int refiner_t = 0) {
        SolVae::Timing st;
        SolVideo frames;
        double t0 = now_s();
        if (refiner_latent) {
            // two-stage flow: the picture comes from the refiner's latent through the LTX video VAE
            progress("vae", 0, 1);
            PhaseScope phase = ltx_vae_phase(r);
            LtxVideoDecoder::Timing lt;
            frames = ltx_vae_->decode(*refiner_latent, refiner_t, g.latent_h, g.latent_w, lt, &progress, "vae");
            phase.end();
            r.metrics["ltx_vae_decode_s"] = lt.decode;
            r.metrics["ltx_vae_rgb_s"] = lt.rgb;
            AXD_LOG("video ltx_vae: %d tiles, decode %.2f s, to RGB %.2f s", lt.tiles, lt.decode, lt.rgb);
            r.seconds["vae"] = now_s() - t0;
        }
        PhaseScope decode_phase = refiner_latent ? this->audio_phase(r) : this->decode_phase(r);
        if (!refiner_latent) {
            progress("vae", 0, 2);
            t0 = now_s();
            frames = sol_->decode(latent, g.latent_t, g.latent_h, g.latent_w, st, &progress, "vae");
            r.seconds["vae"] = now_s() - t0;
        }
        r.video.width = frames.width;
        r.video.height = frames.height;
        r.video.fps = kVideoFps;
        r.video.frames.resize(frames.frames);
        for (int i = 0; i < frames.frames; ++i) {
            auto &f = r.video.frames[i];
            f.width = frames.width;
            f.height = frames.height;
            f.rgb.assign(frames.rgb.begin() + size_t(i) * frames.width * frames.height * 3,
                         frames.rgb.begin() + size_t(i + 1) * frames.width * frames.height * 3);
        }
        std::vector<uint8_t>().swap(frames.rgb);
        r.metrics["frames"] = frames.frames;
        r.metrics["sol_embed_s"] = st.embed;
        r.metrics["sol_layers_s"] = st.layers;
        r.metrics["sol_final_s"] = st.final;
        AXD_LOG("video sol_vae: %.2f s (embed %.2f, layers %.2f, final %.2f)", r.seconds["vae"], st.embed,
                st.layers, st.final);
        progress("audio_vae", 0, 1);
        t0 = now_s();
        AudioBigVGAN::Timing at;
        auto wave = audio_->decode(audio_latent, g.audio_t, at);
        r.audio.sample_rate = wave.sample_rate;
        r.audio.channels = wave.channels;
        r.audio.samples = std::move(wave.samples);
        r.seconds["audio_vae"] = now_s() - t0;
        r.metrics["audio_samples"] = double(r.audio.samples.size() / 2);
        AXD_LOG("video audio_vae: %.2f s", r.seconds["audio_vae"]);
        decode_phase.end();
        if (!debug_dump_dir().empty()) {
            std::vector<uint8_t> decoded;
            decoded.reserve(size_t(frames.frames) * frames.width * frames.height * 3);
            for (auto &f : r.video.frames) decoded.insert(decoded.end(), f.rgb.begin(), f.rgb.end());
            auto video_denorm = vhost::denormalize_video_latent(latent, g.latent_t, g.latent_h, g.latent_w);
            auto audio_denorm = audio_latent_denormalize(audio_latent, g.audio_t);
            const size_t n = r.audio.samples.size() / 2;
            std::vector<float> planar(size_t(2) * n);
            for (size_t i = 0; i < n; ++i)
                for (int c = 0; c < 2; ++c) planar[size_t(c) * n + i] = r.audio.samples[i * 2 + c];
            int32_t sample_rate = r.audio.sample_rate;
            std::vector<DumpTensor> batch = {
                {"final_video_latent", "F32", {1, vhost::kLatentChannels, g.latent_t, g.latent_h, g.latent_w},
                 latent.data(), latent.size() * 4},
                {"final_audio_latent", "F32", {1, vhost::kAudioChannels, 2, g.audio_t}, audio_latent.data(),
                 audio_latent.size() * 4},
                {"video_denormalized_before_decode", "F32",
                 {1, vhost::kLatentChannels, g.latent_t, g.latent_h, g.latent_w}, video_denorm.data(),
                 video_denorm.size() * 4},
                {"audio_denormalized_before_decode", "F32", {1, vhost::kAudioChannels, 2, g.audio_t},
                 audio_denorm.data(), audio_denorm.size() * 4},
                {"decoded_frames_uint8", "U8", {frames.frames, frames.height, frames.width, 3},
                 decoded.data(), decoded.size()},
                {"decoded_audio_waveform", "F32", {2, int64_t(n)}, planar.data(), planar.size() * 4},
                {"decoded_audio_sample_rate", "I32", {}, &sample_rate, sizeof(sample_rate)},
            };
            write_safetensors(debug_dump_dir() + "/final.safetensors", batch);
        }
        r.seconds["total"] = now_s() - t_all;
        AXD_LOG("video total: %.2f s", r.seconds["total"]);
        progress("done", 1, 1);
    }

    // Decodes one seed's video+audio inside an already-active shared `decode_phase`.
    void decode_one_sol_and_audio(const std::vector<float> &latent, const std::vector<float> &audio_latent,
                                  const vhost::Geometry &g, Result &r, Progress &progress, double t_all,
                                  int batch_index, int batch_total) {
        SolVae::Timing st;
        progress("vae", batch_index, batch_total);
        double t0 = now_s();
        SolVideo frames = sol_->decode(latent, g.latent_t, g.latent_h, g.latent_w, st, &progress, "vae");
        r.seconds["vae"] = now_s() - t0;
        r.video.width = frames.width;
        r.video.height = frames.height;
        r.video.fps = kVideoFps;
        r.video.frames.resize(frames.frames);
        for (int i = 0; i < frames.frames; ++i) {
            auto &f = r.video.frames[i];
            f.width = frames.width;
            f.height = frames.height;
            f.rgb.assign(frames.rgb.begin() + size_t(i) * frames.width * frames.height * 3,
                         frames.rgb.begin() + size_t(i + 1) * frames.width * frames.height * 3);
        }
        std::vector<uint8_t>().swap(frames.rgb);
        r.metrics["frames"] = frames.frames;
        r.metrics["sol_embed_s"] = st.embed;
        r.metrics["sol_layers_s"] = st.layers;
        r.metrics["sol_final_s"] = st.final;
        AXD_LOG("video batch [%d/%d] sol_vae: %.2f s (embed %.2f, layers %.2f, final %.2f)", batch_index + 1,
                batch_total, r.seconds["vae"], st.embed, st.layers, st.final);
        if (progress.cancel) throw Cancelled();
        progress("audio_vae", batch_index, batch_total);
        t0 = now_s();
        AudioBigVGAN::Timing at;
        auto wave = audio_->decode(audio_latent, g.audio_t, at);
        r.audio.sample_rate = wave.sample_rate;
        r.audio.channels = wave.channels;
        r.audio.samples = std::move(wave.samples);
        r.seconds["audio_vae"] = now_s() - t0;
        r.metrics["audio_samples"] = double(r.audio.samples.size() / 2);
        AXD_LOG("video batch [%d/%d] audio_vae: %.2f s", batch_index + 1, batch_total, r.seconds["audio_vae"]);
        r.seconds["total"] = now_s() - t_all;
    }

    std::array<int, 2> canonical_pyramid_hw(const vhost::Geometry &g) const {
        const std::string aspect = vhost::nearest_video_aspect(g.latent_w * 16, g.latent_h * 16);
        int aw = 0, ah = 0;
        vhost::parse_aspect_ratio(aspect, aw, ah);
        const auto canvas = vhost::video_canvas(768, aw, ah);
        for (const auto &p : presets_) {
            if (!p.refined && p.width == canvas[0] && p.height == canvas[1]) {
                if (g.latent_h >= p.latent_h && g.latent_w >= p.latent_w) return {g.latent_h, g.latent_w};
                return {p.latent_h, p.latent_w};
            }
        }
        return vhost::canonical_pyramid_latent_hw(g.latent_h, g.latent_w);
    }

    struct TextCacheEntry {
        TextPresentation pres;
        std::string refiner_lora_key;
        std::vector<uint16_t> text_hidden;
        std::vector<uint16_t> refined_text;
    };
    struct KeyframeCacheEntry {
        std::vector<float> latent;
        std::vector<float> clean_rows;
    };

    LruCache<Sha256Digest, TextCacheEntry> text_cache_{8};
    LruCache<Sha256Digest, KeyframeCacheEntry> keyframe_cache_{16};
    LruCache<Sha256Digest, KeyframeCacheEntry> ref_video_cache_{4};
    LruCache<Sha256Digest, KeyframeCacheEntry> ref_audio_cache_{8};
    std::unique_ptr<Runtime> rt_;
    std::unique_ptr<ModelDir> dir_;
    std::unique_ptr<Tokenizer> tok_;
    std::unique_ptr<TextWeights> text_w_;
    std::unique_ptr<VideoDitWeights> dit_w_;
    std::unique_ptr<SolVaeWeights> sol_w_;
    std::unique_ptr<AudioVaeWeights> audio_w_;
    std::unique_ptr<TextEncoder> text_;
    std::unique_ptr<VideoDit> dit_;
    std::unique_ptr<SolVae> sol_;
    std::unique_ptr<AudioBigVGAN> audio_;
    std::unique_ptr<LatentBridgeWeights> bridge_w_;
    std::unique_ptr<LatentBridge> bridge_;
    std::unique_ptr<LtxVaeWeights> ltx_vae_w_;
    std::unique_ptr<LtxVideoDecoder> ltx_vae_;
    std::unique_ptr<LtxRefinerWeights> refiner_w_;
    std::unique_ptr<LtxRefiner> refiner_;
    std::unique_ptr<LtxFrameEncoderWeights> frame_enc_w_;
    std::unique_ptr<LtxFrameEncoder> frame_enc_;
    std::unique_ptr<VisionEncoder> vit_;
    std::unique_ptr<VaeEncoder> vae_enc_;
    std::unique_ptr<VideoVaeEncoder> video_vae_enc_;
    std::unique_ptr<AudioVaeEncoder> audio_vae_enc_;
    std::unique_ptr<VideoLoraManager> video_lora_;
    std::vector<Preset> presets_;
    std::vector<Task> configured_tasks_;
    std::string adaln_override_path_;
    int reference_short_edge_ = 768;
    double load_s_ = 0;
    bool low_memory_ = false;
    std::unique_ptr<Arena> arena_;  // low memory: the one weight arena all phases share
    size_t cmm_peak_ = 0;
};

}  // namespace

std::unique_ptr<ModelPlugin> create_minimax_h3_video(const std::string &dir, const ModelOptions &opt) {
    return std::make_unique<H3VideoModel>(dir, opt);
}

}  // namespace axd
