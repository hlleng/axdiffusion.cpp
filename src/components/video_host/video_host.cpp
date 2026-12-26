#include "video_host.hpp"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <limits>
#include <map>
#include <stdexcept>

#include "common.hpp"
#include "random.hpp"

namespace axd::vhost {
namespace {

constexpr double kPi = 3.141592653589793238462643383279502884;

int ceil_div(int a, int b) { return (a + b - 1) / b; }

uint16_t f16_from_f32(float f) {
    uint32_t x;
    std::memcpy(&x, &f, sizeof(x));
    const uint32_t sign = (x >> 16) & 0x8000u;
    const uint32_t exp = (x >> 23) & 0xFFu;
    uint32_t mant = x & 0x7FFFFFu;
    if (exp == 0xFFu) return uint16_t(sign | 0x7C00u | (mant ? 0x200u : 0u));
    int e = int(exp) - 127 + 15;
    if (e <= 0) {
        if (e < -10) return uint16_t(sign);
        mant |= 0x800000u;
        const int shift = 14 - e;
        uint32_t h = mant >> shift;
        const uint32_t rem = mant & ((1u << shift) - 1u);
        const uint32_t halfway = 1u << (shift - 1);
        if (rem > halfway || (rem == halfway && (h & 1u))) ++h;
        return uint16_t(sign | h);
    }
    if (e >= 31) return uint16_t(sign | 0x7C00u);
    uint32_t h = (uint32_t(e) << 10) | (mant >> 13);
    const uint32_t rem = mant & 0x1FFFu;
    if (rem > 0x1000u || (rem == 0x1000u && (h & 1u))) ++h;
    return uint16_t(sign | h);
}

std::vector<std::pair<int, int>> spans(int n, int shift, int size) {
    std::vector<std::pair<int, int>> out;
    for (int i = 0; i < ceil_div(n + shift, size); ++i) {
        int lo = std::max(i * size - shift, 0);
        int hi = std::min((i + 1) * size - shift, n);
        if (hi > lo) out.emplace_back(lo, hi);
    }
    return out;
}

}  // namespace

int align_frame_count(int frames) {
    if (frames <= 0) return 1;
    return frames + ((5 - frames) % 17 + 17) % 17;
}

int align_ref_video_frames(int frames) {
    if (frames < 5) fail("reference video needs at least 5 frames (~0.2s at 24 fps)");
    return frames - ((frames - 5) % 17);
}

int video_latent_t(int frame_count) {
    if (frame_count <= 5) return 2;
    return ((frame_count - 5) / 17) * 5 + 2;
}

int decoded_frame_count(int latent_t) {
    if (latent_t <= 0) return 0;
    return 4 * latent_t - 3 * ceil_div(latent_t, kSolBlock);
}

Geometry video_geometry(double duration_seconds, int width, int height) {
    if (!(duration_seconds > 0)) fail("video duration must be positive");
    const int raw = int(std::llround(duration_seconds * kFps));
    return video_geometry_frames(align_frame_count(raw), width, height);
}

Geometry video_geometry_frames(int frame_count, int width, int height) {
    Geometry g;
    g.frame_count = align_frame_count(frame_count);
    g.latent_t = video_latent_t(g.frame_count);
    g.audio_t = int(std::llround(double(g.frame_count) / kFps * kAudioT));
    if (width % 16 || height % 16) fail("video width and height must be multiples of 16");
    g.latent_h = height / 16;
    g.latent_w = width / 16;
    if (g.latent_h % 2 || g.latent_w % 2) fail("video latent height and width must be even");
    g.frame_rows = (g.latent_h / 2) * (g.latent_w / 2);
    g.video_rows = g.latent_t * g.frame_rows;
    g.audio_rows = 2 * g.audio_t;
    return g;
}

bool valid_keyframe_indices(const std::vector<int> &indices) {
    return indices == std::vector<int>{0} || indices == std::vector<int>{-1} || indices == std::vector<int>{0, -1};
}

Layout packed_layout(const Geometry &g, int text_len, int cond_frames,
                     const std::vector<int32_t> *text_tags, const std::vector<int> *keyframe_indices) {
    if (text_len <= 0) fail("text row count must be positive");
    if (cond_frames < 0 || cond_frames > 2) fail("FL2VA supports one or two keyframes");
    Layout l;
    l.g = g;
    l.text_len = text_len;
    l.cond_frames = cond_frames;
    if (keyframe_indices) {
        if (int(keyframe_indices->size()) != cond_frames) fail("one keyframe index per keyframe is required");
        l.keyframe_indices = *keyframe_indices;
    } else if (cond_frames == 2) {
        l.keyframe_indices = {0, -1};
    } else {
        l.keyframe_indices.assign(cond_frames, 0);
    }
    if (cond_frames && !valid_keyframe_indices(l.keyframe_indices))
        fail("FL2VA keyframes must pin the first frame, the last frame, or both (in that order)");
    if (text_tags) {
        if (int(text_tags->size()) != text_len) fail("text tag count does not match text rows");
        l.text_tags = *text_tags;
    } else {
        l.text_tags.assign(text_len, 1);
    }
    l.cond_video_rows = cond_frames * g.frame_rows;
    l.cond_audio_rows = 0;
    l.cond_rows = l.cond_video_rows;
    l.used = text_len + l.cond_rows + g.audio_rows + g.video_rows;
    return l;
}

Layout packed_layout(const Geometry &g, int text_len, const std::vector<std::array<int, 2>> &reference_latent_hw,
                     const std::vector<int32_t> *text_tags) {
    if (reference_latent_hw.empty()) fail("Ref2VA needs at least one reference image");
    std::vector<RefBlockSpec> refs;
    refs.reserve(reference_latent_hw.size());
    for (auto hw : reference_latent_hw) {
        RefBlockSpec spec;
        spec.kind = Layout::RefKind::image;
        spec.latent_t = 1;
        spec.latent_h = hw[0];
        spec.latent_w = hw[1];
        spec.ref_audio_t = 0;
        refs.push_back(spec);
    }
    return packed_layout(g, text_len, refs, text_tags);
}

Layout packed_layout(const Geometry &g, int text_len, const std::vector<RefBlockSpec> &refs,
                     const std::vector<int32_t> *text_tags) {
    if (text_len <= 0) fail("text row count must be positive");
    if (refs.empty()) fail("Ref2VA needs at least one reference block");
    Layout l;
    l.g = g;
    l.text_len = text_len;
    l.cond_frames = int(refs.size());
    if (text_tags) {
        if (int(text_tags->size()) != text_len) fail("text tag count does not match text rows");
        l.text_tags = *text_tags;
    } else {
        l.text_tags.assign(text_len, 1);
    }
    for (const auto &spec : refs) {
        Layout::CondBlock b;
        b.kind = spec.kind;
        if (spec.kind == Layout::RefKind::image) {
            if (spec.latent_h <= 0 || spec.latent_w <= 0 || spec.latent_h % 2 || spec.latent_w % 2)
                fail("reference latent height/width must be positive and even");
            b.latent_t = 1;
            b.latent_h = spec.latent_h;
            b.latent_w = spec.latent_w;
            b.ref_audio_t = 0;
            b.rows = (b.latent_h / 2) * (b.latent_w / 2);
            b.audio_rows = 0;
        } else if (spec.kind == Layout::RefKind::audio) {
            if (spec.ref_audio_t < 0) fail("reference audio latent length must be non-negative");
            b.latent_t = 0;
            b.latent_h = 0;
            b.latent_w = 0;
            b.ref_audio_t = spec.ref_audio_t;
            b.rows = 0;
            b.audio_rows = 2 * spec.ref_audio_t;
        } else {  // video or video_audio
            if (spec.latent_t <= 0) fail("reference video latent_t must be positive");
            if (spec.latent_h <= 0 || spec.latent_w <= 0 || spec.latent_h % 2 || spec.latent_w % 2)
                fail("reference video latent height/width must be positive and even");
            if (spec.ref_audio_t < 0) fail("reference video audio latent length must be non-negative");
            b.latent_t = spec.latent_t;
            b.latent_h = spec.latent_h;
            b.latent_w = spec.latent_w;
            b.ref_audio_t = spec.ref_audio_t;
            b.rows = spec.latent_t * (b.latent_h / 2) * (b.latent_w / 2);
            b.audio_rows = 2 * spec.ref_audio_t;
        }
        l.cond_video_rows += b.rows;
        l.cond_audio_rows += b.audio_rows;
        l.cond_rows += b.rows + b.audio_rows;
        l.cond_blocks.push_back(b);
    }
    l.used = text_len + l.cond_rows + g.audio_rows + g.video_rows;
    return l;
}

TextPresentation text_presentation(const std::vector<int32_t> &label_ids,
                                   const std::vector<int32_t> &prompt_ids, int image_tokens,
                                   int vision_start_id, int image_pad_id, int vision_end_id) {
    if (image_tokens < 0) fail("image token count must be non-negative");
    TextPresentation p;
    if (image_tokens) {
        for (int32_t id : label_ids) p.ids.push_back(id), p.tags.push_back(1), p.mm_types.push_back(0);
        p.ids.push_back(vision_start_id), p.tags.push_back(0), p.mm_types.push_back(0);
        for (int i = 0; i < image_tokens; ++i)
            p.ids.push_back(image_pad_id), p.tags.push_back(0), p.mm_types.push_back(1);
        p.ids.push_back(vision_end_id), p.tags.push_back(0), p.mm_types.push_back(0);
        p.image_tokens = image_tokens;
    }
    for (int32_t id : prompt_ids) p.ids.push_back(id), p.tags.push_back(1), p.mm_types.push_back(0);
    p.prompt_tokens = int(prompt_ids.size());
    return p;
}

TextPresentation text_presentation_multi(const std::vector<std::vector<int32_t>> &label_ids,
                                         const std::vector<int32_t> &prompt_ids,
                                         const std::vector<int> &image_tokens, int vision_start_id,
                                         int image_pad_id, int vision_end_id) {
    if (label_ids.size() != image_tokens.size()) fail("one label per reference image is required");
    std::vector<PresentationPart> parts;
    parts.reserve(image_tokens.size());
    for (size_t img = 0; img < image_tokens.size(); ++img) parts.push_back({label_ids[img], image_tokens[img]});
    return text_presentation_parts(parts, prompt_ids, vision_start_id, image_pad_id, vision_end_id);
}

TextPresentation text_presentation_parts(const std::vector<PresentationPart> &parts,
                                         const std::vector<int32_t> &prompt_ids, int vision_start_id,
                                         int image_pad_id, int vision_end_id) {
    TextPresentation p;
    for (const auto &part : parts) {
        if (part.vision_tokens < 0) fail("vision token count must be non-negative");
        for (int32_t id : part.label_ids) p.ids.push_back(id), p.tags.push_back(1), p.mm_types.push_back(0);
        if (part.vision_tokens > 0) {
            p.ids.push_back(vision_start_id), p.tags.push_back(0), p.mm_types.push_back(0);
            for (int i = 0; i < part.vision_tokens; ++i)
                p.ids.push_back(image_pad_id), p.tags.push_back(0), p.mm_types.push_back(1);
            p.ids.push_back(vision_end_id), p.tags.push_back(0), p.mm_types.push_back(0);
            p.image_tokens += part.vision_tokens;
        }
    }
    for (int32_t id : prompt_ids) p.ids.push_back(id), p.tags.push_back(1), p.mm_types.push_back(0);
    p.prompt_tokens = int(prompt_ids.size());
    return p;
}

std::array<int, 2> reference_image_size(int width, int height, int short_edge) {
    if (width <= 0 || height <= 0 || short_edge <= 0) fail("reference image size and short edge must be positive");
    if (width > 4 * height || height > 4 * width)
        fail("reference image aspect ratio is outside 1:4..4:1: " + std::to_string(width) + "x" +
             std::to_string(height));
    const double scale = double(short_edge) / std::min(width, height);
    auto axis = [&](int v) { return std::max(32, int(std::nearbyint(v * scale / 32.0)) * 32); };
    return {axis(width), axis(height)};
}

std::array<int, 2> ref_video_canvas(int width, int height, int short_edge) {
    if (width <= 0 || height <= 0 || short_edge <= 0) fail("reference video size and short edge must be positive");
    const auto cap = video_canvas(short_edge, double(width), double(height));
    if (int64_t(width) * height < int64_t(cap[0]) * cap[1]) {
        auto axis = [](int v) { return std::max(32, int(std::nearbyint(double(v) / 32.0)) * 32); };
        return {axis(width), axis(height)};
    }
    return cap;
}

std::vector<VideoVitBlock> ref_video_vit_blocks(int frame_count, int fps) {
    if (frame_count <= 0) fail("reference video frame count must be positive");
    if (fps <= 0) fail("reference video fps must be positive");
    const int stride = std::max(1, fps / 2);  // 2 fps sampling (stride = 12 at 24 fps)
    std::vector<int> idx;
    std::vector<double> ts;
    for (int f = 0; f < frame_count; f += stride) {
        idx.push_back(f);
        ts.push_back(double(ts.size()) / 2.0);
    }
    if (idx.size() % 2 == 1) {
        idx.push_back(idx.back());
        ts.push_back(ts.back());
    }
    std::vector<VideoVitBlock> blocks;
    blocks.reserve(idx.size() / 2);
    for (size_t i = 0; i < idx.size(); i += 2)
        blocks.push_back({idx[i], idx[i + 1], (ts[i] + ts[i + 1]) / 2.0});
    return blocks;
}

std::vector<float> time_shift_sigmas(int steps, float shift) {
    if (steps <= 0 || !(shift > 0)) fail("steps and shift must be positive");
    // torch.linspace(1, 1/N, N), computed in float32 like the upstream code.
    std::vector<float> q(steps);
    for (int i = 0; i < steps; ++i) {
        if (steps == 1) q[i] = 1.0f;
        else q[i] = 1.0f + (1.0f / steps - 1.0f) * (float(i) / float(steps - 1));
    }
    std::vector<float> out;
    out.reserve(steps + 1);
    for (float v : q) {
        float s = shift * v / (1.0f + (shift - 1.0f) * v);
        if (out.empty() || s != out.back()) out.push_back(s);
    }
    out.push_back(0.0f);
    return out;
}

const std::vector<std::string> &video_aspect_ratios() {
    static const std::vector<std::string> ratios = {"21:9", "16:9", "4:3", "1:1", "3:4", "9:16"};
    return ratios;
}

bool parse_aspect_ratio(const std::string &text, int &w, int &h) {
    const auto colon = text.find(':');
    if (colon == std::string::npos || colon == 0 || colon + 1 == text.size()) return false;
    try {
        size_t a = 0, b = 0;
        const int pw = std::stoi(text.substr(0, colon), &a), ph = std::stoi(text.substr(colon + 1), &b);
        if (a != colon || b != text.size() - colon - 1 || pw <= 0 || ph <= 0) return false;
        w = pw, h = ph;
        return true;
    } catch (...) {
        return false;
    }
}

std::array<int, 2> video_canvas(int short_edge, double aspect_w, double aspect_h) {
    if (short_edge <= 0 || !(aspect_w > 0) || !(aspect_h > 0)) fail("video canvas needs a positive short edge and ratio");
    const double ratio = aspect_w / aspect_h;
    if (ratio < 0.25 || ratio > 4.0) fail("video aspect ratio must be within 1:4..4:1");
    // The area cap is the 16:9 canvas of this short edge: 768x1344 upstream (MINIMAX_H3_MAX_PIXELS); our extra
    // 480/360/240 classes (16:9 only) use their own 16:9 canvas.
    int cap_w = 0;
    if (short_edge == 768) cap_w = 1344;
    else if (short_edge == 480) cap_w = 864;
    else if (short_edge == 360) cap_w = 640;
    else if (short_edge == 240) cap_w = 427;
    else fail("video short edge must be 240, 360, 480 or 768");
    const double max_pixels = double(short_edge) * cap_w;
    double w = ratio >= 1.0 ? short_edge * ratio : short_edge;
    double h = ratio >= 1.0 ? short_edge : short_edge / ratio;
    if (w * h > max_pixels) {
        const double s = std::sqrt(max_pixels / (w * h));
        w *= s, h *= s;
    }
    // Python round(): half to even, which is what nearbyint does in the default rounding mode.
    auto axis = [](double v) { return std::max(32, int(std::nearbyint(v / 32.0)) * 32); };
    return {axis(w), axis(h)};
}

std::string nearest_video_aspect(int width, int height) {
    if (width <= 0 || height <= 0) fail("image size must be positive");
    const double r = std::log(double(width) / height);
    std::string best;
    double best_d = 1e30;
    for (const auto &a : video_aspect_ratios()) {
        int w = 0, h = 0;
        parse_aspect_ratio(a, w, h);
        const double d = std::fabs(std::log(double(w) / h) - r);
        if (d < best_d) best_d = d, best = a;
    }
    return best;
}

bool valid_preset(int width, int height, double duration) {
    if (duration != 3 && duration != 5 && duration != 6 && duration != 8 && duration != 10) return false;
    for (int se : {480, 360, 240}) {
        const auto c = video_canvas(se, 16, 9);
        if (c[0] == width && c[1] == height) return true;
    }
    for (const auto &a : video_aspect_ratios()) {
        int w = 0, h = 0;
        parse_aspect_ratio(a, w, h);
        const auto c = video_canvas(768, w, h);
        if (c[0] == width && c[1] == height) return true;
    }
    return false;
}

int select_video_tier(int used, const std::vector<VideoTier> &tiers) {
    if (used <= 0) return 0;
    for (const auto &t : tiers)
        if (used <= t.padded && t.padded - t.granule < used) return t.padded;
    return 0;
}

StepIndices step_indices(const Layout &layout, int padded, float sigma_video, float sigma_audio) {
    const float tv = 1.0f - sigma_video;
    const float ta = 1.0f - sigma_audio;
    const float tk_vis = std::max(tv, 0.999f);
    const float tk_aud = std::max(ta, 1.0f);

    StepIndices o;
    float vals[3] = {0.0f, 0.0f, 0.0f};
    int n = 0;
    auto push_unique = [&](const std::vector<float> &raw) {
        std::vector<float> sorted = raw;
        std::sort(sorted.begin(), sorted.end());
        sorted.erase(std::unique(sorted.begin(), sorted.end()), sorted.end());
        n = int(sorted.size());
        if (n > 3) fail("internal timestep slot overflow");
        for (int i = 0; i < n; ++i) vals[i] = sorted[size_t(i)];
        for (int i = n; i < 3; ++i) vals[i] = vals[n - 1];
    };
    auto slot = [&](float v) {
        for (int i = 0; i < n; ++i)
            if (vals[i] == v) return i;
        fail("internal timestep slot mismatch");
    };

    int slot_video = 0, slot_text = 0, slot_audio = 0, slot_cond_vis = 0, slot_cond_aud = 0;
    if (!layout.has_ref_audio()) {
        push_unique({tv, ta, tk_vis});
        slot_video = slot(tv);
        slot_text = slot(tv);
        slot_audio = slot(ta);
        slot_cond_vis = slot(tk_vis);
        slot_cond_aud = slot_cond_vis;
    } else {
        std::vector<float> cand = {tv, ta, tk_aud};
        if (layout.has_ref_visual()) cand.push_back(tk_vis);
        std::sort(cand.begin(), cand.end());
        cand.erase(std::unique(cand.begin(), cand.end()), cand.end());
        if (cand.size() <= 3) {
            push_unique(cand);
            slot_video = slot(tv);
            slot_text = slot(tv);
            slot_audio = slot(ta);
            slot_cond_vis = layout.has_ref_visual() ? slot(tk_vis) : slot_video;
            slot_cond_aud = slot(tk_aud);
        } else {
            // 4 distinct timesteps: tv, ta, tk_vis (0.999, visual tag 0), tk_aud (1.0, audio tag 2).
            // Since tk_vis != tv and tk_vis != ta, tag=2 of slot_cond_vis is otherwise unused and hosts tk_aud.
            push_unique({tv, ta, tk_vis});
            slot_video = slot(tv);
            slot_text = slot(tv);
            slot_audio = slot(ta);
            slot_cond_vis = slot(tk_vis);
            slot_cond_aud = slot_cond_vis;
            o.has_audio_cond_override = true;
            o.audio_cond_slot = slot_cond_aud;
            o.audio_cond_timestep = tk_aud;
        }
    }

    for (int i = 0; i < 3; ++i) o.timesteps[i] = vals[i];
    o.combined.assign(padded, 0);
    o.inverse.assign(padded, 0);
    int r = 0;
    auto fill = [&](int count, uint32_t tag, int s) {
        for (int i = 0; i < count; ++i, ++r) {
            o.combined[r] = tag + uint32_t(3 * s);
            o.inverse[r] = s;
        }
    };
    for (int i = 0; i < layout.text_len; ++i, ++r) {
        const int tag = layout.text_tags.empty() ? 1 : layout.text_tags[i];
        if (tag != 0 && tag != 1) fail("text row tag must be 0 or 1");
        o.combined[r] = uint32_t(tag) + uint32_t(3 * slot_text);
        o.inverse[r] = slot_text;
    }
    if (layout.cond_blocks.empty()) {
        fill(layout.cond_rows, 0u, slot_cond_vis);
    } else {
        for (const auto &b : layout.cond_blocks) {
            if (b.audio_rows > 0) fill(b.audio_rows, 2u, slot_cond_aud);
            if (b.rows > 0) fill(b.rows, 0u, slot_cond_vis);
        }
    }
    fill(layout.g.audio_rows, 2u, slot_audio);
    fill(layout.g.video_rows, 0u, slot_video);
    if (r != layout.used) fail("packed layout row mismatch");
    if (layout.cond_blocks.empty()) {
        // Existing FL2VA goldens keep both index arrays zero on padding rows.
        fill(padded - layout.used, 0u, 0);
    } else {
        // Ref2VA's padded_plan points padding at the video slot.
        for (int i = 0; i < padded - layout.used; ++i, ++r) {
            o.combined[r] = 3u * uint32_t(slot_video);
            o.inverse[r] = slot_video;
        }
    }
    return o;
}

std::vector<std::array<double, 3>> packed_positions(const Layout &layout) {
    const auto &g = layout.g;
    std::vector<std::array<double, 3>> pos(layout.used);
    // Match numpy.linspace(left, right, dim/2, endpoint=False) bit for bit:
    // the step is (right-left)/count, not ratio/count (right-left can round).
    auto axis_grid = [](int dim, int h, int w, int k) {
        const double ratio = dim / std::sqrt(double(h) * w);
        const double left = (1.0 - ratio) / 2.0;
        const double right = left + ratio;
        const double step = (right - left) / double(dim / 2);
        return (left + step * double(k)) * 32.0;
    };
    std::vector<double> hg(g.latent_h / 2), wg(g.latent_w / 2);
    for (int i = 0; i < int(hg.size()); ++i) hg[i] = axis_grid(g.latent_h, g.latent_h, g.latent_w, i);
    for (int i = 0; i < int(wg.size()); ++i) wg[i] = axis_grid(g.latent_w, g.latent_h, g.latent_w, i);
    static constexpr double span[5] = {5.0 / 3, 20.0 / 3, 20.0 / 3, 20.0 / 3, 20.0 / 3};
    auto video_span_sum = [&](int n) {
        double s = 0.0;
        for (int k = 0; k < n; ++k) s += span[k % 5];
        return s;
    };
    auto emit_audio = [&](int &r, double origin, int rt, double w_low, double w_high) {
        for (int c = 0; c < 2; ++c)
            for (int t = 0; t < rt; ++t)
                pos[r++] = {origin + double(t), 0.0, c == 0 ? w_low : w_high};
    };
    auto emit_video = [&](int &r, double origin, int vt, const std::vector<double> &vhg,
                          const std::vector<double> &vwg) {
        double acc = 0.0;
        for (int k = 0; k < vt; ++k) {
            if (k > 0) acc += span[(k - 1) % 5];
            const double tk = origin + acc;
            for (size_t y = 0; y < vhg.size(); ++y)
                for (size_t x = 0; x < vwg.size(); ++x) pos[r++] = {tk, vhg[y], vwg[x]};
        }
    };

    int r = 0;
    for (int i = 0; i < layout.text_len; ++i) pos[r++] = {double(i), 0.0, 0.0};

    double cursor = double(layout.text_len);
    if (layout.cond_blocks.empty()) {
        // Upstream packed_sequence.py: a first-frame block sits at the video origin, a last-frame block at
        // origin + (full temporal span) - 5/3, where the span sums 5/3 * (1, 4, 4, 4, 4)[k % 5] over all
        // latent frames.
        const double total_span = video_span_sum(g.latent_t);
        for (int b = 0; b < layout.cond_frames; ++b) {
            const int anchor = b < int(layout.keyframe_indices.size()) ? layout.keyframe_indices[b] : 0;
            const double t = anchor == 0 ? double(layout.text_len) : double(layout.text_len) + total_span - 5.0 / 3;
            for (int i = 0; i < g.frame_rows; ++i) {
                const int y = i / (g.latent_w / 2), x = i % (g.latent_w / 2);
                pos[r++] = {t, hg[y], wg[x]};
            }
        }
    } else {
        // Exact ComfyUI PackedLayout ref block ordering and _ref_t_span advancement.
        for (const auto &b : layout.cond_blocks) {
            if (b.kind == Layout::RefKind::image) {
                for (int y = 0; y < b.latent_h / 2; ++y)
                    for (int x = 0; x < b.latent_w / 2; ++x)
                        pos[r++] = {cursor, axis_grid(b.latent_h, b.latent_h, b.latent_w, y),
                                    axis_grid(b.latent_w, b.latent_h, b.latent_w, x)};
                cursor += 1.0;
            } else if (b.kind == Layout::RefKind::audio) {
                if (b.ref_audio_t > 0) emit_audio(r, cursor, b.ref_audio_t, wg.front(), wg.back());
                cursor += double(b.ref_audio_t);
            } else {  // video or video_audio
                std::vector<double> rhg(size_t(b.latent_h / 2)), rwg(size_t(b.latent_w / 2));
                for (int i = 0; i < b.latent_h / 2; ++i) rhg[size_t(i)] = axis_grid(b.latent_h, b.latent_h, b.latent_w, i);
                for (int i = 0; i < b.latent_w / 2; ++i) rwg[size_t(i)] = axis_grid(b.latent_w, b.latent_h, b.latent_w, i);
                if (b.ref_audio_t > 0) emit_audio(r, cursor, b.ref_audio_t, rwg.front(), rwg.back());
                emit_video(r, cursor, b.latent_t, rhg, rwg);
                cursor += std::max(double(b.ref_audio_t), video_span_sum(b.latent_t));
            }
        }
    }

    // Target audio and target video share the same temporal origin `cursor` (audio does not advance it).
    if (g.audio_t > 0) emit_audio(r, cursor, g.audio_t, wg.front(), wg.back());
    emit_video(r, cursor, g.latent_t, hg, wg);
    if (r != layout.used) fail("position row mismatch");
    return pos;
}

std::vector<uint16_t> rope_cache(const std::vector<std::array<double, 3>> &positions, int padded,
                                 const std::vector<float> &inv_freq) {
    if (inv_freq.size() != 16) fail("rope.inv_freq must have 16 values");
    std::vector<uint16_t> out(size_t(padded) * 96, 0);
    for (int r = 0; r < padded; ++r) {
        const std::array<double, 3> p = r < int(positions.size()) ? positions[r] : std::array<double, 3>{0, 0, 0};
        for (int a = 0; a < 3; ++a)
            for (int i = 0; i < 16; ++i) {
                const double f = p[a] * inv_freq[i];
                out[size_t(r) * 96 + a * 16 + i] = f32_to_bf16(float(std::cos(f)));
                out[size_t(r) * 96 + 48 + a * 16 + i] = f32_to_bf16(float(std::sin(f)));
            }
    }
    return out;
}

std::vector<int32_t> duplicated_position_ids(int padded) {
    std::vector<int32_t> out(size_t(padded) * 8);
    for (int i = 0; i < padded; ++i)
        for (int j = 0; j < 8; ++j) out[size_t(i) * 8 + j] = i;
    return out;
}

std::vector<float> patchify_video(const std::vector<float> &latent, int channels, int t, int h, int w) {
    if (int(latent.size()) != channels * t * h * w) fail("patchify latent size mismatch");
    const int h2 = h / 2, w2 = w / 2;
    const int rows = t * h2 * w2;
    std::vector<float> out(size_t(rows) * channels * 4);
    for (int ti = 0; ti < t; ++ti)
        for (int y = 0; y < h; ++y)
            for (int x = 0; x < w; ++x)
                for (int c = 0; c < channels; ++c) {
                    const int r = (ti * h2 + y / 2) * w2 + x / 2;
                    const int col = c * 4 + (y % 2) * 2 + (x % 2);
                    out[size_t(r) * channels * 4 + col] =
                        latent[((size_t(c) * t + ti) * h + y) * w + x];
                }
    return out;
}

std::vector<float> unpatchify_video(const std::vector<float> &rows, int channels, int t, int h, int w) {
    const int h2 = h / 2, w2 = w / 2;
    if (int(rows.size()) != t * h2 * w2 * channels * 4) fail("unpatchify row size mismatch");
    std::vector<float> out(size_t(channels) * t * h * w);
    for (int ti = 0; ti < t; ++ti)
        for (int y = 0; y < h; ++y)
            for (int x = 0; x < w; ++x)
                for (int c = 0; c < channels; ++c) {
                    const int r = (ti * h2 + y / 2) * w2 + x / 2;
                    const int col = c * 4 + (y % 2) * 2 + (x % 2);
                    out[((size_t(c) * t + ti) * h + y) * w + x] = rows[size_t(r) * channels * 4 + col];
                }
    return out;
}

std::vector<float> first_frame_of_noise(const std::vector<float> &noise, int channels, int frames, int h, int w) {
    const size_t frame = size_t(h) * w;
    const size_t stride = frame * frames;
    if (noise.size() != size_t(channels) * stride) fail("condition noise shape mismatch");
    std::vector<float> out(size_t(channels) * frame);
    for (int c = 0; c < channels; ++c)
        std::copy_n(noise.begin() + size_t(c) * stride, frame, out.begin() + size_t(c) * frame);
    return out;
}

std::vector<float> audio_rows(const std::vector<float> &latent, int audio_t) {
    if (int(latent.size()) != 2 * audio_t * kAudioChannels) fail("audio latent size mismatch");
    std::vector<float> out(size_t(2 * audio_t) * kAudioChannels);
    for (int c = 0; c < 2; ++c)
        for (int t = 0; t < audio_t; ++t)
            for (int ch = 0; ch < kAudioChannels; ++ch)
                out[size_t(c * audio_t + t) * kAudioChannels + ch] =
                    latent[(size_t(ch) * 2 + c) * audio_t + t];
    return out;
}

std::vector<float> audio_latent_from_rows(const std::vector<float> &rows, int audio_t) {
    if (int(rows.size()) != 2 * audio_t * kAudioChannels) fail("audio row size mismatch");
    std::vector<float> out(size_t(audio_t) * 2 * kAudioChannels);
    for (int c = 0; c < 2; ++c)
        for (int t = 0; t < audio_t; ++t)
            for (int ch = 0; ch < kAudioChannels; ++ch)
                out[(size_t(ch) * 2 + c) * audio_t + t] =
                    rows[size_t(c * audio_t + t) * kAudioChannels + ch];
    return out;
}

std::vector<uint16_t> linear_bf16(const std::vector<float> &rows, int k, const std::vector<float> &w,
                                  const std::vector<float> &b, int n) {
    if (int(w.size()) != n * k || int(b.size()) != n) fail("linear weight shape mismatch");
    if (k && int(rows.size()) % k) fail("linear input row mismatch");
    const int count = k ? int(rows.size()) / k : 0;
    std::vector<uint16_t> out(size_t(count) * n);
    // rows are independent: split them over the cores (same summation order, so the result does not change)
    parallel_for(size_t(count), [&](size_t r0, size_t r1) {
        for (size_t r = r0; r < r1; ++r)
            for (int j = 0; j < n; ++j) {
                const float *x = rows.data() + r * k;
                const float *wj = w.data() + size_t(j) * k;
                float acc = 0;
                for (int i = 0; i < k; ++i) acc += x[i] * wj[i];
                out[r * n + j] = f32_to_bf16(acc + b[j]);
            }
    });
    return out;
}

std::vector<float> euler_update(const std::vector<float> &state, const std::vector<float> &velocity,
                                float sigma_cur, float sigma_next) {
    if (state.size() != velocity.size()) fail("Euler state/velocity size mismatch");
    std::vector<float> out(state.size());
    const float ratio = sigma_cur == 0 ? 0 : sigma_next / sigma_cur;
    for (size_t i = 0; i < state.size(); ++i) {
        const float denoised = state[i] + sigma_cur * velocity[i];
        out[i] = sigma_cur == 0 ? denoised : ratio * state[i] + (1.0f - ratio) * denoised;
    }
    return out;
}

std::array<int, 2> canonical_pyramid_latent_hw(int latent_h, int latent_w) {
    if (latent_h <= 0 || latent_w <= 0) fail("pyramid noise: latent dimensions must be positive");
    const std::string aspect = nearest_video_aspect(latent_w * 16, latent_h * 16);
    int aw = 0, ah = 0;
    parse_aspect_ratio(aspect, aw, ah);
    const auto canvas = video_canvas(768, aw, ah);
    const int canon_h = canvas[1] / 16;
    const int canon_w = canvas[0] / 16;
    if (latent_h >= canon_h && latent_w >= canon_w) return {latent_h, latent_w};
    return {canon_h, canon_w};
}

std::vector<float> area_pool_variance_preserving(const std::vector<float> &src, int channels, int t,
                                                 int src_h, int src_w, int dst_h, int dst_w) {
    if (channels <= 0 || t <= 0 || src_h <= 0 || src_w <= 0 || dst_h <= 0 || dst_w <= 0)
        fail("area_pool_variance_preserving: dimensions must be positive");
    if (src.size() != size_t(channels) * t * src_h * src_w)
        fail("area_pool_variance_preserving: input size mismatch");
    if (src_h == dst_h && src_w == dst_w) return src;

    // Separable 1D exact area-overlap kernels normalized to unit L2 norm so i.i.d. N(0,1)
    // inputs map to exact N(0,1) marginals at every destination cell (reducing identically
    // to area_mean * sqrt(area_ratio) for integer scale factors without variance shrinkage
    // on fractional ratios like 48->30, 48->22, 84->54, 84->40, 84->26).
    struct Tap1D {
        int start = 0;
        std::vector<double> weights;
    };
    auto build_taps = [](int s, int d) {
        std::vector<Tap1D> taps(static_cast<size_t>(d));
        const double scale = double(s) / double(d);
        for (int i = 0; i < d; ++i) {
            const double lo = double(i) * scale;
            const double hi = double(i + 1) * scale;
            const int j0 = std::max(0, int(std::floor(lo)));
            const int j1 = std::min(s, int(std::ceil(hi)));
            Tap1D tap;
            tap.start = j0;
            double norm2 = 0.0;
            for (int j = j0; j < j1; ++j) {
                const double ov = std::max(0.0, std::min(hi, double(j + 1)) - std::max(lo, double(j)));
                tap.weights.push_back(ov);
                norm2 += ov * ov;
            }
            const double inv_norm = norm2 > 0.0 ? 1.0 / std::sqrt(norm2) : 0.0;
            for (double &w : tap.weights) w *= inv_norm;
            taps[size_t(i)] = std::move(tap);
        }
        return taps;
    };

    const auto ytaps = build_taps(src_h, dst_h);
    const auto xtaps = build_taps(src_w, dst_w);
    const size_t planes = size_t(channels) * t;
    const size_t src_plane = size_t(src_h) * src_w;
    const size_t dst_plane = size_t(dst_h) * dst_w;
    std::vector<float> out(planes * dst_plane);
    std::vector<double> tmp(size_t(src_h) * dst_w);

    for (size_t p = 0; p < planes; ++p) {
        const float *sp = src.data() + p * src_plane;
        float *dp = out.data() + p * dst_plane;
        for (int sy = 0; sy < src_h; ++sy) {
            const float *srow = sp + size_t(sy) * src_w;
            double *trow = tmp.data() + size_t(sy) * dst_w;
            for (int dx = 0; dx < dst_w; ++dx) {
                const auto &tx = xtaps[size_t(dx)];
                double acc = 0.0;
                for (size_t k = 0; k < tx.weights.size(); ++k)
                    acc += tx.weights[k] * double(srow[tx.start + int(k)]);
                trow[dx] = acc;
            }
        }
        for (int dy = 0; dy < dst_h; ++dy) {
            const auto &ty = ytaps[size_t(dy)];
            float *drow = dp + size_t(dy) * dst_w;
            for (int dx = 0; dx < dst_w; ++dx) {
                double acc = 0.0;
                for (size_t k = 0; k < ty.weights.size(); ++k)
                    acc += ty.weights[k] * tmp[size_t(ty.start + int(k)) * dst_w + dx];
                drow[dx] = float(acc);
            }
        }
    }
    return out;
}

std::vector<float> pyramid_video_noise(uint64_t seed, int latent_t, int latent_h, int latent_w,
                                       int canon_h, int canon_w) {
    if (latent_t <= 0 || latent_h <= 0 || latent_w <= 0)
        fail("pyramid_video_noise: latent dimensions must be positive");
    if (canon_h <= 0 || canon_w <= 0) {
        const auto hw = canonical_pyramid_latent_hw(latent_h, latent_w);
        canon_h = hw[0];
        canon_w = hw[1];
    }
    TorchGenerator gen(seed);
    auto raw = gen.randn(size_t(kLatentChannels) * latent_t * canon_h * canon_w);
    if (canon_h == latent_h && canon_w == latent_w) return raw;
    return area_pool_variance_preserving(raw, kLatentChannels, latent_t, canon_h, canon_w, latent_h, latent_w);
}

std::vector<float> denormalize_video_latent(const std::vector<float> &latent, int t, int h, int w) {
    const size_t plane = size_t(t) * h * w;
    if (latent.size() != size_t(kLatentChannels) * plane) fail("video latent denormalise shape mismatch");
    std::vector<float> out(latent.size());
    for (int c = 0; c < kLatentChannels; ++c)
        for (size_t i = 0; i < plane; ++i)
            out[size_t(c) * plane + i] = latent[size_t(c) * plane + i] * kSolStd[c] + kSolMean[c];
    return out;
}

std::vector<float> denormalize_audio_latent(const std::vector<float> &latent, int audio_t) {
    if (latent.size() != size_t(kAudioChannels) * 2 * audio_t) fail("audio latent denormalise shape mismatch");
    std::vector<float> out(latent.size());
    for (int c = 0; c < kAudioChannels; ++c)
        for (int stereo = 0; stereo < 2; ++stereo)
            for (int t = 0; t < audio_t; ++t) {
                const size_t i = (size_t(c) * 2 + stereo) * audio_t + t;
                out[i] = latent[i] * kAudioStd[c] + kAudioMean[c];
            }
    return out;
}

std::vector<float> condition_noise_aug(const std::vector<float> &clean, const std::vector<float> &noise,
                                       double timestep) {
    if (clean.size() != noise.size()) fail("condition noise augmentation size mismatch");
    if (!(timestep >= 0.0 && timestep <= 1.0)) fail("condition noise timestep must be in [0,1]");
    // The upstream expression is `t * clean + (1.0 - t) * noise` with Python
    // double literals; each scalar is then rounded to float32 independently.
    const float keep = float(timestep), add = float(1.0 - timestep);
    std::vector<float> out(clean.size());
    for (size_t i = 0; i < clean.size(); ++i)
        out[i] = keep * clean[i] + add * noise[i];
    return out;
}

std::vector<float> lerp_timestep_table(const std::vector<float> &table, const float *timesteps, int count) {
    if (table.size() % 8 || table.size() < 16) fail("AdaLN timestep table must be [N,8]");
    const int n = int(table.size() / 8);
    std::vector<float> out(size_t(3) * 8);
    for (int q = 0; q < 3; ++q) {
        const float t = count ? timesteps[std::min(q, count - 1)] : 0.0f;
        const float pos = std::clamp(t, 0.0f, 1.0f) * (n - 1);
        const int i0 = std::min(int(std::floor(pos)), n - 2);
        const float frac = pos - i0;
        for (int j = 0; j < 8; ++j)
            out[size_t(q) * 8 + j] = table[size_t(i0) * 8 + j] +
                                    frac * (table[size_t(i0 + 1) * 8 + j] - table[size_t(i0) * 8 + j]);
    }
    return out;
}

std::vector<float> lerp_single_timestep(const std::vector<float> &table, float timestep) {
    if (table.size() % 8 || table.size() < 16) fail("AdaLN timestep table must be [N,8]");
    const int n = int(table.size() / 8);
    const float pos = std::clamp(timestep, 0.0f, 1.0f) * (n - 1);
    const int i0 = std::min(int(std::floor(pos)), n - 2);
    const float frac = pos - i0;
    std::vector<float> out(8);
    for (int j = 0; j < 8; ++j)
        out[size_t(j)] =
            table[size_t(i0) * 8 + j] + frac * (table[size_t(i0 + 1) * 8 + j] - table[size_t(i0) * 8 + j]);
    return out;
}

std::vector<uint16_t> block_adaln(const std::vector<uint16_t> &adaln_w, const std::vector<uint16_t> &adaln_b,
                                  const std::vector<float> &t_emb, int blocks, int slots) {
    const size_t rows = size_t(blocks) * slots * 6 * kHidden;
    if (adaln_w.size() != rows * 8 || adaln_b.size() != rows || t_emb.size() != 24)
        fail("block AdaLN parameter shape mismatch");
    std::vector<uint16_t> out(3 * rows);  // three timestep slots, each blocks*slots*6 rows
    std::vector<float> w(adaln_w.size()), b(adaln_b.size());
    for (size_t i = 0; i < w.size(); ++i) w[i] = bf16_to_f32(adaln_w[i]);
    for (size_t i = 0; i < b.size(); ++i) b[i] = bf16_to_f32(adaln_b[i]);
    for (int q = 0; q < 3; ++q)
        for (size_t r = 0; r < rows; ++r) {
            float acc = b[r];
            for (int j = 0; j < 8; ++j) acc += t_emb[size_t(q) * 8 + j] * w[r * 8 + j];
            out[size_t(q) * rows + r] = f32_to_bf16(acc);
        }
    return out;
}

void patch_block_adaln_slot_tag(std::vector<uint16_t> &params, const std::vector<uint16_t> &adaln_w,
                                const std::vector<uint16_t> &adaln_b, const std::vector<float> &t_emb_8,
                                int slot_q, int tag) {
    const size_t rows = size_t(18) * kHidden;
    if (params.size() != size_t(6) * 9 * kHidden || adaln_w.size() != rows * 8 || adaln_b.size() != rows ||
        t_emb_8.size() != 8)
        fail("patch_block_adaln_slot_tag shape mismatch");
    if (slot_q < 0 || slot_q >= 3 || tag < 0 || tag >= 3) fail("patch_block_adaln_slot_tag index out of range");
    for (int pp = 0; pp < 6; ++pp) {
        const size_t src_base = (size_t(tag) * 6 + size_t(pp)) * kHidden;
        const size_t dst_base = (size_t(pp) * 9 + size_t(slot_q) * 3 + size_t(tag)) * kHidden;
        for (int i = 0; i < kHidden; ++i) {
            const size_t r = src_base + size_t(i);
            float acc = bf16_to_f32(adaln_b[r]);
            for (int j = 0; j < 8; ++j) acc += t_emb_8[size_t(j)] * bf16_to_f32(adaln_w[r * 8 + size_t(j)]);
            params[dst_base + size_t(i)] = f32_to_bf16(acc);
        }
    }
}

std::vector<uint16_t> final_adaln(const std::vector<uint16_t> &adaln_w, const std::vector<uint16_t> &adaln_b,
                                  const std::vector<float> &t_emb) {
    const size_t rows = size_t(2) * kHidden;
    if (adaln_w.size() != rows * 8 || adaln_b.size() != rows || t_emb.size() != 24)
        fail("final AdaLN parameter shape mismatch");
    // Kernel inputs are shift [3,H] followed by scale [3,H].  The parameter
    // rows themselves are [shift(H), scale(H)].
    std::vector<uint16_t> out(3 * rows);
    for (int q = 0; q < 3; ++q)
        for (int param = 0; param < 2; ++param)
            for (int i = 0; i < kHidden; ++i) {
                const size_t r = size_t(param) * kHidden + i;
                float acc = bf16_to_f32(adaln_b[r]);
                for (int j = 0; j < 8; ++j)
                    acc += t_emb[size_t(q) * 8 + j] * bf16_to_f32(adaln_w[r * 8 + j]);
                out[(size_t(param) * 3 + q) * kHidden + i] = f32_to_bf16(acc);
            }
    return out;
}

namespace {

std::vector<uint16_t> rotary_tables(const std::vector<std::array<double, 3>> &ids, bool sine) {
    std::vector<uint16_t> out(size_t(ids.size()) * 24);
    for (size_t r = 0; r < ids.size(); ++r)
        for (int a = 0; a < 3; ++a)
            for (int i = 0; i < 8; ++i) {
                const double inv = 1.0 / std::pow(100.0, double(i) / 8.0);
                const double angle = 2.0 * kPi * ids[r][a] * inv;
                out[r * 24 + a * 8 + i] = f16_from_f32(float(sine ? std::sin(angle) : std::cos(angle)));
            }
    return out;
}

struct GroupItem {
    std::vector<int32_t> rows, kv;
    int step = 0;
};
struct Group {
    int block = 0, width = 0, kv_width = 0, step = 0;
    std::vector<GroupItem> entries;
};

}  // namespace

SolGeometry build_sol_geometry(int T, int H, int W, int band_rows) {
    if (T <= 0 || H <= 0 || W <= 0 || band_rows <= 0) fail("invalid Sol geometry");
    SolGeometry g;
    g.T = T;
    g.H = H;
    g.W = W;
    g.HW = H * W;
    g.band_rows = band_rows;
    g.nb = ceil_div(T, kSolBlock);
    g.starts.resize(g.nb + 1);
    for (int b = 0; b <= g.nb; ++b) g.starts[b] = std::min(b * kSolBlock, T) * g.HW + b * kSolGlobal;
    g.real_rows.resize(g.nb);
    g.extent.resize(g.nb);
    for (int b = 0; b < g.nb; ++b) {
        g.real_rows[b] = g.starts[b + 1] - g.starts[b];
        g.extent[b] = ceil_div(g.real_rows[b], band_rows) * band_rows;
        g.slot_pad = std::max(g.slot_pad, g.extent[b]);
    }
    for (int e : g.extent) g.pad_rows += e;
    g.ring_rows = kSolRing * g.slot_pad;

    for (int b = 0; b < g.nb; ++b) {
        const int t0 = b * kSolBlock, t1 = std::min(t0 + kSolBlock, T);
        for (int t = t0; t < t1; ++t) {
            const int base = g.starts[b] + (t - t0) * g.HW;
            for (int yx = 0; yx < g.HW; ++yx) {
                g.token_rows.push_back(base + yx);
                g.token_src.push_back(t * g.HW + yx);
            }
        }
    }
    for (int b = 0; b < g.nb; ++b) {
        for (int r = g.starts[b + 1] - kSolGlobal; r < g.starts[b + 1]; ++r) g.global_rows.push_back(r);
        g.frames_per_block.push_back(std::max(0, (std::min((b + 1) * kSolBlock, T) - b * kSolBlock) * 4 - 3));
        g.frames += g.frames_per_block.back();
    }
    auto ring_abs = [&](int b, int row) { return (b % kSolRing) * g.slot_pad + (row - g.starts[b]); };
    for (int b = 0; b < g.nb; ++b)
        for (int r = g.starts[b + 1] - kSolGlobal; r < g.starts[b + 1]; ++r) g.gslot.push_back(ring_abs(b, r));

    for (int shift_index = 0; shift_index < 2; ++shift_index) {
        const int s = shift_index == 0 ? 0 : kSolWindow / 2;
        const int st = shift_index == 0 ? 0 : kSolTimeShift;
        SolShift sh;
        sh.windows_at.resize(g.nb);
        sh.blocks_at.resize(g.nb);
        sh.perm.resize(g.nb);
        for (int b = 0; b < g.nb; ++b) sh.perm[b].assign(g.extent[b], 0);
        sh.global_off.assign(g.nb, 0);

        std::vector<std::array<double, 3>> ids(g.pad_rows, {0, 0, 0});
        for (size_t i = 0; i < g.token_rows.size(); ++i) {
            const int src = g.token_src[i];
            const int t = src / g.HW, yx = src % g.HW, y = yx / W, x = yx % W;
            auto axis = [](int n, int o, int m) { return (double((n + o) % m) + 0.5) / m * 2.0 - 1.0; };
            ids[g.token_rows[i]] = {axis(t, st, kSolBlock), axis(y, s, kSolWindow), axis(x, s, kSolWindow)};
        }
        sh.cos_f16 = rotary_tables(ids, false);
        sh.sin_f16 = rotary_tables(ids, true);

        std::vector<Group> groups;
        std::vector<int> done_at(g.nb, 0);
        auto find_group = [&](int c, int width, int kv, int step) -> Group & {
            for (auto &gr : groups)
                if (gr.block == c && gr.width == width && gr.kv_width == kv && gr.step == step) return gr;
            groups.push_back({c, width, kv, step, {}});
            return groups.back();
        };
        for (auto [t_lo, t_hi] : spans(T, st, kSolBlock)) {
            std::vector<int> blocks = {t_lo / kSolBlock, (t_hi - 1) / kSolBlock};
            std::sort(blocks.begin(), blocks.end());
            blocks.erase(std::unique(blocks.begin(), blocks.end()), blocks.end());
            const int step = blocks.back();
            std::vector<int32_t> kv_glob;
            for (int c : blocks)
                for (int gg = g.starts[c + 1] - kSolGlobal; gg < g.starts[c + 1]; ++gg)
                    kv_glob.push_back(ring_abs(c, gg));
            for (auto [y_lo, y_hi] : spans(H, s, kSolWindow))
                for (auto [x_lo, x_hi] : spans(W, s, kSolWindow)) {
                    std::vector<int32_t> full;
                    std::vector<std::pair<int, std::vector<int32_t>>> parts;
                    for (int c : blocks) {
                        const int tt0 = std::max(t_lo, c * kSolBlock);
                        const int tt1 = std::min({t_hi, (c + 1) * kSolBlock, T});
                        std::vector<int32_t> rows;
                        for (int tt = tt0; tt < tt1; ++tt)
                            for (int y = y_lo; y < y_hi; ++y)
                                for (int x = x_lo; x < x_hi; ++x)
                                    rows.push_back(ring_abs(c, g.starts[c] + (tt - c * kSolBlock) * g.HW +
                                                                   y * W + x));
                        full.insert(full.end(), rows.begin(), rows.end());
                        parts.emplace_back(c, std::move(rows));
                    }
                    std::vector<int32_t> kv = full;
                    kv.insert(kv.end(), kv_glob.begin(), kv_glob.end());
                    for (auto &[c, rows] : parts)
                        find_group(c, int(rows.size()), int(kv.size()), step).entries.push_back(
                            {rows, kv, step});
                }
            for (int c : blocks) done_at[c] = std::max(done_at[c], blocks.back());
        }
        for (int b = 0; b < g.nb; ++b)
            for (int c = 0; c < g.nb; ++c)
                if (done_at[c] == b) sh.blocks_at[b].push_back(c);

        // Python builds groups in insertion order, then stable-sorts by the owner block.
        std::stable_sort(groups.begin(), groups.end(), [](const Group &a, const Group &b) { return a.block < b.block; });
        std::vector<int> off(g.nb, 0);
        for (auto &gr : groups) {
            for (size_t start = 0; start < gr.entries.size(); start += 64) {
                const int nw = int(std::min<size_t>(64, gr.entries.size() - start));
                SolWindowBatch batch;
                batch.n_w = nw;
                batch.width = gr.width;
                batch.kv_width = gr.kv_width;
                batch.out_off = off[gr.block];
                batch.block = gr.block;
                for (int w = 0; w < nw; ++w) {
                    const auto &entry = gr.entries[start + w];
                    batch.q_idx.insert(batch.q_idx.end(), entry.rows.begin(), entry.rows.end());
                    batch.kv_idx.insert(batch.kv_idx.end(), entry.kv.begin(), entry.kv.end());
                }
                off[gr.block] += nw * gr.width;
                for (int w = 0; w < nw; ++w) {
                    const auto &rows = gr.entries[start + w].rows;
                    for (int i = 0; i < gr.width; ++i) {
                        const int slot_row = rows[i] - (gr.block % kSolRing) * g.slot_pad;
                        if (slot_row < 0 || slot_row >= g.extent[gr.block]) fail("Sol scratch row out of range");
                        sh.perm[gr.block][slot_row] = batch.out_off + w * gr.width + i;
                    }
                }
                sh.windows_at[gr.step].push_back(std::move(batch));
            }
        }
        for (int b = 0; b < g.nb; ++b) {
            sh.global_off[b] = off[b];
            off[b] += kSolGlobal;
            for (int i = 0; i < kSolGlobal; ++i) {
                const int slot_row = (g.starts[b + 1] - kSolGlobal + i) - g.starts[b];
                sh.perm[b][slot_row] = sh.global_off[b] + i;
            }
        }
        for (int b = 0; b < g.nb; ++b) {
            std::vector<int32_t> seen(sh.perm[b].begin(), sh.perm[b].begin() + g.real_rows[b]);
            std::sort(seen.begin(), seen.end());
            for (int i = 0; i < g.real_rows[b]; ++i)
                if (seen[i] != i) fail("Sol perm does not cover block rows exactly once");
        }
        g.shifts.push_back(std::move(sh));
    }
    return g;
}

double sol_crossfade_weight(int j, int fade_frames) {
    if (fade_frames <= 0) return 1.0;
    const double t = (double(j) + 0.5) / double(fade_frames);
    return 0.5 * (1.0 - std::cos(kPi * std::clamp(t, 0.0, 1.0)));
}

std::vector<SolTemporalWindow> sol_temporal_window_plan(int total_t, int window_t, int overlap_blocks) {
    if (total_t <= 0) fail("sol_temporal_window_plan: total_t must be positive");
    if (window_t < 12 || window_t % kSolBlock != 2)
        fail("sol_temporal_window_plan: window_t must be >= 12 and == 2 mod 5 (e.g. 22 or 37)");
    if (overlap_blocks < 2) fail("sol_temporal_window_plan: overlap_blocks must be >= 2");
    const int total_frames = decoded_frame_count(total_t);
    if (total_t <= window_t) {
        return {SolTemporalWindow{0, total_t, 0, 0, total_frames, 0}};
    }
    if (total_t % kSolBlock != 2)
        fail("sol_temporal_window_plan: total_t > window_t must satisfy total_t % 5 == 2");
    constexpr int kBlockFrames = 4 * kSolBlock - 3;  // 17 decoded frames per full 5-latent block
    const int total_full_blocks = (total_t - 2) / kSolBlock;
    const int win_full_blocks = (window_t - 2) / kSolBlock;
    if (overlap_blocks >= win_full_blocks)
        fail("sol_temporal_window_plan: overlap_blocks must be smaller than window full blocks");
    const int stride_blocks = win_full_blocks - overlap_blocks;
    const int win_full_frames = win_full_blocks * kBlockFrames;
    const int win_total_frames = decoded_frame_count(window_t);

    std::vector<SolTemporalWindow> plan;
    int prev_end_frame = 0;
    for (int b0 = 0;;) {
        const bool is_last = (b0 + win_full_blocks >= total_full_blocks);
        if (is_last) b0 = total_full_blocks - win_full_blocks;
        SolTemporalWindow w;
        w.lat_start = b0 * kSolBlock;
        w.lat_len = window_t;
        w.frame_start = b0 * kBlockFrames;
        if (plan.empty()) {
            w.keep_local_start = 0;
            w.fade_frames = 0;
        } else {
            // Blend over the final full block (17 frames) of the previous window; all earlier
            // overlapping blocks in this window act as discarded left-context warm-up.
            const int fade_start_abs = prev_end_frame - kBlockFrames;
            w.keep_local_start = fade_start_abs - w.frame_start;
            w.fade_frames = kBlockFrames;
        }
        w.keep_local_end = is_last ? win_total_frames : win_full_frames;
        prev_end_frame = w.frame_start + w.keep_local_end;
        plan.push_back(w);
        if (is_last) break;
        b0 += stride_blocks;
    }
    if (prev_end_frame != total_frames) fail("sol_temporal_window_plan: frame coverage mismatch");
    return plan;
}

int audio_padded_steps(int audio_t) {
    if (audio_t <= 0) fail("audio_t must be positive");
    return ceil_div(audio_t, kAudioMaxLatentSteps) * kAudioMaxLatentSteps;
}

std::vector<AudioChunk> audio_chunk_plan(int audio_t) {
    const int steps = audio_padded_steps(audio_t);
    std::vector<AudioChunk> out;
    auto add = [&](int c0, int c1) {
        AudioChunk c;
        c.c0 = c0;
        c.c1 = c1;
        c.a = std::max(0, c0 - kAudioHalo);
        c.b = std::min(steps, c1 + kAudioHalo);
        out.push_back(c);
    };
    if (steps <= 2 * kAudioMaxLatentSteps) {
        for (int c0 = 0; c0 < steps; c0 += kAudioMaxLatentSteps) add(c0, std::min(steps, c0 + kAudioMaxLatentSteps));
        return out;
    }
    // Longer clips: the decoder kernels exist for a full chunk with a halo on one side. Interior chunks need a
    // halo on both sides, so they keep a narrower centre and their span has that same length.
    const int inner = kAudioMaxLatentSteps - kAudioHalo, last = steps - kAudioMaxLatentSteps;
    add(0, kAudioMaxLatentSteps);
    for (int c0 = kAudioMaxLatentSteps; c0 < last; c0 += inner) {
        const int start = std::min(c0, last - inner);
        add(start, start + inner);
    }
    add(last, steps);
    return out;
}

}  // namespace axd::vhost
