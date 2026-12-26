// Model-independent request / result types shared by every model plugin, the job queue and all APIs.
#pragma once

#include <atomic>
#include <cstdint>
#include <functional>
#include <map>
#include <stdexcept>
#include <string>
#include <vector>

#include "image_io.hpp"

namespace axd {

enum class Task { txt2img, edit, txt2video, img2video, ref2video };
const char *task_name(Task t);
bool parse_task(const std::string &s, Task &t);

enum class SeedMode { native, pyramid };
const char *seed_mode_name(SeedMode m);
bool parse_seed_mode(const std::string &s, SeedMode &m);

struct LoraSpec {
    std::string name;  // file stem inside the LoRA directory (or a path for local tools)
    float scale = 1.0f;
};

struct Audio {
    int sample_rate = 0, channels = 0;
    std::vector<float> samples;  // interleaved
};

struct Video {
    int width = 0, height = 0;
    float fps = 0;
    std::vector<Image> frames;
    Audio audio;  // optional embedded soundtrack (e.g. reference video audio)
};

enum class RefKind { image, video, audio };

struct RefItem {
    RefKind kind = RefKind::image;
    size_t index = 0;           // index into Request::images / videos / audios
    bool include_audio = true;  // for video: condition on video.audio if non-empty
};

struct Request {
    Task task = Task::txt2img;
    std::string prompt, negative_prompt;
    int width = 1024, height = 1024;
    int frames = 1;      // video only
    float fps = 0;       // video only; 0 = model default
    uint64_t seed = 42;
    int steps = 0;       // 0 = model default
    int stop_step = 0;   // video early-stop Euler preview: 1..steps, 0 = full `steps`
    SeedMode seed_mode = SeedMode::native;
    std::vector<uint64_t> seeds;  // non-empty for lockstep multi-seed batching (1..8)
    float cfg = 0;       // 0 = model default
    std::vector<LoraSpec> loras;
    std::vector<Image> images;  // reference images / keyframes
    // img2video: the frame each image pins, in image order: 0 = first frame, -1 = last frame.
    // Empty means [0] for one image and [0, -1] for two.
    std::vector<int> keyframe_indices;
    std::vector<Video> videos;  // reference videos
    std::vector<Audio> audios;  // reference audio
    // ref2video: optional explicit condition ordering across images/videos/audios.
    // When empty, defaults to images -> videos -> audios.
    std::vector<RefItem> ref_items;
    // Two-pass large image: generate at half the size, upscale, re-noise and run only the last N denoise steps
    // at full size. 0 = off; models list what they accept in ModelInfo::refine_steps.
    int refine_steps = 0;
    // Video low-memory mode: force single-stage Sol VAE preset instead of two-stage LTX refiner when both exist.
    bool single_stage = false;
    // debugging
    int blocks = 0;            // 0 = all transformer blocks
    std::string dump_dir;      // write intermediate tensors here
};

struct Result {
    std::vector<Image> images;
    Video video;
    Audio audio;
    std::map<std::string, double> seconds;  // stage timings
    std::map<std::string, double> metrics;  // tokens, sequence length, ...
    std::vector<int32_t> token_ids;
    bool truncated = false;
};

// Progress reporting and cancellation, shared between the worker running a request and its observers.
struct Progress {
    std::function<void(const std::string &stage, int step, int total)> report;  // may be empty
    std::atomic<bool> cancel{false};
    void operator()(const std::string &stage, int step = 0, int total = 0) const {
        if (report) report(stage, step, total);
    }
};

struct Cancelled : std::runtime_error {
    Cancelled() : std::runtime_error("cancelled") {}
};

}  // namespace axd
