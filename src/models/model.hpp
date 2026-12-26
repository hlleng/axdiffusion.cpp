// Model plugin interface. Each supported model architecture implements ModelPlugin; the runtime, job queue and
// APIs only talk to this interface.
#pragma once

#include <array>
#include <memory>
#include <string>
#include <vector>

#include "npu.hpp"
#include "task.hpp"

namespace axd {

struct ModelOptions {
    std::string lora_dir;  // empty: LoRA disabled
    int lora_cache = 4;    // resident LoRA combinations
    int device = 0;
    // Low-memory serving: weights are not kept resident. Each phase of a request (text encoder, DiT, decoders)
    // loads its weights into one shared arena and drops them again, and the DiT layers are streamed from disk.
    bool low_memory = false;
};

struct SizePreset {
    std::string name;
    int width = 0, height = 0;
    double duration_seconds = 0;
    bool ready = false;
    std::string reason;  // optional diagnostic when ready == false (e.g. DiT sequence cap)
};

struct ModelInfo {
    std::string arch;                       // "minimax-h3-image", ...
    std::string name;                       // id reported by the APIs
    std::vector<Task> tasks;                // what run() accepts
    std::vector<std::array<int, 2>> sizes;  // supported {width, height}
    std::vector<SizePreset> presets;        // named video presets, including not-yet-ready ones
    int max_prompt_tokens = 0;
    int max_references = 0;
    bool lora = false;
    std::vector<int> refine_steps;          // accepted Request::refine_steps values other than 0 (empty: no refine)
    long refine_min_pixels = 0;             // smallest width*height a refine request may ask for
    bool multi_seed = false;                // lockstep multi-seed batching in POST /v1/videos
    bool stop_step = false;                 // early-stop Euler preview in POST /v1/videos
    bool embedding_cache = false;           // host-RAM prompt + keyframe embedding LRU cache
    std::vector<std::string> seed_modes;    // e.g. {"native", "pyramid"}
};

// How much of a prompt the model will read for a given request shape.
struct PromptBudget {
    int tokens = 0;      // tokens in the whole prompt
    int limit = 0;       // tokens the model accepts for this size / these references
    int cut_chars = -1;  // Unicode code points of the prompt that fit; -1 when everything fits
};

class ModelPlugin {
public:
    virtual ~ModelPlugin() = default;
    virtual ModelInfo info() const = 0;
    // Runs one request on the calling thread (which must own the NPU, see Runtime::bind_thread).
    virtual Result run(const Request &req, Progress &progress) = 0;
    // Runs a multi-seed batch in lockstep (default fallback: sequential run() per seed).
    // When `on_item_done` is set, each completed item is moved into it immediately as it finishes
    // and the returned vector is empty; otherwise returns all K results.
    virtual std::vector<Result> run_batch(
        const Request &req, Progress &progress,
        const std::function<void(size_t index, Result &&result)> &on_item_done = {}) {
        const std::vector<uint64_t> seeds = req.seeds.empty() ? std::vector<uint64_t>{req.seed} : req.seeds;
        std::vector<Result> out;
        if (!on_item_done) out.reserve(seeds.size());
        for (size_t i = 0; i < seeds.size(); ++i) {
            if (progress.cancel) throw Cancelled();
            Request one = req;
            one.seed = seeds[i];
            one.seeds.clear();
            Result r = run(one, progress);
            if (on_item_done) on_item_done(i, std::move(r));
            else out.push_back(std::move(r));
        }
        return out;
    }
    // Thread-safe, does not touch the NPU. reference_sizes are {width, height} of the edit references (empty: txt2img).
    virtual PromptBudget prompt_budget(const std::string &prompt, int width, int height,
                                       const std::vector<std::array<int, 2>> &reference_sizes) const = 0;
    virtual std::vector<std::string> loras() const { return {}; }
    virtual double load_seconds() const = 0;
    virtual Runtime &runtime() = 0;
};

// Opens a model directory and instantiates the plugin for its architecture (axdiffusion.json "arch").
std::unique_ptr<ModelPlugin> create_model(const std::string &dir, const ModelOptions &opt);
std::vector<std::string> supported_architectures();

}  // namespace axd
