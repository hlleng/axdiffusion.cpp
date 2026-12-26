// Host HTTP API integration test for /health, /v1/videos (single + multi-seed lockstep batch + stop_step +
// seed_mode), /v1/jobs cancellation (by batch_id and child job_id), and text/keyframe cache behavior.
// Runs over real loopback sockets with a fake ModelPlugin and fake_npu.cpp (no AXCL SDK or board required).
#include <atomic>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <mutex>
#include <string>
#include <thread>
#include <vector>

#include "api.hpp"
#include "cache.hpp"
#include "common.hpp"
#include "httplib.h"
#include "image_io.hpp"
#include "job_queue.hpp"
#include "json.hpp"
#include "media_io.hpp"
#include "model.hpp"
#include "video_host.hpp"

namespace {

int g_failures = 0;
#define CHECK(cond)                                                              \
    do {                                                                         \
        if (!(cond)) {                                                           \
            std::fprintf(stderr, "FAIL %s:%d: %s\n", __FILE__, __LINE__, #cond); \
            ++g_failures;                                                        \
        }                                                                        \
    } while (0)

axd::Image make_solid_image(int w, int h, uint8_t r, uint8_t g, uint8_t b) {
    axd::Image img;
    img.width = w;
    img.height = h;
    img.rgb.resize(size_t(w) * h * 3);
    for (size_t i = 0; i < size_t(w) * h; ++i) {
        img.rgb[i * 3 + 0] = r;
        img.rgb[i * 3 + 1] = g;
        img.rgb[i * 3 + 2] = b;
    }
    return img;
}

class FakeVideoModel : public axd::ModelPlugin {
public:
    FakeVideoModel() : rt_(0) {}

    axd::ModelInfo info() const override {
        axd::ModelInfo i;
        i.arch = "minimax-h3-video";
        i.name = "minimax-h3-video-test";
        i.tasks = {axd::Task::txt2video, axd::Task::img2video, axd::Task::ref2video};
        i.sizes = {{640, 352}, {864, 480}, {768, 768}, {1024, 768}, {1344, 768}};
        i.presets = {
            {"360p/16:9/3s", 640, 352, 3.0, true},
            {"480p/16:9/3s", 864, 480, 3.0, true},
            {"480p/16:9/6s", 864, 480, 6.0, true},
            {"480p/16:9/8s", 864, 480, 8.0, true},
            {"480p/16:9/10s", 864, 480, 10.0, true},
            {"768p/1:1/10s", 768, 768, 10.0, true},
            {"768p/4:3/8s", 1024, 768, 8.0, true},
            {"768p/16:9/3s", 1344, 768, 3.0, true},
            {"768p/16:9/6s", 1344, 768, 6.0, true},
            {"768p/16:9/8s", 1344, 768, 8.0, false,
             "768p/16:9/8s (1344x768, 192 frames, T=57) requires ~60120 DiT sequence rows (1-keyframe I2V), "
             "exceeding active --memory low FP8 stream DiT limit (51200 rows); use a smaller canvas or shorter duration"},
        };
        i.max_prompt_tokens = 256;
        i.max_references = 3;
        i.lora = true;
        i.multi_seed = true;
        i.stop_step = true;
        i.embedding_cache = true;
        i.seed_modes = {"native", "pyramid"};
        return i;
    }

    axd::PromptBudget prompt_budget(const std::string &prompt, int, int,
                                    const std::vector<std::array<int, 2>> &) const override {
        return {int(prompt.size()), 256, -1};
    }

    double load_seconds() const override { return 0.5; }
    axd::Runtime &runtime() override { return rt_; }

    axd::Result run(const axd::Request &req, axd::Progress &progress) override {
        ++single_calls;
        {
            std::lock_guard<std::mutex> lk(mu);
            last_req_images = req.images.size();
            last_req_videos = req.videos.size();
            last_req_audios = req.audios.size();
            last_req_ref_items = req.ref_items;
            last_req_video_frames = req.videos.empty() ? 0 : req.videos[0].frames.size();
            last_req_video_audio_samples = req.videos.empty() ? 0 : req.videos[0].audio.samples.size();
            last_req_audio_sr = req.audios.empty() ? 0 : req.audios[0].sample_rate;
            last_req_audio_ch = req.audios.empty() ? 0 : req.audios[0].channels;
        }
        axd::Result out;
        execute_lockstep(req, {req.seed}, progress, [&](size_t, axd::Result &&r) { out = std::move(r); });
        return out;
    }

    std::vector<axd::Result> run_batch(
        const axd::Request &req, axd::Progress &progress,
        const std::function<void(size_t index, axd::Result &&result)> &on_item_done = {}) override {
        ++batch_calls;
        const std::vector<uint64_t> seeds = req.seeds.empty() ? std::vector<uint64_t>{req.seed} : req.seeds;
        {
            std::lock_guard<std::mutex> lk(mu);
            last_batch_seeds = seeds;
            last_stop_step = req.stop_step;
            last_seed_mode = req.seed_mode;
        }
        std::vector<axd::Result> out;
        if (!on_item_done) out.resize(seeds.size());
        execute_lockstep(req, seeds, progress, [&](size_t idx, axd::Result &&r) {
            if (on_item_done) on_item_done(idx, std::move(r));
            else out[idx] = std::move(r);
        });
        return out;
    }

    std::atomic<int> single_calls{0};
    std::atomic<int> batch_calls{0};
    std::atomic<int> text_encode_calls{0};
    std::atomic<int> keyframe_encode_calls{0};
    std::atomic<int> delay_ms_per_step{0};
    std::mutex mu;
    std::vector<uint64_t> last_batch_seeds;
    int last_stop_step = -1;
    axd::SeedMode last_seed_mode = axd::SeedMode::native;
    size_t last_req_images = 0, last_req_videos = 0, last_req_audios = 0;
    size_t last_req_video_frames = 0, last_req_video_audio_samples = 0;
    int last_req_audio_sr = 0, last_req_audio_ch = 0;
    std::vector<axd::RefItem> last_req_ref_items;

private:
    void execute_lockstep(const axd::Request &req, const std::vector<uint64_t> &seeds, axd::Progress &progress,
                          const std::function<void(size_t, axd::Result &&)> &emit) {
        const int steps = req.steps ? req.steps : 4;
        const int eff_steps = (req.stop_step > 0 && req.stop_step < steps) ? req.stop_step : steps;

        // Exercise real Sha256 + LruCache keys for text and keyframe embeddings
        std::vector<const axd::Image *> imgs;
        for (const auto &img : req.images) imgs.push_back(&img);
        std::vector<int32_t> fake_ids(req.prompt.begin(), req.prompt.end());
        std::vector<int32_t> fake_tags(fake_ids.size(), 1), fake_mm(fake_ids.size(), 0);
        const auto tkey =
            axd::video_text_cache_key(req.task, req.width, req.height, req.prompt, fake_ids, fake_tags, fake_mm, imgs);
        auto tentry = text_cache_.get(tkey);
        if (!tentry) {
            ++text_encode_calls;
            tentry = text_cache_.put(tkey, std::string("emb:" + req.prompt));
        }

        std::vector<uint8_t> kf_stamps;
        for (const auto &img : req.images) {
            const auto kkey = axd::video_keyframe_cache_key(req.task, req.width, req.height, img);
            auto kentry = kf_cache_.get(kkey);
            if (!kentry) {
                ++keyframe_encode_calls;
                uint8_t stamp = img.rgb.empty() ? 0 : img.rgb[0];
                kentry = kf_cache_.put(kkey, stamp);
            }
            kf_stamps.push_back(*kentry);
        }

        progress("denoise", 0, eff_steps);
        for (int s = 0; s < eff_steps; ++s) {
            const int delay = delay_ms_per_step.load();
            for (int ms = 0; ms < delay; ms += 10) {
                if (progress.cancel) throw axd::Cancelled();
                std::this_thread::sleep_for(std::chrono::milliseconds(10));
            }
            if (progress.cancel) throw axd::Cancelled();
            progress("denoise", s + 1, eff_steps);
        }

        for (size_t k = 0; k < seeds.size(); ++k) {
            if (progress.cancel) throw axd::Cancelled();
            axd::Result r;
            r.video.width = 16;
            r.video.height = 16;
            r.video.fps = 24.0f;
            const uint8_t red = uint8_t(seeds[k] & 0xFFu);
            const uint8_t green = uint8_t((eff_steps * 40 + (req.seed_mode == axd::SeedMode::pyramid ? 10 : 0)) & 0xFFu);
            const uint8_t blue = kf_stamps.empty() ? uint8_t(tentry->size() & 0xFFu) : kf_stamps[0];
            r.video.frames.push_back(make_solid_image(16, 16, red, green, blue));
            r.video.frames.push_back(make_solid_image(16, 16, uint8_t(red ^ 0x55u), green, blue));
            r.audio.sample_rate = 16000;
            r.audio.channels = 2;
            r.audio.samples.assign(320, 0.0f);
            r.metrics["steps"] = steps;
            r.metrics["executed_steps"] = eff_steps;
            emit(k, std::move(r));
        }
        progress("done", 1, 1);
    }

    axd::Runtime rt_;
    axd::LruCache<axd::Sha256Digest, std::string> text_cache_{8};
    axd::LruCache<axd::Sha256Digest, uint8_t> kf_cache_{16};
};

nlohmann::json wait_video_terminal(httplib::Client &cli, const std::string &id, int timeout_ms = 5000) {
    const auto deadline = std::chrono::steady_clock::now() + std::chrono::milliseconds(timeout_ms);
    while (std::chrono::steady_clock::now() < deadline) {
        auto res = cli.Get(("/v1/videos/" + id).c_str());
        if (res && res->status == 200) {
            auto j = nlohmann::json::parse(res->body);
            const std::string st = j.value("status", "");
            if (st == "completed" || st == "failed" || st == "cancelled") return j;
        }
        std::this_thread::sleep_for(std::chrono::milliseconds(15));
    }
    return nlohmann::json::object();
}

}  // namespace

int main() {
    axd::g_verbose = false;
    const auto out_dir = std::filesystem::temp_directory_path() / "axd_server_api_test_out";
    std::filesystem::remove_all(out_dir);
    std::filesystem::create_directories(out_dir);

    FakeVideoModel model;
    axd::JobQueue queue(model);
    axd::ServerContext ctx{model, queue, out_dir.string(), "minimax-h3-video-test", ""};

    httplib::Server srv;
    axd::register_web(srv, ctx);
    axd::register_jobs(srv, ctx);
    axd::register_videos(srv, ctx);

    const int port = srv.bind_to_any_port("127.0.0.1");
    CHECK(port > 0);
    std::thread server_thread([&] { srv.listen_after_bind(); });
    std::this_thread::sleep_for(std::chrono::milliseconds(50));

    httplib::Client cli("127.0.0.1", port);
    cli.set_read_timeout(10, 0);

    // 1. GET /health capability advertisement
    {
        auto r = cli.Get("/health");
        CHECK(r && r->status == 200);
        auto j = nlohmann::json::parse(r->body);
        CHECK(j.value("status", "") == "ok");
        CHECK(j.value("multi_seed", false) == true);
        CHECK(j.value("stop_step", false) == true);
        CHECK(j.value("embedding_cache", false) == true);
        CHECK(j.contains("seed_modes") && j["seed_modes"] == nlohmann::json::array({"native", "pyramid"}));
        // Long-shot presets: ready ones advertised, DiT-capped non-ready preset omitted
        bool has_480_10s = false, has_768_6s = false, has_768_43_8s = false, has_768_11_10s = false,
             has_768_169_8s = false;
        for (const auto &p : j["presets"]) {
            const std::string nm = p.value("name", "");
            if (nm == "480p/16:9/10s") has_480_10s = true;
            if (nm == "768p/16:9/6s") has_768_6s = true;
            if (nm == "768p/4:3/8s") has_768_43_8s = true;
            if (nm == "768p/1:1/10s") has_768_11_10s = true;
            if (nm == "768p/16:9/8s") has_768_169_8s = true;
        }
        CHECK(has_480_10s && has_768_6s && has_768_43_8s && has_768_11_10s && !has_768_169_8s);
    }

    // 2. Legacy single-seed POST /v1/videos remains 100% backwards-compatible
    {
        nlohmann::json body = {
            {"task", "txt2video"},
            {"prompt", "a glowing neon street"},
            {"target", {{"short_edge", 360}, {"aspect_ratio", "16:9"}, {"duration_seconds", 3}}},
            {"steps", 4},
            {"seed", 42},
        };
        auto r = cli.Post("/v1/videos", body.dump(), "application/json");
        CHECK(r && r->status == 202);
        auto j = nlohmann::json::parse(r->body);
        CHECK(j.value("object", "") == "video");
        CHECK(!j.contains("batch_id"));
        CHECK(!j.contains("data"));
        CHECK(j.value("seed", 0) == 42);
        const std::string jid = j.at("id").get<std::string>();
        auto done = wait_video_terminal(cli, jid);
        CHECK(done.value("status", "") == "completed");
        CHECK(done.value("url", "") == "/v1/videos/" + jid + "/content");
        auto content = cli.Get(("/v1/videos/" + jid + "/content").c_str());
        CHECK(content && content->status == 200 && !content->body.empty());
        CHECK(model.single_calls.load() == 1 && model.batch_calls.load() == 0);
    }

    // 3. Multi-seed lockstep batch with seeds + n + stop_step + seed_mode
    {
        nlohmann::json body = {
            {"task", "txt2video"},
            {"prompt", "a glowing neon street"},  // same prompt -> cache hit!
            {"target", {{"short_edge", 360}, {"aspect_ratio", "16:9"}, {"duration_seconds", 3}}},
            {"steps", 4},
            {"stop_step", 2},
            {"seed_mode", "pyramid"},
            {"seeds", {101, 202, 303}},
            {"n", 3},
        };
        auto r = cli.Post("/v1/videos", body.dump(), "application/json");
        CHECK(r && r->status == 202);
        auto j = nlohmann::json::parse(r->body);
        CHECK(j.value("object", "") == "list");
        CHECK(j.contains("batch_id") && !j["batch_id"].get<std::string>().empty());
        CHECK(j.contains("data") && j["data"].is_array() && j["data"].size() == 3);
        const std::string bid = j.at("batch_id").get<std::string>();
        std::vector<std::string> contents;
        const std::vector<uint64_t> want_seeds = {101, 202, 303};
        for (size_t i = 0; i < 3; ++i) {
            const auto &item = j["data"][i];
            CHECK(item.value("batch_id", "") == bid);
            CHECK(item.value("batch_index", -1) == int(i));
            CHECK(item.value("seed", uint64_t(0)) == want_seeds[i]);
            CHECK(item.value("stop_step", 0) == 2);
            CHECK(item.value("seed_mode", "") == "pyramid");
            const std::string cid = item.at("id").get<std::string>();
            auto done = wait_video_terminal(cli, cid);
            CHECK(done.value("status", "") == "completed");
            CHECK(done.value("seed", uint64_t(0)) == want_seeds[i]);
            auto dl = cli.Get(("/v1/videos/" + cid + "/content").c_str());
            CHECK(dl && dl->status == 200 && !dl->body.empty());
            contents.push_back(dl->body);
        }
        // Distinct seeds produce distinct rendered media payloads
        CHECK(contents[0] != contents[1] && contents[1] != contents[2]);
        // Executed via ONE single run_batch call (NOT 3 single calls), and hit text cache!
        CHECK(model.batch_calls.load() == 1);
        CHECK(model.single_calls.load() == 1);
        CHECK(model.text_encode_calls.load() == 1);  // cached from request #2!
        {
            std::lock_guard<std::mutex> lk(model.mu);
            CHECK(model.last_batch_seeds == want_seeds);
            CHECK(model.last_stop_step == 2);
            CHECK(model.last_seed_mode == axd::SeedMode::pyramid);
        }
    }

    // 4. Multi-seed with seeds ONLY (without n) AND with n ONLY (without seeds)
    {
        nlohmann::json b1 = {
            {"task", "txt2video"},
            {"prompt", "rain on window"},
            {"target", {{"short_edge", 768}, {"aspect_ratio", "16:9"}, {"duration_seconds", 3}}},
            {"seeds", {501, 502}},
        };
        auto r1 = cli.Post("/v1/videos", b1.dump(), "application/json");
        CHECK(r1 && r1->status == 202);
        auto j1 = nlohmann::json::parse(r1->body);
        CHECK(j1["data"].size() == 2);
        for (const auto &it : j1["data"])
            CHECK(wait_video_terminal(cli, it.at("id").get<std::string>()).value("status", "") == "completed");

        nlohmann::json b2 = {
            {"task", "txt2video"},
            {"prompt", "rain on window"},
            {"target", {{"short_edge", 768}, {"aspect_ratio", "16:9"}, {"duration_seconds", 3}}},
            {"seed", 700},
            {"n", 3},
        };
        auto r2 = cli.Post("/v1/videos", b2.dump(), "application/json");
        CHECK(r2 && r2->status == 202);
        auto j2 = nlohmann::json::parse(r2->body);
        CHECK(j2["data"].size() == 3);
        CHECK(j2["data"][0].value("seed", 0) == 700);
        CHECK(j2["data"][1].value("seed", 0) == 701);
        CHECK(j2["data"][2].value("seed", 0) == 702);
        for (const auto &it : j2["data"])
            CHECK(wait_video_terminal(cli, it.at("id").get<std::string>()).value("status", "") == "completed");
        // Same prompt+size hit text cache (total text_encode_calls: 1 for neon + 1 for rain = 2)
        CHECK(model.text_encode_calls.load() == 2);
    }

    // 5. Image keyframe cache hit & zero corruption across two distinct keyframe PNGs
    {
        const auto png_red = axd::encode_png(make_solid_image(32, 32, 200, 10, 10).rgb, 32, 32);
        const auto png_blue = axd::encode_png(make_solid_image(32, 32, 10, 10, 200).rgb, 32, 32);
        const std::string uri_red = "data:image/png;base64," + axd::base64_encode(png_red);
        const std::string uri_blue = "data:image/png;base64," + axd::base64_encode(png_blue);

        auto send_i2v = [&](const std::string &uri, uint64_t seed) {
            nlohmann::json b = {
                {"task", "img2video"},
                {"prompt", "camera slowly zooms in"},
                {"conditions", {{{"type", "image"}, {"role", "keyframe"}, {"frame_index", 0}, {"uri", uri}}}},
                {"target", {{"short_edge", 360}, {"aspect_ratio", "16:9"}, {"duration_seconds", 3}}},
                {"seed", seed},
            };
            auto r = cli.Post("/v1/videos", b.dump(), "application/json");
            CHECK(r && r->status == 202);
            const std::string id = nlohmann::json::parse(r->body).at("id").get<std::string>();
            CHECK(wait_video_terminal(cli, id).value("status", "") == "completed");
            auto dl = cli.Get(("/v1/videos/" + id + "/content").c_str());
            CHECK(dl && dl->status == 200);
            return dl->body;
        };
        const int kf_before = model.keyframe_encode_calls.load();
        const std::string vid_red1 = send_i2v(uri_red, 55);
        CHECK(model.keyframe_encode_calls.load() == kf_before + 1);
        const std::string vid_red2 = send_i2v(uri_red, 55);  // cache hit!
        CHECK(model.keyframe_encode_calls.load() == kf_before + 1);
        CHECK(vid_red1 == vid_red2);
        const std::string vid_blue = send_i2v(uri_blue, 55);  // distinct image -> cache miss & distinct output!
        CHECK(model.keyframe_encode_calls.load() == kf_before + 2);
        CHECK(vid_blue != vid_red1);
    }

    // 6. Strict validation errors (all must return HTTP 400)
    {
        auto expect_400 = [&](nlohmann::json extra) {
            nlohmann::json b = {
                {"task", "txt2video"},
                {"prompt", "validation test"},
                {"target", {{"short_edge", 360}, {"aspect_ratio", "16:9"}, {"duration_seconds", 3}}},
                {"steps", 4},
            };
            for (auto &kv : extra.items()) b[kv.key()] = kv.value();
            auto r = cli.Post("/v1/videos", b.dump(), "application/json");
            CHECK(r && r->status == 400);
        };
        expect_400({{"stop_step", 5}});
        expect_400({{"stop_step", -1}});
        expect_400({{"seed_mode", "bogus"}});
        expect_400({{"seeds", nlohmann::json::array()}});
        expect_400({{"seeds", {1, 2, 3, 4, 5, 6, 7, 8, 9}}});
        expect_400({{"seeds", {1, 2}}, {"n", 3}});
        expect_400({{"seeds", {-1}}});
        expect_400({{"n", 0}});
        expect_400({{"n", 9}});
        // Unsupported duration (7s) must return 400 mentioning 3, 5, 6, 8, 10 or 15
        {
            nlohmann::json b = {
                {"task", "txt2video"},
                {"prompt", "bad duration"},
                {"target", {{"short_edge", 480}, {"aspect_ratio", "16:9"}, {"duration_seconds", 7}}},
            };
            auto r = cli.Post("/v1/videos", b.dump(), "application/json");
            CHECK(r && r->status == 400);
            CHECK(r->body.find("3, 5, 6, 8, 10 or 15") != std::string::npos);
        }
        // Known DiT-capped preset (768p 16:9 8s) must return 400 with exact DiT limit explanation
        {
            nlohmann::json b = {
                {"task", "txt2video"},
                {"prompt", "too long for 51200"},
                {"target", {{"short_edge", 768}, {"aspect_ratio", "16:9"}, {"duration_seconds", 8}}},
            };
            auto r = cli.Post("/v1/videos", b.dump(), "application/json");
            CHECK(r && r->status == 400);
            CHECK(r->body.find("51200") != std::string::npos);
        }
    }

    // 6b. Native Sol VAE long-shot POST /v1/videos (6s/8s/10s single & batch)
    {
        auto submit_and_check = [&](int se, const std::string &ar, double dur, double want_sec) {
            nlohmann::json b = {
                {"task", "txt2video"},
                {"prompt", "ferry crossing at dusk"},
                {"target", {{"short_edge", se}, {"aspect_ratio", ar}, {"duration_seconds", dur}}},
                {"seed", 19},
            };
            auto r = cli.Post("/v1/videos", b.dump(), "application/json");
            CHECK(r && r->status == 202);
            auto j = nlohmann::json::parse(r->body);
            CHECK(std::abs(j.value("seconds", 0.0) - want_sec) < 0.02);
            const std::string id = j.at("id").get<std::string>();
            auto done = wait_video_terminal(cli, id);
            CHECK(done.value("status", "") == "completed");
        };
        submit_and_check(480, "16:9", 10.0, 10.13);
        submit_and_check(768, "16:9", 6.0, 6.58);
        submit_and_check(768, "4:3", 8.0, 8.0);

        // Combine 10s + multi-seed + stop_step + pyramid
        nlohmann::json batch_long = {
            {"task", "txt2video"},
            {"prompt", "square long shot batch"},
            {"target", {{"short_edge", 768}, {"aspect_ratio", "1:1"}, {"duration_seconds", 10}}},
            {"seeds", {11, 22}},
            {"stop_step", 2},
            {"seed_mode", "pyramid"},
        };
        auto rb = cli.Post("/v1/videos", batch_long.dump(), "application/json");
        CHECK(rb && rb->status == 202);
        auto jb = nlohmann::json::parse(rb->body);
        CHECK(jb["data"].size() == 2);
        for (const auto &it : jb["data"])
            CHECK(wait_video_terminal(cli, it.at("id").get<std::string>()).value("status", "") == "completed");
    }

    // 7. Batch cancellation via DELETE /v1/jobs/{batch_id} AND via DELETE /v1/jobs/{child_id}
    {
        model.delay_ms_per_step = 400;
        nlohmann::json b = {
            {"task", "txt2video"},
            {"prompt", "slow batch cancel by batch_id"},
            {"target", {{"short_edge", 360}, {"aspect_ratio", "16:9"}, {"duration_seconds", 3}}},
            {"seeds", {1, 2, 3}},
        };
        auto r1 = cli.Post("/v1/videos", b.dump(), "application/json");
        CHECK(r1 && r1->status == 202);
        auto j1 = nlohmann::json::parse(r1->body);
        const std::string bid1 = j1.at("batch_id").get<std::string>();

        // Submit a second queued batch behind it, cancel it while still queued via child_id!
        b["prompt"] = "queued batch cancel by child_id";
        auto r2 = cli.Post("/v1/videos", b.dump(), "application/json");
        CHECK(r2 && r2->status == 202);
        auto j2 = nlohmann::json::parse(r2->body);
        const std::string queued_child1 = j2["data"][1].at("id").get<std::string>();

        auto del_queued = cli.Delete(("/v1/jobs/" + queued_child1).c_str());
        CHECK(del_queued && del_queued->status == 200);
        for (const auto &it : j2["data"]) {
            auto st = wait_video_terminal(cli, it.at("id").get<std::string>());
            CHECK(st.value("status", "") == "cancelled");
        }

        // Now cancel the running batch via batch_id!
        auto del_run = cli.Delete(("/v1/jobs/" + bid1).c_str());
        CHECK(del_run && del_run->status == 200);
        for (const auto &it : j1["data"]) {
            auto st = wait_video_terminal(cli, it.at("id").get<std::string>());
            CHECK(st.value("status", "") == "cancelled");
        }

        // Finally cancel a running batch via one of its child IDs!
        b["prompt"] = "running batch cancel by child_id";
        auto r3 = cli.Post("/v1/videos", b.dump(), "application/json");
        CHECK(r3 && r3->status == 202);
        auto j3 = nlohmann::json::parse(r3->body);
        std::this_thread::sleep_for(std::chrono::milliseconds(50));
        auto del_run_child = cli.Delete(("/v1/jobs/" + j3["data"][2].at("id").get<std::string>()).c_str());
        CHECK(del_run_child && del_run_child->status == 200);
        for (const auto &it : j3["data"]) {
            auto st = wait_video_terminal(cli, it.at("id").get<std::string>());
            CHECK(st.value("status", "") == "cancelled");
        }
        model.delay_ms_per_step = 0;
    }

    // 8. Video dynamic LoRA + 6/8/10-step + single_stage flag on POST /v1/videos
    {
        nlohmann::json b = {
            {"task", "txt2video"},
            {"prompt", "8-step dynamic lora test"},
            {"target", {{"short_edge", 360}, {"aspect_ratio", "16:9"}, {"duration_seconds", 3}}},
            {"steps", 8},
            {"single_stage", true},
            {"loras", {{{"name", "dmd_8step"}, {"scale", 1.0}}, {{"name", "char_swap"}, {"scale", 0.75}}}},
        };
        auto r = cli.Post("/v1/videos", b.dump(), "application/json");
        CHECK(r && r->status == 202);
        auto j = nlohmann::json::parse(r->body);
        CHECK(j.value("steps", 0) == 8);
        CHECK(j.value("single_stage", false) == true);
        CHECK(j.contains("loras") && j["loras"].size() == 2);
        auto done = wait_video_terminal(cli, j.at("id").get<std::string>());
        CHECK(done.value("status", "") == "completed");

        // Invalid steps (>50) must return 400
        b["steps"] = 99;
        auto bad = cli.Post("/v1/videos", b.dump(), "application/json");
        CHECK(bad && bad->status == 400);
    }

    // 9. Ref2VA mixed image + video + audio conditions via POST /v1/videos (preserving ref_items order!)
    {
        const auto png_ref = axd::encode_png(make_solid_image(32, 32, 80, 120, 200).rgb, 32, 32);
        const std::string img_uri = "data:image/png;base64," + axd::base64_encode(png_ref);

        // Build a real 32 kHz stereo WAV in memory and as a file on disk
        axd::Audio ref_aud;
        ref_aud.sample_rate = 32000;
        ref_aud.channels = 2;
        ref_aud.samples.assign(3200 * 2, 0.25f);
        const std::string wav_path = (out_dir / "ref_audio_test.wav").string();
        CHECK(axd::write_wav(wav_path, ref_aud));
        std::ifstream wf(wav_path, std::ios::binary);
        std::string wav_bytes((std::istreambuf_iterator<char>(wf)), std::istreambuf_iterator<char>());
        const std::string aud_uri = "data:audio/wav;base64," + axd::base64_encode(wav_bytes);

        // Build a real short video file (with embedded audio) via write_video_media
        axd::Video ref_vid;
        ref_vid.width = 64;
        ref_vid.height = 64;
        ref_vid.fps = 24.0f;
        for (int fi = 0; fi < 6; ++fi)
            ref_vid.frames.push_back(make_solid_image(64, 64, uint8_t(fi * 30), 60, 120));
        auto mo = axd::write_video_media((out_dir / "ref_vid_test.mp4").string(), ref_vid, ref_aud);
        CHECK(!mo.files.empty());
        const std::string vid_path = mo.files.front();

        // Submit Ref2VA with ordered [audio (data URI), image (data URI), video (path)]
        nlohmann::json b = {
            {"task", "ref2video"},
            {"prompt", "<Audio 1> <Picture 1> moves like <Video 1>"},
            {"conditions",
             {
                 {{"type", "audio"}, {"role", "reference"}, {"uri", aud_uri}},
                 {{"type", "image"}, {"role", "reference"}, {"uri", img_uri}},
                 {{"type", "video"}, {"role", "reference"}, {"path", vid_path}, {"include_audio", true}},
             }},
            {"target", {{"short_edge", 360}, {"aspect_ratio", "16:9"}, {"duration_seconds", 3}}},
            {"seed", 77},
        };
        auto r = cli.Post("/v1/videos", b.dump(), "application/json");
        CHECK(r && r->status == 202);
        auto j = nlohmann::json::parse(r->body);
        auto done = wait_video_terminal(cli, j.at("id").get<std::string>());
        CHECK(done.value("status", "") == "completed");
        {
            std::lock_guard<std::mutex> lk(model.mu);
            CHECK(model.last_req_images == 1);
            CHECK(model.last_req_videos == 1);
            CHECK(model.last_req_audios == 1);
            CHECK(model.last_req_video_frames >= 5);
            CHECK(model.last_req_audio_sr == 32000 && model.last_req_audio_ch == 2);
            CHECK(model.last_req_ref_items.size() == 3);
            if (model.last_req_ref_items.size() == 3) {
                CHECK(model.last_req_ref_items[0].kind == axd::RefKind::audio);
                CHECK(model.last_req_ref_items[1].kind == axd::RefKind::image);
                CHECK(model.last_req_ref_items[2].kind == axd::RefKind::video);
                CHECK(model.last_req_ref_items[2].include_audio == true);
            }
        }

        // Audio-only Ref2VA (no image needed!) must succeed
        nlohmann::json b_aud_only = {
            {"task", "ref2video"},
            {"prompt", "Scene inspired by <Audio 1>"},
            {"conditions", {{{"type", "audio"}, {"role", "reference"}, {"path", wav_path}}}},
            {"target", {{"short_edge", 360}, {"aspect_ratio", "16:9"}, {"duration_seconds", 3}}},
            {"seed", 78},
        };
        auto ra = cli.Post("/v1/videos", b_aud_only.dump(), "application/json");
        CHECK(ra && ra->status == 202);
        CHECK(wait_video_terminal(cli, nlohmann::json::parse(ra->body).at("id").get<std::string>()).value("status", "") ==
              "completed");

        // Reject invalid condition type & >3 audio conditions & empty conditions
        nlohmann::json bad_type = b_aud_only;
        bad_type["conditions"] = {{{"type", "depth"}, {"role", "reference"}, {"path", wav_path}}};
        auto rbt = cli.Post("/v1/videos", bad_type.dump(), "application/json");
        CHECK(rbt && rbt->status == 400);

        nlohmann::json too_many_aud = b_aud_only;
        too_many_aud["conditions"] = nlohmann::json::array();
        for (int k = 0; k < 4; ++k)
            too_many_aud["conditions"].push_back({{"type", "audio"}, {"role", "reference"}, {"path", wav_path}});
        auto rtma = cli.Post("/v1/videos", too_many_aud.dump(), "application/json");
        CHECK(rtma && rtma->status == 400);

        nlohmann::json empty_ref = b_aud_only;
        empty_ref["conditions"] = nlohmann::json::array();
        auto rer = cli.Post("/v1/videos", empty_ref.dump(), "application/json");
        CHECK(rer && rer->status == 400);
    }

    srv.stop();
    if (server_thread.joinable()) server_thread.join();
    queue.shutdown();
    std::filesystem::remove_all(out_dir);

    if (g_failures) {
        std::fprintf(stderr, "%d server API check(s) failed\n", g_failures);
        return 1;
    }
    std::printf("server API tests: all checks passed\n");
    return 0;
}
