// Arena, layer streaming and arena-placed tensor banks, run against tests/fake_npu.cpp. No SDK or board needed.
#include <atomic>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <functional>
#include <set>
#include <string>
#include <thread>
#include <unistd.h>
#include <vector>

#include "arena.hpp"
#include "audio_vae_encoder.hpp"
#include "common.hpp"
#include "h3_video_dit.hpp"
#include "h3_video_vae_encoder.hpp"
#include "json.hpp"
#include "layer_stream.hpp"
#include "media_io.hpp"
#include "model_dir.hpp"
#include "npu.hpp"
#include "random.hpp"
#include "vae_sol.hpp"
#include "video_host.hpp"

namespace axd {
extern size_t g_fake_max_block;
extern std::atomic<size_t> g_fake_live_bytes, g_fake_allocations;
extern std::atomic<int> g_fake_read_delay_us, g_fake_fail_read_after;
using FakeKernelFn = std::function<void(const std::string &path, const Bindings &inputs, const Bindings &outputs)>;
extern FakeKernelFn g_fake_kernel_fn;
struct FakeModelIO {
    std::vector<std::pair<std::string, size_t>> inputs;
    std::vector<std::pair<std::string, size_t>> outputs;
};
using FakeModelIOFn = std::function<FakeModelIO(const std::string &path)>;
extern FakeModelIOFn g_fake_model_io_fn;
}  // namespace axd

namespace {
int g_failures = 0;
#define CHECK(cond)                                                              \
    do {                                                                         \
        if (!(cond)) {                                                           \
            std::fprintf(stderr, "FAIL %s:%d: %s\n", __FILE__, __LINE__, #cond); \
            ++g_failures;                                                        \
        }                                                                        \
    } while (0)

template <typename F>
bool throws(F &&f, const char *needle = nullptr) {
    try {
        f();
    } catch (const axd::Error &e) {
        return !needle || std::strstr(e.what(), needle);
    }
    return false;
}

uint8_t pattern(int layer, size_t i) { return uint8_t((layer * 131 + i * 7 + (i >> 9)) & 0xFF); }

void test_arena() {
    using axd::Arena;
    axd::g_fake_max_block = 0;
    {
        Arena a("one", 1 << 20);
        CHECK(a.slabs() == 1 && a.capacity() == (1u << 20) && a.used() == 0);
        axd::Buf x = a.alloc(1000);
        axd::Buf y = a.alloc(10, 4096);
        CHECK(reinterpret_cast<uintptr_t>(y.ptr) - reinterpret_cast<uintptr_t>(x.ptr) == 4096);
        CHECK(a.used() == 4096 + 10);
        const auto m = a.mark();
        a.alloc(500000);
        CHECK(a.peak() >= 500000);
        a.reset_to(m);
        CHECK(a.used() == 4096 + 10);
        // the rewound range is handed out again at the same place
        axd::Buf z = a.alloc(16, 256);
        CHECK(reinterpret_cast<uintptr_t>(z.ptr) - reinterpret_cast<uintptr_t>(x.ptr) == 4096 + 256);
        a.reset_to(m);
        a.freeze_floor();
        a.alloc(100);
        a.reset();
        CHECK(a.used() == 4096 + 10);
        CHECK(throws([&] { a.reset_to(Arena::Mark{0}); }, "frozen floor"));
        CHECK(throws([&] { a.alloc(2 << 20); }, "is full"));
        CHECK(throws([&] { a.alloc(8, 3); }, "power of two"));
        CHECK(throws([&] { a.reset_to(Arena::Mark{0, 0}); }, "does not belong"));
    }
    CHECK(axd::g_fake_live_bytes == 0);
    {
        // the backend caps one block: several slabs, and an allocation never spans two of them
        axd::g_fake_max_block = 64 << 10;
        Arena a("multi", 200 << 10);
        CHECK(a.slabs() == 4 && a.capacity() == (200u << 10));
        axd::Buf p = a.alloc(40 << 10);
        axd::Buf q = a.alloc(40 << 10);  // does not fit behind p in slab 0
        std::memset(p.ptr, 1, p.size);
        std::memset(q.ptr, 2, q.size);
        CHECK(static_cast<uint8_t *>(p.ptr)[p.size - 1] == 1);
        axd::Buf r = a.alloc(20 << 10);  // first fit: back in slab 0
        CHECK(reinterpret_cast<uintptr_t>(r.ptr) > reinterpret_cast<uintptr_t>(p.ptr) &&
              reinterpret_cast<uintptr_t>(r.ptr) < reinterpret_cast<uintptr_t>(p.ptr) + (64u << 10));
        CHECK(throws([&] { a.alloc(65 << 10); }, "is full"));
        CHECK(a.largest_free() == (64u << 10));
        axd::g_fake_max_block = 0;
    }
    CHECK(axd::g_fake_live_bytes == 0);
}

struct TempFile {
    std::string path;
    int fd = -1;
    explicit TempFile(const std::vector<uint8_t> &data) {
        char name[] = "/tmp/axd_lowmem_XXXXXX";
        fd = ::mkstemp(name);
        path = name;
        if (fd < 0 || ::write(fd, data.data(), data.size()) != ssize_t(data.size())) std::abort();
    }
    ~TempFile() {
        ::close(fd);
        ::unlink(path.c_str());
    }
};

void test_streamer() {
    using axd::LayerStreamer;
    // 7 layers (odd, so slots alternate across passes) of different sizes; each layer is two file ranges placed
    // at different slot offsets, the second one larger than one read job.
    const int kLayers = 7;
    std::vector<uint8_t> file;
    std::vector<LayerStreamer::Layer> layers;
    std::vector<std::vector<uint8_t>> want(kLayers);
    for (int l = 0; l < kLayers; ++l) {
        const size_t a = 3000 + size_t(l) * 517, b = (17u << 20) + size_t(l) * 4099, gap = 8192;
        want[l].assign(a + gap + b, 0);
        LayerStreamer::Layer layer;
        file.resize(file.size() + 100, 0xEE);  // unrelated bytes between ranges
        layer.push_back({-1, file.size(), a, 0});
        for (size_t i = 0; i < a; ++i) file.push_back(want[l][i] = pattern(l, i));
        file.resize(file.size() + 33, 0xEE);
        layer.push_back({-1, file.size(), b, a + gap});
        for (size_t i = 0; i < b; ++i) file.push_back(want[l][a + gap + i] = pattern(l, a + i));
        layers.push_back(layer);
    }
    TempFile tf(file);
    for (auto &layer : layers)
        for (auto &r : layer) r.fd = tf.fd;

    axd::Arena arena("stream", 80u << 20);
    const size_t before = axd::g_fake_allocations.load();
    LayerStreamer s(arena, layers, 3);
    CHECK(s.layers() == kLayers);
    CHECK(arena.used() >= 2 * s.slot_bytes());
    auto check_layer = [&](int l, const axd::Buf &slot) {
        const auto &w = want[l];
        const auto *d = static_cast<const uint8_t *>(slot.ptr);
        const size_t a = layers[l][0].size, off = layers[l][1].slot_offset, b = layers[l][1].size;
        CHECK(std::memcmp(d, w.data(), a) == 0);
        CHECK(std::memcmp(d + off, w.data() + off, b) == 0);
    };

    // three passes, consumer slower than the disk and then faster than the disk
    for (int round = 0; round < 2; ++round) {
        axd::g_fake_read_delay_us = round ? 3000 : 0;
        s.start(3);
        for (int pass = 0; pass < 3; ++pass)
            for (int l = 0; l < kLayers; ++l) {
                axd::Buf slot = s.acquire(l);
                check_layer(l, slot);
                if (!round) ::usleep(2000);
                // the layer in use is never overwritten by the read-ahead
                check_layer(l, slot);
                s.release(l);
            }
        CHECK(throws([&] { s.acquire(0); }, "no pass in progress"));
        s.finish();
    }
    axd::g_fake_read_delay_us = 0;
    CHECK(s.layers_read() == uint64_t(2 * 3 * kLayers));
    CHECK(axd::g_fake_allocations == before);  // streaming allocates nothing

    // order and pairing are enforced
    s.start(1);
    CHECK(throws([&] { s.acquire(1); }, "in order"));
    (void)s.acquire(0);
    CHECK(throws([&] { s.acquire(1); }, "not released"));
    CHECK(throws([&] { s.release(3); }, "not held"));
    s.release(0);
    // stopping in the middle of a pass (reader blocked on a free slot) returns promptly
    (void)s.acquire(1);
    s.finish();

    // a failing read reaches the consumer instead of hanging it
    s.start(1);
    {
        axd::Buf slot = s.acquire(0);
        (void)slot;
        ::usleep(50000);  // layer 1 is read by now; layer 2 waits for slot 0
        axd::g_fake_fail_read_after = 0;
        s.release(0);
        (void)s.acquire(1);
        s.release(1);
        CHECK(throws([&] { s.acquire(2); }, "injected read failure"));
    }
    axd::g_fake_fail_read_after = -1;
    s.finish();

    // restart after an error works
    s.start(1);
    for (int l = 0; l < kLayers; ++l) {
        check_layer(l, s.acquire(l));
        s.release(l);
    }
    s.finish();
    CHECK(throws([&] { LayerStreamer bad(arena, {}); }, "at least one layer"));
}

void test_bank_in_arena() {
    std::vector<uint8_t> file(5000);
    for (size_t i = 0; i < file.size(); ++i) file[i] = pattern(3, i);
    TempFile tf(file);
    const std::vector<uint8_t> mem(700, 0x5A);
    axd::Arena arena("bank", 1 << 20);
    const auto m = arena.mark();
    const size_t before = axd::g_fake_allocations.load();
    {
        axd::TensorBank bank("phase");
        bank.add("mem", mem.data(), mem.size());
        bank.add_file("disk", tf.fd, 1000, 3000);
        bank.place_in(arena);
        bank.materialize();
        CHECK(axd::g_fake_allocations == before);  // nothing outside the arena
        CHECK(arena.used() >= 3700);
        std::vector<uint8_t> got(3000);
        bank.get("disk").download(got.data(), got.size());
        CHECK(std::memcmp(got.data(), file.data() + 1000, 3000) == 0);
        CHECK(bank.get("mem").size == 700 && static_cast<uint8_t *>(bank.get("mem").ptr)[699] == 0x5A);
        CHECK(reinterpret_cast<uintptr_t>(bank.get("disk").ptr) % 256 == 0);
        CHECK(throws([&] { bank.place_in(arena); }, "already materialized"));
    }
    arena.reset_to(m);  // the phase is gone, the memory is reusable at once
    CHECK(arena.used() == 0);

    // a bank that is dropped and loaded again each request
    axd::TensorBank bank("staged");
    bank.add("mem", mem.data(), mem.size());
    bank.add_file("disk", tf.fd, 0, 5000);
    CHECK(throws([&] { bank.unload(); }, "not placed in an arena"));
    bank.place_in(arena);
    for (int round = 0; round < 3; ++round) {
        CHECK(!bank.loaded());
        arena.alloc(size_t(round) * 1000 + 1);  // the bank lands somewhere else each time
        bank.materialize();
        CHECK(bank.loaded());
        std::vector<uint8_t> got(5000);
        bank.get("disk").download(got.data(), got.size());
        CHECK(got == file);
        CHECK(static_cast<uint8_t *>(bank.get("mem").ptr)[0] == 0x5A);
        std::memset(bank.get("disk").ptr, 0, 5000);  // whatever the next phase does with the memory
        bank.unload();
        CHECK(throws([&] { bank.get("disk"); }, "not found"));
        arena.reset_to(m);
    }
    CHECK(axd::g_fake_allocations == before);
}

void test_video_dit_lockstep_and_stop_step(bool fp8_stream) {
    using namespace axd;
    const auto root = std::filesystem::temp_directory_path() /
                      (fp8_stream ? "axd_dit_test_fp8" : "axd_dit_test_resident");
    std::filesystem::remove_all(root);
    std::filesystem::create_directories(root / "axmodels");
    {
        std::ofstream f(root / "axdiffusion.json");
        f << R"({"arch":"minimax-h3-video"})";
    }
    {
        std::ofstream f(root / "axmodels/manifest.json");
        f << R"({"models":[)"
             R"({"purpose":"dit-refiner","shape":"64","file":"ref.axmodel"},)"
             R"({"purpose":"dit-refiner-norm","shape":"64","file":"ref_norm.axmodel"},)"
             R"({"purpose":"dit-stream-qkv","shape":"kv 512 lora","file":"stream_qkv.axmodel"},)"
             R"({"purpose":"dit-stream-attention","shape":"kv 512 lora","file":"stream_attn.axmodel"},)"
             R"({"purpose":"dit-stream-mlp","shape":"lora","file":"stream_mlp.axmodel"},)"
             R"({"purpose":"dit-stream-final","shape":"tile 512","file":"stream_final.axmodel"},)"
             R"({"purpose":"dit-block","shape":"padded 512 granule 512","file":"res_block.axmodel"},)"
             R"({"purpose":"dit-block-lora","shape":"padded 512 granule 512","file":"res_block_lora.axmodel"},)"
             R"({"purpose":"dit-final","shape":"padded 512","file":"res_final.axmodel"}]})";
    }

    ModelDir dir(root.string());
    VideoDitWeights w;
    w.fp8 = fp8_stream;
    w.video_w.assign(size_t(kDitHidden) * vhost::kPatchDim, 0.0f);
    w.video_b.assign(kDitHidden, 0.0f);
    for (int j = 0; j < kDitHidden; ++j) {
        w.video_b[size_t(j)] = 0.01f * float((j % 17) - 8);
        for (int i = 0; i < vhost::kPatchDim; ++i)
            w.video_w[size_t(j) * vhost::kPatchDim + size_t(i)] = 0.05f * float(((j * 7 + i * 13) % 29) - 14) / 14.0f;
    }
    w.audio_w.assign(size_t(kDitHidden) * vhost::kAudioPatchDim, 0.0f);
    w.audio_b.assign(kDitHidden, 0.0f);
    for (int j = 0; j < kDitHidden; ++j) {
        w.audio_b[size_t(j)] = -0.01f * float((j % 13) - 6);
        for (int i = 0; i < vhost::kAudioPatchDim; ++i)
            w.audio_w[size_t(j) * vhost::kAudioPatchDim + size_t(i)] =
                0.05f * float(((j * 5 + i * 11) % 23) - 11) / 11.0f;
    }
    w.t_table.resize(1025 * 8);
    for (size_t i = 0; i < w.t_table.size(); ++i)
        w.t_table[i] = std::sin(float(i) * 0.013f) * 0.5f;
    w.rope_inv_freq.resize(16);
    for (int i = 0; i < 16; ++i) w.rope_inv_freq[size_t(i)] = 1.0f / float(1 + i * 2);

    w.adaln_w.resize(kDitLayers);
    w.adaln_b.resize(kDitLayers);
    for (int l = 0; l < kDitLayers; ++l) {
        w.adaln_w[size_t(l)].assign(size_t(18) * kDitHidden * 8, f32_to_bf16(0.02f * float((l % 7) - 3)));
        w.adaln_b[size_t(l)].assign(size_t(18) * kDitHidden, f32_to_bf16(0.01f * float((l % 5) + 1)));
    }
    w.final_adaln_w.assign(size_t(2) * kDitHidden * 8, f32_to_bf16(0.03f));
    w.final_adaln_b.assign(size_t(2) * kDitHidden, f32_to_bf16(0.05f));

    // Shared final head weights
    const std::vector<float> fin_v(64, 0.25f), fin_a(64, -0.35f), fin_n(64, 1.0f);
    w.shared = std::make_unique<TensorBank>("test-dit-shared");
    w.shared->add("final.norm", fin_n.data(), fin_n.size() * 4);
    w.shared->add("final.video_out.w", fin_v.data(), fin_v.size() * 4);
    w.shared->add("final.video_out.b", fin_v.data(), fin_v.size() * 4);
    w.shared->add("final.audio_out.w", fin_a.data(), fin_a.size() * 4);
    w.shared->add("final.audio_out.b", fin_a.data(), fin_a.size() * 4);
    w.shared->materialize();

    // Block weights: streamed via real Arena + LayerStreamer for fp8, or resident TensorBank for NVFP4.
    std::vector<uint8_t> block_file_bytes;
    std::unique_ptr<TempFile> block_tf;
    std::unique_ptr<Arena> arena;
    std::vector<std::vector<float>> res_keepalive;
    if (fp8_stream) {
        static const char *kNames[] = {"norm1",       "norm2",       "qkv.codes",   "qkv.scales",  "qkv.lora_A",
                                       "qkv.lora_B",  "q_norm",      "k_norm",      "out.codes",   "out.scales",
                                       "out.lora_A",  "out.lora_B",  "fc1.codes",   "fc1.scales",  "fc1.lora_A",
                                       "fc1.lora_B",  "fc2.codes",   "fc2.scales",  "fc2.lora_A",  "fc2.lora_B"};
        w.block_layers.resize(kDitLayers);
        w.block_index.resize(kDitLayers);
        for (int l = 0; l < kDitLayers; ++l) {
            size_t slot_end = 0;
            for (size_t ni = 0; ni < sizeof(kNames) / sizeof(kNames[0]); ++ni) {
                const size_t at = (slot_end + 255) / 256 * 256;
                const uint64_t foff = uint64_t(block_file_bytes.size());
                float val = 0.01f * float(l + 1) + 0.001f * float(ni + 1);
                uint8_t buf[256] = {};
                std::memcpy(buf, &val, 4);
                block_file_bytes.insert(block_file_bytes.end(), buf, buf + sizeof(buf));
                w.block_layers[size_t(l)].push_back({-1, foff, sizeof(buf), at});
                w.block_index[size_t(l)][kNames[ni]] = {at, sizeof(buf)};
                slot_end = at + sizeof(buf);
            }
        }
        block_tf = std::make_unique<TempFile>(block_file_bytes);
        for (auto &layer : w.block_layers)
            for (auto &r : layer) r.fd = block_tf->fd;
        arena = std::make_unique<Arena>("test-dit-stream", 4u << 20);
        w.begin_stream(*arena, 2);
    } else {
        static const char *kNames[] = {"norm1",       "norm2",       "qkv.payload", "qkv.scale",   "qkv.scale2",
                                       "q_norm",      "k_norm",      "out.payload", "out.scale",   "out.scale2",
                                       "fc1.payload", "fc1.scale",   "fc1.scale2",  "fc2.payload", "fc2.scale",
                                       "fc2.scale2",  "qkv.lora_A",  "qkv.lora_B",  "out.lora_A",  "out.lora_B",
                                       "fc1.lora_A",  "fc1.lora_B",  "fc2.lora_A",  "fc2.lora_B"};
        w.blocks = std::make_unique<TensorBank>("test-dit-res-blocks");
        for (int l = 0; l < kDitLayers; ++l) {
            for (size_t ni = 0; ni < sizeof(kNames) / sizeof(kNames[0]); ++ni) {
                res_keepalive.push_back(std::vector<float>(64, 0.01f * float(l + 1) + 0.001f * float(ni + 1)));
                w.blocks->add("b" + std::to_string(l) + "." + kNames[ni], res_keepalive.back().data(), 256);
            }
        }
        w.blocks->materialize();
    }

    // Install deterministic nonlinear fake kernels that mix rows via k_ws/v_ws and read streamed weights + AdaLN.
    constexpr int kActiveCols = 96;  // covers all patch dims & exercises row mixing quickly
    std::vector<std::vector<float>> recorded_vv, recorded_av;
    bool record_velocities = false;
    auto g = vhost::video_geometry_frames(5, 64, 64);  // latent_t=2, latent_h=4, latent_w=4 -> video_rows=8, audio_rows=16
    const int text_rows = 4;
    const int cond_frames = 1;
    const int audio_start = text_rows + cond_frames * g.frame_rows;
    const int video_start = audio_start + g.audio_rows;
    const int used_rows = video_start + g.video_rows;
    CHECK(used_rows == 32);

    g_fake_kernel_fn = [&](const std::string &path, const Bindings &in, const Bindings &out) {
        auto read_f0 = [](const Buf &b) {
            float v = 0.0f;
            std::memcpy(&v, b.ptr, 4);
            return v;
        };
        if (path.find("stream_qkv") != std::string::npos) {
            const auto *x = static_cast<const uint16_t *>(in.at("x").ptr);
            const auto *shift = static_cast<const uint16_t *>(in.at("shift_msa").ptr);
            const auto *idx = static_cast<const uint32_t *>(in.at("combined_indices").ptr);
            const float wt = read_f0(in.at("qkv_weight"));
            auto *q = static_cast<uint16_t *>(out.at("q_workspace").ptr);
            auto *k = static_cast<uint16_t *>(out.at("k_workspace").ptr);
            auto *v = static_cast<uint16_t *>(out.at("v_workspace").ptr);
            for (int r = 0; r < 512; ++r) {
                const uint32_t slot = idx[r] % 9u;
                const float sh = bf16_to_f32(shift[size_t(slot) * kDitHidden]);
                for (int c = 0; c < kActiveCols; ++c) {
                    const float xv = bf16_to_f32(x[size_t(r) * kDitHidden + c]);
                    q[size_t(r) * kActiveCols + c] = f32_to_bf16(xv * (1.0f + wt) + sh);
                    k[size_t(r) * kActiveCols + c] = f32_to_bf16(xv * 0.5f - wt);
                    v[size_t(r) * kActiveCols + c] = f32_to_bf16(xv * 0.25f + wt);
                }
            }
        } else if (path.find("stream_attn") != std::string::npos) {
            const auto *x = static_cast<const uint16_t *>(in.at("x").ptr);
            const auto *q = static_cast<const uint16_t *>(in.at("q_chunk").ptr);
            const auto *k = static_cast<const uint16_t *>(in.at("k_workspace").ptr);
            const auto *v = static_cast<const uint16_t *>(in.at("v_workspace").ptr);
            const int32_t vlen = *static_cast<const int32_t *>(in.at("valid_len").ptr);
            const float wt = read_f0(in.at("out_weight"));
            auto *res = static_cast<uint16_t *>(out.at("residual_workspace").ptr);
            // Cross-row reduction over k_ws and v_ws: any contamination from another seed alters every row!
            float mean_kv[kActiveCols] = {};
            for (int r = 0; r < vlen; ++r)
                for (int c = 0; c < kActiveCols; ++c)
                    mean_kv[c] += bf16_to_f32(k[size_t(r) * kActiveCols + c]) +
                                  bf16_to_f32(v[size_t(r) * kActiveCols + c]);
            for (int c = 0; c < kActiveCols; ++c) mean_kv[c] /= float(std::max(1, vlen));
            for (int r = 0; r < 512; ++r)
                for (int c = 0; c < kActiveCols; ++c) {
                    const float xv = bf16_to_f32(x[size_t(r) * kDitHidden + c]);
                    const float qv = bf16_to_f32(q[size_t(r) * kActiveCols + c]);
                    res[size_t(r) * kDitHidden + c] = f32_to_bf16(xv + 0.05f * std::tanh(qv + mean_kv[c] + wt));
                }
        } else if (path.find("stream_mlp") != std::string::npos) {
            const auto *res = static_cast<const uint16_t *>(in.at("residual_workspace").ptr);
            const float w1 = read_f0(in.at("fc1_weight"));
            const float w2 = read_f0(in.at("fc2_weight"));
            auto *dst = static_cast<uint16_t *>(out.at("output").ptr);
            for (int r = 0; r < 512; ++r)
                for (int c = 0; c < kActiveCols; ++c) {
                    const float rv = bf16_to_f32(res[size_t(r) * kDitHidden + c]);
                    dst[size_t(r) * kDitHidden + c] = f32_to_bf16(rv + 0.02f * std::tanh(rv * (1.0f + w1) + w2));
                }
        } else if (path.find("res_block") != std::string::npos) {
            const auto *x = static_cast<const uint16_t *>(in.at("x").ptr);
            const auto *shift = static_cast<const uint16_t *>(in.at("shift_msa_input").ptr);
            const auto *idx = static_cast<const uint32_t *>(in.at("combined_indices").ptr);
            const auto *bnds = static_cast<const int32_t *>(in.at("sequence_bounds").ptr);
            const int vlen = bnds[1];
            const float wt = read_f0(in.at("qkv_weight")) + read_f0(in.at("fc1_weight"));
            auto *dst = static_cast<uint16_t *>(out.at("output").ptr);
            float mean_x[kActiveCols] = {};
            for (int r = 0; r < vlen; ++r)
                for (int c = 0; c < kActiveCols; ++c) mean_x[c] += bf16_to_f32(x[size_t(r) * kDitHidden + c]);
            for (int c = 0; c < kActiveCols; ++c) mean_x[c] /= float(std::max(1, vlen));
            for (int r = 0; r < 512; ++r) {
                const uint32_t slot = idx[r] % 9u;
                const float sh = bf16_to_f32(shift[size_t(slot) * kDitHidden]);
                for (int c = 0; c < kActiveCols; ++c) {
                    const float xv = bf16_to_f32(x[size_t(r) * kDitHidden + c]);
                    dst[size_t(r) * kDitHidden + c] =
                        f32_to_bf16(xv + 0.04f * std::tanh(xv + mean_x[c] + wt + sh));
                }
            }
        } else if (path.find("stream_final") != std::string::npos || path.find("res_final") != std::string::npos) {
            const auto *x = static_cast<const uint16_t *>(in.at("x").ptr);
            const auto *inv = static_cast<const int32_t *>(in.at("inverse_indices").ptr);
            const auto *sh = static_cast<const uint16_t *>(
                in.count("shift") ? in.at("shift").ptr : in.at("shift_input").ptr);
            const float vw = read_f0(in.at("video_weight"));
            const float aw = read_f0(in.at("audio_weight"));
            auto *vo = static_cast<uint16_t *>(out.at("video_output").ptr);
            auto *ao = static_cast<uint16_t *>(out.at("audio_output").ptr);
            for (int r = 0; r < 512; ++r) {
                const int slot = inv[r] % 3;
                const float sv = bf16_to_f32(sh[size_t(slot) * kDitHidden]);
                for (int c = 0; c < vhost::kPatchDim; ++c) {
                    const float xv = bf16_to_f32(x[size_t(r) * kDitHidden + c]);
                    vo[size_t(r) * vhost::kPatchDim + c] = f32_to_bf16(xv * vw + sv);
                }
                for (int c = 0; c < vhost::kAudioPatchDim; ++c) {
                    const float xv = bf16_to_f32(x[size_t(r) * kDitHidden + c]);
                    ao[size_t(r) * vhost::kAudioPatchDim + c] = f32_to_bf16(xv * aw - sv);
                }
            }
            if (record_velocities) {
                std::vector<float> vv(size_t(g.video_rows) * vhost::kPatchDim);
                std::vector<float> av(size_t(g.audio_rows) * vhost::kAudioPatchDim);
                for (size_t i = 0; i < vv.size(); ++i)
                    vv[i] = bf16_to_f32(vo[size_t(video_start) * vhost::kPatchDim + i]);
                for (size_t i = 0; i < av.size(); ++i)
                    av[i] = bf16_to_f32(ao[size_t(audio_start) * vhost::kAudioPatchDim + i]);
                recorded_vv.push_back(std::move(vv));
                recorded_av.push_back(std::move(av));
            }
        }
    };

    VideoDit dit(dir, w);
    const std::vector<uint16_t> text_hidden(size_t(text_rows) * kDitTextDim, f32_to_bf16(0.2f));
    std::vector<uint16_t> refined(size_t(text_rows) * kDitHidden);
    for (size_t i = 0; i < refined.size(); ++i) refined[i] = f32_to_bf16(0.1f * std::sin(float(i % 97)));
    const std::vector<int32_t> text_tags(size_t(text_rows), 1);
    const std::vector<int> kf_idx = {0};

    const std::vector<uint64_t> seeds = {101, 202, 303};
    std::vector<std::vector<float>> init_cond(3), init_v(3), init_a(3);
    for (size_t k = 0; k < 3; ++k) {
        init_cond[k] = TorchGenerator(seeds[k] + 999).randn(size_t(g.frame_rows) * vhost::kPatchDim);
        init_v[k] = TorchGenerator(seeds[k]).randn(size_t(g.video_rows) * vhost::kPatchDim);
        init_a[k] = TorchGenerator(seeds[k] + 1).randn(size_t(g.audio_rows) * vhost::kAudioPatchDim);
    }

    // 1. Run each of the 3 seeds individually (full 4 steps), recording seed 0's per-step velocities.
    const uint64_t reads_before_single = w.stream ? w.stream->layers_read() : 0;
    std::vector<std::vector<float>> ref_v(3), ref_a(3);
    size_t cmm_after_warmup = 0;
    for (size_t k = 0; k < 3; ++k) {
        auto vr = init_v[k];
        auto ar = init_a[k];
        VideoDit::Timing dt;
        record_velocities = (k == 0);
        auto res = dit.run(text_hidden, text_rows, g, cond_frames, {}, text_tags, init_cond[k], vr, ar, 4, true, dt,
                           nullptr, "denoise", &refined, &kf_idx, 0);
        record_velocities = false;
        CHECK(res.executed_steps == 4);
        CHECK(dt.step_seconds.size() == 4);
        ref_v[k] = std::move(res.video_rows);
        ref_a[k] = std::move(res.audio_rows);
        if (k == 0) cmm_after_warmup = g_fake_live_bytes.load();
    }
    const uint64_t reads_single = (w.stream ? w.stream->layers_read() : 0) - reads_before_single;
    CHECK(ref_v[0] != ref_v[1] && ref_v[1] != ref_v[2]);
    if (fp8_stream) CHECK(reads_single == uint64_t(3 * 4 * kDitLayers));

    // 2. Run all 3 seeds in lockstep via VideoDit::run_batch: MUST be bit-identical while acquiring 1x (not 3x)!
    const uint64_t reads_before_batch = w.stream ? w.stream->layers_read() : 0;
    auto bv = init_v;
    auto ba = init_a;
    VideoDit::Timing bdt;
    auto bres = dit.run_batch(text_hidden, text_rows, g, cond_frames, {}, text_tags, init_cond, bv, ba, 4, true, bdt,
                              nullptr, "denoise", &refined, &kf_idx, 0);
    const uint64_t reads_batch = (w.stream ? w.stream->layers_read() : 0) - reads_before_batch;
    CHECK(bres.executed_steps == 4);
    CHECK(bdt.step_seconds.size() == 4);
    CHECK(g_fake_live_bytes.load() == cmm_after_warmup);  // temporary extra_x freed immediately on exit!
    for (size_t k = 0; k < 3; ++k) {
        CHECK(bres.video_rows[k].size() == ref_v[k].size());
        CHECK(std::memcmp(bres.video_rows[k].data(), ref_v[k].data(), ref_v[k].size() * sizeof(float)) == 0);
        CHECK(bres.audio_rows[k].size() == ref_a[k].size());
        CHECK(std::memcmp(bres.audio_rows[k].data(), ref_a[k].data(), ref_a[k].size() * sizeof(float)) == 0);
    }
    if (fp8_stream) CHECK(reads_batch == uint64_t(4 * kDitLayers));  // 1x, NOT 3x!

    // 3. Verify stop_step=2 runs strictly 2 steps and matches exact step-2 Euler clean estimate (x + sigma * v)!
    CHECK(recorded_vv.size() == 4 && recorded_av.size() == 4);
    const auto sv = vhost::time_shift_sigmas(4, 12.0f);
    const auto sa = vhost::time_shift_sigmas(4, 3.0f);
    const auto after_step0_v = vhost::euler_update(init_v[0], recorded_vv[0], sv[0], sv[1]);
    const auto want_stop2_v = vhost::euler_update(after_step0_v, recorded_vv[1], sv[1], 0.0f);
    const auto after_step0_a = vhost::euler_update(init_a[0], recorded_av[0], sa[0], sa[1]);
    const auto want_stop2_a = vhost::euler_update(after_step0_a, recorded_av[1], sa[1], 0.0f);

    const uint64_t reads_before_stop2 = w.stream ? w.stream->layers_read() : 0;
    auto s2v = init_v[0];
    auto s2a = init_a[0];
    VideoDit::Timing s2dt;
    auto s2res = dit.run(text_hidden, text_rows, g, cond_frames, {}, text_tags, init_cond[0], s2v, s2a, 4, true, s2dt,
                         nullptr, "denoise", &refined, &kf_idx, /*stop_step=*/2);
    const uint64_t reads_stop2 = (w.stream ? w.stream->layers_read() : 0) - reads_before_stop2;
    CHECK(s2res.executed_steps == 2);
    CHECK(s2dt.step_seconds.size() == 2);
    if (fp8_stream) CHECK(reads_stop2 == uint64_t(2 * kDitLayers));
    CHECK(std::memcmp(s2res.video_rows.data(), want_stop2_v.data(), want_stop2_v.size() * sizeof(float)) == 0);
    CHECK(std::memcmp(s2res.audio_rows.data(), want_stop2_a.data(), want_stop2_a.size() * sizeof(float)) == 0);

    // 4. Combined lockstep K=3 + stop_step=2: bit-identical to single stop_step=2 and reads only 2*50 layers!
    const uint64_t reads_before_bstop2 = w.stream ? w.stream->layers_read() : 0;
    auto bs2v = init_v;
    auto bs2a = init_a;
    VideoDit::Timing bs2dt;
    auto bs2res = dit.run_batch(text_hidden, text_rows, g, cond_frames, {}, text_tags, init_cond, bs2v, bs2a, 4, true,
                                bs2dt, nullptr, "denoise", &refined, &kf_idx, /*stop_step=*/2);
    const uint64_t reads_bstop2 = (w.stream ? w.stream->layers_read() : 0) - reads_before_bstop2;
    CHECK(bs2res.executed_steps == 2);
    CHECK(bs2dt.step_seconds.size() == 2);
    if (fp8_stream) CHECK(reads_bstop2 == uint64_t(2 * kDitLayers));
    CHECK(std::memcmp(bs2res.video_rows[0].data(), want_stop2_v.data(), want_stop2_v.size() * sizeof(float)) == 0);
    CHECK(std::memcmp(bs2res.audio_rows[0].data(), want_stop2_a.data(), want_stop2_a.size() * sizeof(float)) == 0);

    // 5. Invalid stop_step must throw cleanly
    auto badv = init_v[0], bada = init_a[0];
    VideoDit::Timing baddt;
    CHECK(throws([&] {
        dit.run(text_hidden, text_rows, g, cond_frames, {}, text_tags, init_cond[0], badv, bada, 4, true, baddt,
                nullptr, "denoise", &refined, &kf_idx, /*stop_step=*/5);
    }, "stop_step"));
    CHECK(dit.max_sequence_rows(true) == 512);

    g_fake_kernel_fn = nullptr;
    if (fp8_stream) w.end_stream();
    std::filesystem::remove_all(root);
    std::printf("VideoDit (%s): lockstep K=3 bit-identical (reads %llu vs %llu) & stop_step=2 exact\n",
                fp8_stream ? "fp8-stream" : "nvfp4-resident", (unsigned long long)reads_batch,
                (unsigned long long)reads_single);
}

void test_sol_vae_long_shots_and_tiling() {
    using namespace axd;
    constexpr int H = 4, W = 4;  // 64x64 pixel canvas (fast host test)
    constexpr int HW = H * W;
    const auto root = std::filesystem::temp_directory_path() / "axd_sol_vae_long_test";
    std::filesystem::remove_all(root);
    std::filesystem::create_directories(root / "axmodels");
    {
        std::ofstream f(root / "axdiffusion.json");
        f << R"({"arch":"minimax-h3-video"})";
    }

    // Populate manifest.json with ONLY the exact kernel signatures of sol_37x4x4 (5s).
    // This proves T=22/47/57/72 require zero new .axmodel signatures.
    {
        const auto g37 = vhost::build_sol_geometry(37, H, W);
        nlohmann::json models = nlohmann::json::array();
        std::set<std::string> seen;
        auto add_k = [&](const std::string &purpose, const std::string &file,
                         const std::vector<std::pair<std::string, std::vector<int64_t>>> &ins) {
            std::string key = purpose + "|";
            nlohmann::json in_names = nlohmann::json::array();
            nlohmann::json in_shapes = nlohmann::json::array();
            for (const auto &[name, shape] : ins) {
                key += name + ":";
                in_names.push_back(name);
                in_shapes.push_back(nlohmann::json::array({shape, "F16"}));
                for (auto d : shape) key += std::to_string(d) + ",";
                key += ";";
            }
            if (!seen.insert(key).second) return;
            models.push_back({{"purpose", purpose},
                              {"shape", "sol_37x4x4"},
                              {"file", file},
                              {"signature", {{"input_names", in_names}, {"inputs", in_shapes}}}});
        };
        add_k("sol-embed", "sol_embed.axmodel", {{"latent_tokens", {1, vhost::kSolBandRows, 24}}});
        add_k("sol-embed-globals", "sol_embed_globals.axmodel", {{"register_tokens", {4, vhost::kSolHidden}}});
        for (int b = 0; b < g37.nb; ++b) {
            const int real = g37.real_rows[b];
            const int n_lat = (g37.starts[b + 1] - g37.starts[b] - vhost::kSolGlobal) / HW;
            add_k("sol-final", "sol_final.axmodel", {{"hidden", {1, n_lat * HW, vhost::kSolHidden}}});
            add_k("sol-global", "sol_global.axmodel",
                  {{"q_all", {g37.ring_rows, vhost::kSolHeads, vhost::kSolHeadDim}},
                   {"k_slot", {real, vhost::kSolHeads, vhost::kSolHeadDim}},
                   {"q_idx", {5}}});
            for (int start = 0; start < real; start += vhost::kSolBandRows) {
                const int rows = std::min(vhost::kSolBandRows, real - start);
                add_k("sol-attn-proj", "sol_attn_proj.axmodel",
                      {{"hidden", {1, rows, vhost::kSolHidden}},
                       {"q_slot", {rows, vhost::kSolHeads, vhost::kSolHeadDim}},
                       {"k_slot", {rows, vhost::kSolHeads, vhost::kSolHeadDim}},
                       {"cos", {rows, 24}},
                       {"sin", {rows, 24}}});
                add_k("sol-post", "sol_post.axmodel",
                      {{"hidden", {1, rows, vhost::kSolHidden}}, {"perm", {rows}}});
                add_k("sol-ffn", "sol_ffn.axmodel", {{"hidden", {1, rows, vhost::kSolHidden}}});
            }
        }
        for (const auto &sh : g37.shifts)
            for (const auto &step : sh.windows_at)
                for (const auto &batch : step)
                    add_k("sol-window", "sol_window.axmodel",
                          {{"q_all", {g37.ring_rows, vhost::kSolHeads, vhost::kSolHeadDim}},
                           {"q_idx", {int(batch.q_idx.size())}},
                           {"kv_idx", {int(batch.kv_idx.size())}}});
        std::ofstream f(root / "axmodels/manifest.json");
        f << nlohmann::json{{"models", models}}.dump();
    }

    ModelDir dir(root.string());
    SolVaeWeights w;
    w.bank = std::make_unique<TensorBank>("test-sol-vae");
    const std::vector<float> dummy(64, 0.0f);
    auto add_w = [&](const std::string &name) { w.bank->add(name, dummy.data(), dummy.size() * 4); };
    for (const char *n : {"post_quant_weight", "post_quant_bias", "embed_weight", "embed_bias", "register_tokens",
                          "norm_weight", "norm_bias", "proj_weight", "proj_bias"})
        add_w(n);
    for (int l = 0; l < 24; ++l) {
        const std::string p = "b" + std::to_string(l) + ".";
        for (const char *n : {"norm1_weight", "norm2_weight", "scale1", "scale2", "qkv_weight", "qkv_scale",
                              "qkv_bias", "out_weight", "out_scale", "out_bias", "w1_weight", "w1_scale",
                              "w1_bias", "w2_weight", "w2_scale", "w2_bias"})
            add_w(p + n);
    }
    w.bank->materialize();

    // Fake Sol VAE kernel chain preserving latent channels [0..2] straight through to RGB patches.
    g_fake_kernel_fn = [&](const std::string &path, const Bindings &in, const Bindings &out) {
        if (path.find("sol_embed_globals") != std::string::npos) {
            std::memset(out.at("hidden_out").ptr, 0, out.at("hidden_out").size);
        } else if (path.find("sol_embed") != std::string::npos) {
            const auto *tok = static_cast<const uint16_t *>(in.at("latent_tokens").ptr);
            auto *hid = static_cast<uint16_t *>(out.at("hidden_out").ptr);
            const size_t rows = in.at("latent_tokens").size / (24 * 2);
            std::memset(hid, 0, out.at("hidden_out").size);
            for (size_t r = 0; r < rows; ++r)
                for (int c = 0; c < 3; ++c) hid[r * vhost::kSolHidden + size_t(c)] = tok[r * 24 + size_t(c)];
        } else if (path.find("sol_post") != std::string::npos || path.find("sol_ffn") != std::string::npos) {
            const Buf &src = in.at("hidden");
            const Buf &dst = out.at("hidden_out");
            std::memcpy(dst.ptr, src.ptr, std::min(src.size, dst.size));
        } else if (path.find("sol_final") != std::string::npos) {
            const auto *hid = static_cast<const uint16_t *>(in.at("hidden").ptr);
            auto *patch = static_cast<uint16_t *>(out.at("patch_tokens").ptr);
            const size_t rows = in.at("hidden").size / (size_t(vhost::kSolHidden) * 2);
            static constexpr float kMean[3] = {0.485f, 0.456f, 0.406f};
            static constexpr float kStd[3] = {0.229f, 0.224f, 0.225f};
            for (size_t r = 0; r < rows; ++r) {
                for (int c = 0; c < 3; ++c) {
                    const float norm_val = f16_to_f32(hid[r * vhost::kSolHidden + size_t(c)]);
                    // Convert latent channel value in [0,1] into ImageNet-normalized patch value
                    const uint16_t enc = f32_to_f16((norm_val - kMean[c]) / kStd[c]);
                    for (int off = 0; off < 1024; ++off)
                        patch[r * vhost::kSolPatchDim + size_t(c) * 1024 + size_t(off)] = enc;
                }
            }
        }
    };

    SolVae sol(dir, w);
    // 1. Kernel signature invariance: T=22, 37, 47, 57, 72 all satisfy has_kernels_for() using ONLY sol_37x4x4!
    for (int T : {22, 37, 47, 57, 72}) CHECK(sol.has_kernels_for(T, H, W));
    CHECK(!sol.has_kernels_for(37, 8, 8));

    // Helper: construct normalized latent whose denormalized channels [0..2] encode a smooth temporal ramp [0.1, 0.9]
    auto make_ramp_latent = [&](int T) {
        std::vector<float> lat(size_t(24) * T * HW, 0.0f);
        for (int t = 0; t < T; ++t) {
            const float target = 0.1f + 0.8f * float(t) / float(std::max(1, T - 1));
            for (int c = 0; c < 3; ++c) {
                const float norm = (target - vhost::kSolMean[size_t(c)]) / vhost::kSolStd[size_t(c)];
                for (int yx = 0; yx < HW; ++yx)
                    lat[(size_t(c) * T + size_t(t)) * HW + size_t(yx)] = norm;
            }
        }
        return lat;
    };

    // 2. Single-pass exact native decoding for T=47 (6s/158f), T=57 (8s/192f), T=72 (10s/243f)
    size_t cmm_at_t72 = 0, cmm_at_t22 = 0;
    for (int T : {47, 57, 72}) {
        const auto lat = make_ramp_latent(T);
        SolVae::Timing tm;
        const auto vid = sol.decode(lat, T, H, W, tm);
        CHECK(vid.frames == vhost::decoded_frame_count(T));
        CHECK(vid.width == W * 16 && vid.height == H * 16);
        CHECK(vid.rgb.size() == size_t(vid.frames) * vid.height * vid.width * 3);
        if (T == 72) cmm_at_t72 = g_fake_live_bytes.load();

        // Check monotonicity & exact start/end ramp values across every block boundary
        const size_t fb = size_t(vid.height) * vid.width * 3;
        const int first_r = vid.rgb[0];
        const int last_r = vid.rgb[size_t(vid.frames - 1) * fb];
        CHECK(std::abs(first_r - int(std::lround(0.1 * 255.0))) <= 2);
        CHECK(std::abs(last_r - int(std::lround(0.9 * 255.0))) <= 2);
        for (int f = 1; f < vid.frames; ++f) CHECK(vid.rgb[size_t(f) * fb] >= vid.rgb[size_t(f - 1) * fb]);

        // 3. Tiled fallback decode_tiled(window_t=37, overlap_blocks=2) matches single-pass exact ramp within <= 1 byte!
        SolVae::Timing ttm;
        const auto tiled = sol.decode_tiled(lat, T, H, W, ttm, nullptr, "vae", 37, 2);
        CHECK(tiled.frames == vid.frames && tiled.width == vid.width && tiled.height == vid.height);
        CHECK(tiled.rgb.size() == vid.rgb.size());
        int max_diff = 0;
        for (size_t i = 0; i < vid.rgb.size(); ++i)
            max_diff = std::max(max_diff, std::abs(int(tiled.rgb[i]) - int(vid.rgb[i])));
        CHECK(max_diff <= 1);
    }

    // 4. Stale workspace eviction: switching from T=72 down to T=22 must evict the larger T=72 CMM workspace!
    {
        const auto lat22 = make_ramp_latent(22);
        SolVae::Timing tm;
        const auto vid22 = sol.decode(lat22, 22, H, W, tm);
        CHECK(vid22.frames == 73);
        cmm_at_t22 = g_fake_live_bytes.load();
        CHECK(cmm_at_t22 < cmm_at_t72);
    }

    g_fake_kernel_fn = nullptr;
    std::filesystem::remove_all(root);
    std::printf("SolVae: native single-pass & tiled decode verified for T=47/57/72 (CMM evicted %zu -> %zu B)\n",
                cmm_at_t72, cmm_at_t22);
}

void test_video_lora_manager() {
    using namespace axd;
    const std::string root = "/tmp/axd_test_video_lora_" + std::to_string(::getpid());
    std::filesystem::remove_all(root);
    std::filesystem::create_directories(root + "/loras");

    // Helper: write a minimal valid safetensors file from float/bf16 tensors
    auto write_st = [](const std::string &path,
                       const std::vector<std::tuple<std::string, std::string, std::vector<int64_t>, std::vector<uint8_t>>> &ts) {
        std::string hdr = "{";
        size_t off = 0;
        for (size_t i = 0; i < ts.size(); ++i) {
            const auto &[name, dtype, shape, data] = ts[i];
            if (i) hdr += ",";
            hdr += "\"" + name + "\":{\"dtype\":\"" + dtype + "\",\"shape\":[";
            for (size_t s = 0; s < shape.size(); ++s) {
                if (s) hdr += ",";
                hdr += std::to_string(shape[s]);
            }
            hdr += "],\"data_offsets\":[" + std::to_string(off) + "," + std::to_string(off + data.size()) + "]}";
            off += data.size();
        }
        hdr += "}";
        uint64_t hl = hdr.size();
        std::ofstream f(path, std::ios::binary);
        f.write(reinterpret_cast<const char *>(&hl), 8);
        f.write(hdr.data(), long(hl));
        for (const auto &t : ts) f.write(reinterpret_cast<const char *>(std::get<3>(t).data()), long(std::get<3>(t).size()));
    };
    auto bf_bytes = [](size_t n, float val) {
        std::vector<uint8_t> out(n * 2);
        uint16_t b = f32_to_bf16(val);
        for (size_t i = 0; i < n; ++i) std::memcpy(&out[i * 2], &b, 2);
        return out;
    };
    auto f32_bytes = [](const std::vector<float> &v) {
        std::vector<uint8_t> out(v.size() * 4);
        std::memcpy(out.data(), v.data(), out.size());
        return out;
    };

    // 1. Create a minimal shared.pt with tr.0.attn.out_proj [5376, 7168] BF16 = 1.0
    const std::string shared_path = root + "/shared.pt";
    write_st(shared_path, {{"tr.0.attn.out_proj", "BF16", {5376, 7168}, bf_bytes(size_t(5376) * 7168, 1.0f)}});

    // 2. Create LoRA #1: ComfyUI DMD-style (out_proj rank 2 + alpha 4.0 -> scale 2.0; adaln_proj rank 2 + bias.diff; token_refiner.blocks.0.attn.out_proj rank 2)
    write_st(root + "/loras/dmd_test.safetensors", {
        {"diffusion_model.blocks.0.attn.out_proj.alpha", "F32", {}, f32_bytes({4.0f})},
        {"diffusion_model.blocks.0.attn.out_proj.lora_A.weight", "BF16", {2, 7168}, bf_bytes(size_t(2) * 7168, 0.5f)},
        {"diffusion_model.blocks.0.attn.out_proj.lora_B.weight", "BF16", {5376, 2}, bf_bytes(size_t(5376) * 2, 0.25f)},
        {"diffusion_model.blocks.0.adaln_proj.linear.alpha", "F32", {}, f32_bytes({2.0f})},
        {"diffusion_model.blocks.0.adaln_proj.linear.lora_A.weight", "F32", {2, 8}, f32_bytes(std::vector<float>(16, 1.0f))},
        {"diffusion_model.blocks.0.adaln_proj.linear.lora_B.weight", "F32", {96768, 2}, f32_bytes(std::vector<float>(size_t(96768) * 2, 0.5f))},
        {"diffusion_model.blocks.0.adaln_proj.linear.bias.diff", "F32", {96768}, f32_bytes(std::vector<float>(96768, 0.25f))},
        {"diffusion_model.final_layer.adaln_proj.linear.bias.diff", "F32", {10752}, f32_bytes(std::vector<float>(10752, 0.75f))},
        {"diffusion_model.token_refiner.blocks.0.attn.out_proj.alpha", "F32", {}, f32_bytes({2.0f})},
        {"diffusion_model.token_refiner.blocks.0.attn.out_proj.lora_A.weight", "BF16", {2, 7168}, bf_bytes(size_t(2) * 7168, 0.5f)},
        {"diffusion_model.token_refiner.blocks.0.attn.out_proj.lora_B.weight", "BF16", {5376, 2}, bf_bytes(size_t(5376) * 2, 0.5f)},
    });

    // 3. Create LoRA #2: Diffusers-style (to_k rank 2 + ff.net.0.proj half-swap rank 1)
    {
        std::vector<uint8_t> b_fc1(size_t(28672) * 1 * 2, 0);
        uint16_t two = f32_to_bf16(2.0f);
        // Set row 0 (first half in diffusers -> should swap to row 14336!)
        std::memcpy(&b_fc1[0], &two, 2);
        write_st(root + "/loras/diff_test.safetensors", {
            {"transformer_blocks.0.attn.to_k.lora_A.weight", "BF16", {2, 5376}, bf_bytes(size_t(2) * 5376, 0.25f)},
            {"transformer_blocks.0.attn.to_k.lora_B.weight", "BF16", {7168, 2}, bf_bytes(size_t(7168) * 2, 1.0f)},
            {"transformer_blocks.0.ff.net.0.proj.lora_A.weight", "BF16", {1, 5376}, bf_bytes(size_t(1) * 5376, 1.0f)},
            {"transformer_blocks.0.ff.net.0.proj.lora_B.weight", "BF16", {28672, 1}, b_fc1},
        });
    }

    std::vector<std::vector<uint16_t>> adaln_w(kVideoLoraLayers, std::vector<uint16_t>(size_t(96768) * 8, f32_to_bf16(1.0f)));
    std::vector<std::vector<uint16_t>> adaln_b(kVideoLoraLayers, std::vector<uint16_t>(96768, f32_to_bf16(2.0f)));
    std::vector<uint16_t> fin_w(size_t(10752) * 8, f32_to_bf16(1.0f));
    std::vector<uint16_t> fin_b(10752, f32_to_bf16(3.0f));
    VideoLoraBase base;
    base.shared_path = shared_path;
    base.adaln_w = &adaln_w;
    base.adaln_b = &adaln_b;
    base.final_adaln_w = &fin_w;
    base.final_adaln_b = &fin_b;

    VideoLoraManager mgr(root + "/loras", base, 2);
    auto avail = mgr.available();
    CHECK(avail.size() == 2);

    // Stack BOTH LoRAs simultaneously!
    const auto &set = mgr.get({{"dmd_test", 1.0f}, {"diff_test", 0.5f}});
    CHECK(set.has_blocks && set.has_refiner && set.has_adaln);
    CHECK(set.block_active[0] && !set.block_active[1]);
    // Verify packed shapes match kernel contract (qkv=384, out=128, fc1=128, fc2=128)
    CHECK(set.block_ab[0][0].size() == size_t(384) * 5376);
    CHECK(set.block_ab[0][1].size() == size_t(21504) * 384);
    CHECK(set.block_ab[0][2].size() == size_t(128) * 7168);
    CHECK(set.block_ab[0][3].size() == size_t(5376) * 128);
    CHECK(set.block_ab[0][4].size() == size_t(128) * 5376);
    CHECK(set.block_ab[0][5].size() == size_t(28672) * 128);
    // Verify out_proj B has scale (alpha/rank = 4/2 = 2.0) * 0.25 = 0.50 in first 2 cols, 0 in col 2..127
    CHECK(std::fabs(bf16_to_f32(set.block_ab[0][3][0]) - 0.5f) < 1e-2f);
    CHECK(bf16_to_f32(set.block_ab[0][3][2]) == 0.0f);
    // Verify diffusers to_k offset (rows 7168..14335) with scale 0.5 -> B[7168, 0] == 0.5, B[0, 0] == 0.0
    CHECK(bf16_to_f32(set.block_ab[0][1][0]) == 0.0f);
    CHECK(std::fabs(bf16_to_f32(set.block_ab[0][1][size_t(7168) * 384]) - 0.5f) < 1e-2f);
    // Verify diffusers fc1 SwiGLU half-swap: row 0 -> row 14336 with scale 0.5 * 2.0 = 1.0
    CHECK(bf16_to_f32(set.block_ab[0][5][0]) == 0.0f);
    CHECK(std::fabs(bf16_to_f32(set.block_ab[0][5][size_t(14336) * 128]) - 1.0f) < 1e-2f);
    // Verify AdaLN merge: base 1.0 + (2 * 0.5 * 1.0) = 2.0; bias 2.0 + 0.25 = 2.25; final_b 3.0 + 0.75 = 3.75
    CHECK(std::fabs(bf16_to_f32(set.adaln_w[0][0]) - 2.0f) < 1e-2f);
    CHECK(std::fabs(bf16_to_f32(set.adaln_b[0][0]) - 2.25f) < 1e-2f);
    CHECK(std::fabs(bf16_to_f32(set.final_adaln_b[0]) - 3.75f) < 1e-2f);
    // Verify token_refiner merge: base 1.0 + 2 * (0.5 * 0.5) = 1.5
    CHECK(set.refiner_weights.count("tr.0.attn.out_proj") == 1);
    CHECK(std::fabs(bf16_to_f32(set.refiner_weights.at("tr.0.attn.out_proj")[0]) - 1.5f) < 1e-2f);

    // 4. Stacked LoRA truncated SVD parity + cache eviction tests:
    //    (a) Fast low-rank oblique-projector path: qkv rank 384 + 16 = 400 -> 384, out rank 128 + 16 = 144 -> 128
    //    (b) General fallback path: out rank 128 + 64 = 192 -> 128 (d = 64 >= k/4)
    //    (c) Rank-deficient duplicate stack: out rank 128 + 128 = 256 -> 128 (exact rank 128, 2x output)
    {
        auto make_rand_bf16 = [](size_t rows, size_t cols, uint64_t seed, float scale) {
            std::vector<uint8_t> raw(rows * cols * 2);
            std::vector<float> f(rows * cols);
            uint64_t s = seed;
            auto next_u = [&]() -> float {
                s = s * 6364136223846793005ULL + 1442695040888963407ULL;
                return (float(int32_t(s >> 33)) / 1073741824.0f) - 1.0f;  // [-1, 1]
            };
            for (size_t i = 0; i < rows * cols; ++i) {
                uint16_t b = f32_to_bf16(next_u() * scale);
                std::memcpy(&raw[i * 2], &b, 2);
                f[i] = bf16_to_f32(b);
            }
            return std::make_pair(std::move(raw), std::move(f));
        };
        auto apply_ba = [](const std::vector<float> &B, const std::vector<float> &A, int out, int in, int r,
                           const std::vector<float> &x) {
            std::vector<double> mid(size_t(r), 0.0);
            for (int j = 0; j < r; ++j) {
                double s = 0.0;
                for (int c = 0; c < in; ++c) s += double(A[size_t(j) * in + c]) * double(x[size_t(c)]);
                mid[size_t(j)] = s;
            }
            std::vector<double> y(size_t(out), 0.0);
            for (int o = 0; o < out; ++o) {
                double s = 0.0;
                for (int j = 0; j < r; ++j) s += double(B[size_t(o) * r + j]) * mid[size_t(j)];
                y[size_t(o)] = s;
            }
            return y;
        };
        auto apply_bf16_ba = [](const std::vector<uint16_t> &B, const std::vector<uint16_t> &A, int out, int in, int r,
                                const std::vector<float> &x) {
            std::vector<double> mid(size_t(r), 0.0);
            for (int j = 0; j < r; ++j) {
                double s = 0.0;
                for (int c = 0; c < in; ++c) s += double(bf16_to_f32(A[size_t(j) * in + c])) * double(x[size_t(c)]);
                mid[size_t(j)] = s;
            }
            std::vector<double> y(size_t(out), 0.0);
            for (int o = 0; o < out; ++o) {
                double s = 0.0;
                for (int j = 0; j < r; ++j) s += double(bf16_to_f32(B[size_t(o) * r + j])) * mid[size_t(j)];
                y[size_t(o)] = s;
            }
            return y;
        };
        auto rel_l2 = [](const std::vector<double> &a, const std::vector<double> &b) {
            double num = 0.0, den = 0.0;
            for (size_t i = 0; i < a.size(); ++i) {
                double d = a[i] - b[i];
                num += d * d;
                den += b[i] * b[i];
            }
            return std::sqrt(num / std::max(den, 1e-30));
        };

        // Dominant LoRA: qkv rank 384 (scale ~0.2), out rank 128 (scale ~0.2)
        auto [qkv1_a_raw, qkv1_a] = make_rand_bf16(384, 5376, 101, 0.05f);
        auto [qkv1_b_raw, qkv1_b] = make_rand_bf16(21504, 384, 102, 0.2f);
        auto [out1_a_raw, out1_a] = make_rand_bf16(128, 7168, 103, 0.05f);
        auto [out1_b_raw, out1_b] = make_rand_bf16(5376, 128, 104, 0.2f);
        write_st(root + "/loras/svd_base.safetensors", {
            {"diffusion_model.blocks.0.attn.qkv_proj.lora_A.weight", "BF16", {384, 5376}, qkv1_a_raw},
            {"diffusion_model.blocks.0.attn.qkv_proj.lora_B.weight", "BF16", {21504, 384}, qkv1_b_raw},
            {"diffusion_model.blocks.0.attn.out_proj.lora_A.weight", "BF16", {128, 7168}, out1_a_raw},
            {"diffusion_model.blocks.0.attn.out_proj.lora_B.weight", "BF16", {5376, 128}, out1_b_raw},
        });

        // Small LoRA #2: qkv rank 16 + out rank 16 with tiny perturbation (so truncated rank 384/128 keeps >99.9% energy
        // and exercises fast low-rank oblique-projector path!)
        auto [qkv2_a_raw, qkv2_a] = make_rand_bf16(16, 5376, 201, 0.05f);
        auto [qkv2_b_raw, qkv2_b] = make_rand_bf16(21504, 16, 202, 0.005f);
        auto [out2_a_raw, out2_a] = make_rand_bf16(16, 7168, 203, 0.05f);
        auto [out2_b_raw, out2_b] = make_rand_bf16(5376, 16, 204, 0.005f);
        write_st(root + "/loras/svd_small.safetensors", {
            {"diffusion_model.blocks.0.attn.qkv_proj.lora_A.weight", "BF16", {16, 5376}, qkv2_a_raw},
            {"diffusion_model.blocks.0.attn.qkv_proj.lora_B.weight", "BF16", {21504, 16}, qkv2_b_raw},
            {"diffusion_model.blocks.0.attn.out_proj.lora_A.weight", "BF16", {16, 7168}, out2_a_raw},
            {"diffusion_model.blocks.0.attn.out_proj.lora_B.weight", "BF16", {5376, 16}, out2_b_raw},
        });

        // General-path LoRA #3: out rank 64 (128+64=192 -> 128, d=64 >= 128/4 forces general blocked GEMM path)
        // constructed in the exact span of out1_a[0..63] so true stacked rank is STILL 128 -> exact reconstruction!
        std::vector<uint8_t> out3_a_raw(size_t(64) * 7168 * 2);
        std::memcpy(out3_a_raw.data(), out1_a_raw.data(), out3_a_raw.size());
        auto [out3_b_raw, out3_b] = make_rand_bf16(5376, 64, 304, 0.15f);
        write_st(root + "/loras/svd_span64.safetensors", {
            {"diffusion_model.blocks.0.attn.out_proj.lora_A.weight", "BF16", {64, 7168}, out3_a_raw},
            {"diffusion_model.blocks.0.attn.out_proj.lora_B.weight", "BF16", {5376, 64}, out3_b_raw},
        });

        // Duplicate LoRA #4: exact copy of svd_base out_proj (rank 128+128=256 -> 128, rank-deficient!)
        write_st(root + "/loras/svd_dup.safetensors", {
            {"diffusion_model.blocks.0.attn.out_proj.lora_A.weight", "BF16", {128, 7168}, out1_a_raw},
            {"diffusion_model.blocks.0.attn.out_proj.lora_B.weight", "BF16", {5376, 128}, out1_b_raw},
        });

        // Independent small LoRA #5: full-rank 64 (128+64=192 -> 128, rA=192 > 128 and d=64 >= k/4 -> Step 7 general path!)
        auto [out5_a_raw, out5_a] = make_rand_bf16(64, 7168, 503, 0.05f);
        auto [out5_b_raw, out5_b] = make_rand_bf16(5376, 64, 504, 0.005f);
        write_st(root + "/loras/svd_ind64.safetensors", {
            {"diffusion_model.blocks.0.attn.out_proj.lora_A.weight", "BF16", {64, 7168}, out5_a_raw},
            {"diffusion_model.blocks.0.attn.out_proj.lora_B.weight", "BF16", {5376, 64}, out5_b_raw},
        });

        // Use cache_size=1 to verify evict-before-build across successive builds!
        VideoLoraManager mgr1(root + "/loras", base, 1);

        // (a) Fast low-rank projector path (400 -> 384 on qkv, 144 -> 128 on out)
        const double t_svd0 = now_s();
        const auto &set_fast = mgr1.get({{"svd_base", 1.0f}, {"svd_small", 1.0f}});
        const double fast_ms = (now_s() - t_svd0) * 1000.0;
        std::vector<float> x_qkv(5376), x_out(7168);
        for (size_t i = 0; i < x_qkv.size(); ++i) x_qkv[i] = std::sin(float(i) * 0.13f);
        for (size_t i = 0; i < x_out.size(); ++i) x_out[i] = std::cos(float(i) * 0.17f);
        auto y_qkv_1 = apply_ba(qkv1_b, qkv1_a, 21504, 5376, 384, x_qkv);
        auto y_qkv_2 = apply_ba(qkv2_b, qkv2_a, 21504, 5376, 16, x_qkv);
        for (size_t i = 0; i < y_qkv_1.size(); ++i) y_qkv_1[i] += y_qkv_2[i];
        auto y_qkv_trunc = apply_bf16_ba(set_fast.block_ab[0][1], set_fast.block_ab[0][0], 21504, 5376, 384, x_qkv);
        const double err_qkv = rel_l2(y_qkv_trunc, y_qkv_1);
        CHECK(err_qkv < 0.02);

        auto y_out_1 = apply_ba(out1_b, out1_a, 5376, 7168, 128, x_out);
        auto y_out_2 = apply_ba(out2_b, out2_a, 5376, 7168, 16, x_out);
        for (size_t i = 0; i < y_out_1.size(); ++i) y_out_1[i] += y_out_2[i];
        auto y_out_trunc = apply_bf16_ba(set_fast.block_ab[0][3], set_fast.block_ab[0][2], 5376, 7168, 128, x_out);
        const double err_out_fast = rel_l2(y_out_trunc, y_out_1);
        CHECK(err_out_fast < 0.02);

        // (b) General fallback path (128+64=192 -> 128, exact rank-128 ground truth!)
        // Also verifies cache_size=1 evicts set_fast before building set_gen.
        const auto &set_gen = mgr1.get({{"svd_base", 1.0f}, {"svd_span64", 1.0f}});
        auto y_gen_ref = apply_ba(out1_b, out1_a, 5376, 7168, 128, x_out);
        std::vector<float> out3_a(out1_a.begin(), out1_a.begin() + long(64) * 7168);
        auto y_gen_3 = apply_ba(out3_b, out3_a, 5376, 7168, 64, x_out);
        for (size_t i = 0; i < y_gen_ref.size(); ++i) y_gen_ref[i] += y_gen_3[i];
        auto y_gen_trunc = apply_bf16_ba(set_gen.block_ab[0][3], set_gen.block_ab[0][2], 5376, 7168, 128, x_out);
        const double err_gen = rel_l2(y_gen_trunc, y_gen_ref);
        CHECK(err_gen < 0.015);

        // (c) Rank-deficient duplicate stack (128+128=256 -> 128, exact 2x output)
        const auto &set_dup = mgr1.get({{"svd_base", 1.0f}, {"svd_dup", 1.0f}});
        auto y_dup_ref = apply_ba(out1_b, out1_a, 5376, 7168, 128, x_out);
        for (double &v : y_dup_ref) v *= 2.0;
        auto y_dup_trunc = apply_bf16_ba(set_dup.block_ab[0][3], set_dup.block_ab[0][2], 5376, 7168, 128, x_out);
        const double err_dup = rel_l2(y_dup_trunc, y_dup_ref);
        CHECK(err_dup < 0.015);

        // (d) Full-rank general fallback path (128+64=192 -> 128, rA=192 > 128, d=64 >= k/4)
        const auto &set_ind = mgr1.get({{"svd_base", 1.0f}, {"svd_ind64", 1.0f}});
        auto y_ind_ref = apply_ba(out1_b, out1_a, 5376, 7168, 128, x_out);
        auto y_ind_5 = apply_ba(out5_b, out5_a, 5376, 7168, 64, x_out);
        for (size_t i = 0; i < y_ind_ref.size(); ++i) y_ind_ref[i] += y_ind_5[i];
        auto y_ind_trunc = apply_bf16_ba(set_ind.block_ab[0][3], set_ind.block_ab[0][2], 5376, 7168, 128, x_out);
        const double err_ind = rel_l2(y_ind_trunc, y_ind_ref);
        CHECK(err_ind < 0.025);

        std::printf("VideoLoraManager SVD: 400->384+144->128 took %.1f ms (err qkv=%.4f out=%.4f span192=%.4f dup256=%.4f ind192=%.4f)\n",
                    fast_ms, err_qkv, err_out_fast, err_gen, err_dup, err_ind);
    }

    std::filesystem::remove_all(root);
    std::printf("VideoLoraManager: ComfyUI/DMD/Diffusers/stacking/SVD/AdaLN/refiner verified\n");
}

void test_ref2va_encoders_and_media_io() {
    using namespace axd;
    const auto root = std::filesystem::temp_directory_path() / ("axd_ref2va_enc_test_" + std::to_string(::getpid()));
    std::filesystem::remove_all(root);
    std::filesystem::create_directories(root / "axmodels");
    {
        std::ofstream f(root / "axdiffusion.json");
        f << R"({"arch":"minimax-h3-video"})";
    }
    {
        // Note: fake_npu.cpp Model::input_size/output_size returns 0 unless mocked or parsed from manifest?
        // Let's check what fake_npu.cpp provides: Model::input_names/output_names/input_size/output_size!
        std::ofstream f(root / "axmodels/manifest.json");
        f << R"({"models":[)"
             R"({"purpose":"audio-vae-encode","shape":"t 120","file":"audio_encode_3s.axmodel",)"
             R"("signature":{"input_names":["waveform"],"output_names":["latent"],)"
             R"("inputs":[[[1,1,96000],"FP32"]],"outputs":[[[1,32,120],"FP32"]]}},)"
             R"({"purpose":"audio-vae-encode","shape":"t 200","file":"audio_encode_5s.axmodel",)"
             R"("signature":{"input_names":["waveform"],"output_names":["latent"],)"
             R"("inputs":[[[1,1,160000],"FP32"]],"outputs":[[[1,32,200],"FP32"]]}},)"
             R"({"purpose":"video-vae-encode","shape":"t17 tile 256","file":"video_encode_t17_tile256.axmodel",)"
             R"("signature":{"input_names":["pixels"],"output_names":["latent"],)"
             R"("inputs":[[[1,3,17,256,256],"FP32"]],"outputs":[[[1,24,5,16,16],"FP32"]]}}]})";
    }

    // 1. Test native WAV write + load_audio round-trip (32 kHz stereo + mono upmix + bytes decode)
    {
        Audio src;
        src.sample_rate = 32000;
        src.channels = 2;
        src.samples.resize(3200 * 2);
        for (size_t i = 0; i < 3200; ++i) {
            src.samples[i * 2 + 0] = 0.5f * std::sin(2.0f * 3.1415926f * 440.0f * float(i) / 32000.0f);
            src.samples[i * 2 + 1] = -0.25f * std::cos(2.0f * 3.1415926f * 880.0f * float(i) / 32000.0f);
        }
        const std::string wav_path = (root / "test.wav").string();
        CHECK(write_wav(wav_path, src));
        auto loaded = load_audio(wav_path, 32000, 2);
        CHECK(loaded.sample_rate == 32000 && loaded.channels == 2 && loaded.samples.size() == src.samples.size());
        float max_err = 0.0f;
        for (size_t i = 0; i < src.samples.size(); ++i)
            max_err = std::max(max_err, std::fabs(loaded.samples[i] - src.samples[i]));
        CHECK(max_err < 1e-4f);  // 16-bit PCM quantization bound

        std::ifstream wf(wav_path, std::ios::binary);
        std::string raw((std::istreambuf_iterator<char>(wf)), std::istreambuf_iterator<char>());
        auto from_bytes = decode_audio_bytes(raw, ".wav", 32000, 2);
        CHECK(from_bytes.samples.size() == loaded.samples.size());
    }

    // 1b. Test AudioVaeEncoder (tier selection t=120 vs t=200, stereo [32,2,T], long chunking)
    //     and VideoVaeEncoder (t17 tile 256, 73f -> 22 latent frames, spatial tiling & blending)
    {
        ModelDir enc_dir(root.string());
        CHECK(AudioVaeEncoder::available(enc_dir));
        CHECK(VideoVaeEncoder::available(enc_dir));
        g_fake_model_io_fn = [](const std::string &path) -> FakeModelIO {
            if (path.find("audio_encode_3s") != std::string::npos)
                return {{{"waveform", size_t(96000) * 4}}, {{"latent", size_t(32) * 120 * 4}}};
            if (path.find("audio_encode_5s") != std::string::npos)
                return {{{"waveform", size_t(160000) * 4}}, {{"latent", size_t(32) * 200 * 4}}};
            if (path.find("video_encode_t17_tile256") != std::string::npos)
                return {{{"pixels", size_t(3) * 17 * 256 * 256 * 4}}, {{"latent", size_t(24) * 5 * 16 * 16 * 4}}};
            return {};
        };
        int audio_3s_calls = 0, audio_5s_calls = 0, vid_tile_calls = 0;
        g_fake_kernel_fn = [&](const std::string &path, const Bindings &in, const Bindings &out) {
            if (path.find("audio_encode_") != std::string::npos) {
                const bool is5 = path.find("5s") != std::string::npos;
                if (is5) ++audio_5s_calls;
                else ++audio_3s_calls;
                const int T = is5 ? 200 : 120;
                const auto *wav = static_cast<const float *>(in.at("waveform").ptr);
                auto *lat = static_cast<float *>(out.at("latent").ptr);
                // Deterministic reduction: channel c at frame t = mean(wav[t*800..(t+1)*800]) + 0.01 * c
                for (int t = 0; t < T; ++t) {
                    float m = 0.0f;
                    for (int k = 0; k < 800; ++k) m += wav[size_t(t) * 800 + size_t(k)];
                    m /= 800.0f;
                    for (int c = 0; c < 32; ++c) lat[size_t(c) * size_t(T) + size_t(t)] = m + 0.01f * float(c);
                }
            } else if (path.find("video_encode_t17_tile256") != std::string::npos) {
                ++vid_tile_calls;
                const auto *px = static_cast<const float *>(in.at("pixels").ptr);
                auto *lat = static_cast<float *>(out.at("latent").ptr);
                // Sample [c%3, min(t*4, 16), y*16, x*16] into [24, 5, 16, 16]
                for (int c = 0; c < 24; ++c)
                    for (int t = 0; t < 5; ++t) {
                        const int st = std::min(t * 4, 16);
                        for (int y = 0; y < 16; ++y)
                            for (int x = 0; x < 16; ++x) {
                                const float v = px[(((size_t(c % 3) * 17 + size_t(st)) * 256 + size_t(y * 16)) * 256) +
                                                   size_t(x * 16)];
                                lat[(((size_t(c) * 5 + size_t(t)) * 16 + size_t(y)) * 16) + size_t(x)] = v;
                            }
                    }
            }
        };

        AudioVaeEncoder aenc(enc_dir);
        CHECK((aenc.tiers() == std::vector<int>{120, 200}));
        // 2.0s stereo audio -> picks t=120 tier (2 calls: L and R), outputs [32, 2, 80]
        Audio a2;
        a2.sample_rate = 32000;
        a2.channels = 2;
        a2.samples.resize(size_t(64000) * 2);
        for (size_t i = 0; i < 64000; ++i) {
            a2.samples[i * 2 + 0] = 0.25f;
            a2.samples[i * 2 + 1] = -0.50f;
        }
        int out_t = 0;
        auto alat = aenc.encode(a2, out_t);
        CHECK(out_t == 80 && audio_3s_calls == 2 && audio_5s_calls == 0);
        CHECK(alat.size() == size_t(32) * 2 * 80);
        CHECK(std::fabs(alat[(size_t(5) * 2 + 0) * 80 + 10] - (0.25f + 0.05f)) < 1e-5f);
        CHECK(std::fabs(alat[(size_t(5) * 2 + 1) * 80 + 10] - (-0.50f + 0.05f)) < 1e-5f);

        // 4.0s stereo audio -> picks t=200 tier
        Audio a4;
        a4.sample_rate = 32000;
        a4.channels = 2;
        a4.samples.assign(size_t(128000) * 2, 0.1f);
        int out_t4 = 0;
        auto alat4 = aenc.encode(a4, out_t4);
        CHECK(out_t4 == 160 && audio_5s_calls == 2);
        CHECK(alat4.size() == size_t(32) * 2 * 160);

        // 6.0s stereo audio (T=240 > max tier 200) -> chunked smoothly into [32, 2, 240]
        Audio a6;
        a6.sample_rate = 32000;
        a6.channels = 2;
        a6.samples.assign(size_t(192000) * 2, 0.3f);
        int out_t6 = 0;
        auto alat6 = aenc.encode(a6, out_t6);
        CHECK(out_t6 == 240 && alat6.size() == size_t(32) * 2 * 240);
        CHECK(std::fabs(alat6[(size_t(0) * 2 + 0) * 240 + 239] - 0.3f) < 1e-5f);

        // VideoVaeEncoder: 73 frames at 512x256 -> 5 clips (ceil(73/17)=5), 1x3=3 tiles/clip -> 15 calls, out [24,22,16,32]
        VideoVaeEncoder venc(enc_dir);
        std::vector<Image> vframes(73);
        for (int fi = 0; fi < 73; ++fi) {
            vframes[size_t(fi)].width = 512;
            vframes[size_t(fi)].height = 256;
            vframes[size_t(fi)].rgb.assign(size_t(512) * 256 * 3, uint8_t(fi * 3));
        }
        int vt = 0, vh = 0, vw = 0;
        auto vlat = venc.encode(vframes, vt, vh, vw);
        CHECK(vt == 22 && vh == 16 && vw == 32);
        CHECK(vlat.size() == size_t(24) * 22 * 16 * 32);
        CHECK(vid_tile_calls == 5 * 3);
        // Frame 0 red pixel = 0 -> (0 - 0.485)/0.229; check latent[0, 0, 0, 0]
        CHECK(std::fabs(vlat[0] - ((0.0f - 0.485f) / 0.229f)) < 1e-4f);
        // Clip 1 frame 0 (abs frame 17) maps to latent t=5: pixel = 51/255
        const float want_t5 = ((51.0f / 255.0f) - 0.485f) / 0.229f;
        CHECK(std::fabs(vlat[(size_t(0) * 22 + 5) * 16 * 32 + 0] - want_t5) < 1e-4f);

        // Also verify dynamic tile=128 (without manifest signature, inferred from compiled input bytes + proportional 32px overlap)
        {
            const auto root128 = root / "tile128";
            std::filesystem::create_directories(root128 / "axmodels");
            {
                std::ofstream f(root128 / "axdiffusion.json");
                f << R"({"arch":"minimax-h3-video"})";
            }
            {
                std::ofstream f(root128 / "axmodels/manifest.json");
                f << R"({"models":[{"purpose":"video-vae-encode","shape":"t17","file":"video_encode_t17_tile128.axmodel"}]})";
            }
            int tile128_calls = 0;
            g_fake_model_io_fn = [](const std::string &path) -> FakeModelIO {
                if (path.find("tile128") != std::string::npos)
                    return {{{"pixels", size_t(3) * 17 * 128 * 128 * 4}}, {{"latent", size_t(24) * 5 * 8 * 8 * 4}}};
                return {};
            };
            g_fake_kernel_fn = [&](const std::string &path, const Bindings &in, const Bindings &out) {
                if (path.find("tile128") != std::string::npos) {
                    ++tile128_calls;
                    const auto *px = static_cast<const float *>(in.at("pixels").ptr);
                    auto *lat = static_cast<float *>(out.at("latent").ptr);
                    for (int c = 0; c < 24; ++c)
                        for (int t = 0; t < 5; ++t) {
                            const int st = std::min(t * 4, 16);
                            for (int y = 0; y < 8; ++y)
                                for (int x = 0; x < 8; ++x)
                                    lat[(((size_t(c) * 5 + size_t(t)) * 8 + size_t(y)) * 8) + size_t(x)] =
                                        px[(((size_t(c % 3) * 17 + size_t(st)) * 128 + size_t(y * 16)) * 128) +
                                           size_t(x * 16)];
                        }
                }
            };
            ModelDir dir128(root128.string());
            VideoVaeEncoder venc128(dir128);
            CHECK(venc128.clip_length() == 17 && venc128.tile_height() == 128 && venc128.tile_width() == 128);
            // 17 frames at 864x480 -> 1 clip, proportional 32px overlap -> 5x9 = 45 tiles, out [24, 2, 30, 54]
            std::vector<Image> f480(17);
            for (int fi = 0; fi < 17; ++fi) {
                f480[size_t(fi)].width = 864;
                f480[size_t(fi)].height = 480;
                f480[size_t(fi)].rgb.assign(size_t(864) * 480 * 3, uint8_t(64));
            }
            int vt128 = 0, vh128 = 0, vw128 = 0;
            auto vlat128 = venc128.encode(f480, vt128, vh128, vw128);
            CHECK(vt128 == 2 && vh128 == 30 && vw128 == 54 && tile128_calls == 45);
            const float want64 = ((64.0f / 255.0f) - 0.485f) / 0.229f;
            CHECK(std::fabs(vlat128[0] - want64) < 1e-4f);
            CHECK(std::fabs(vlat128[(size_t(0) * 2 + 1) * 30 * 54 + 29 * 54 + 53] - want64) < 1e-4f);
        }

        g_fake_kernel_fn = nullptr;
        g_fake_model_io_fn = nullptr;
    }

    // 2. Test VideoDit::run_ref with mixed image + video_audio + audio (4-timestep AdaLN override!)
    {
        const auto droot = root / "dit_ref";
        std::filesystem::create_directories(droot / "axmodels");
        {
            std::ofstream f(droot / "axdiffusion.json");
            f << R"({"arch":"minimax-h3-video"})";
        }
        {
            std::ofstream f(droot / "axmodels/manifest.json");
            f << R"({"models":[)"
                 R"({"purpose":"dit-refiner","shape":"64","file":"ref.axmodel"},)"
                 R"({"purpose":"dit-refiner-norm","shape":"64","file":"ref_norm.axmodel"},)"
                 R"({"purpose":"dit-stream-qkv","shape":"kv 512 lora","file":"stream_qkv.axmodel"},)"
                 R"({"purpose":"dit-stream-attention","shape":"kv 512 lora","file":"stream_attn.axmodel"},)"
                 R"({"purpose":"dit-stream-mlp","shape":"lora","file":"stream_mlp.axmodel"},)"
                 R"({"purpose":"dit-stream-final","shape":"tile 512","file":"stream_final.axmodel"}]})";
        }
        ModelDir dir(droot.string());
        VideoDitWeights w;
        w.fp8 = true;
        w.video_w.assign(size_t(kDitHidden) * vhost::kPatchDim, 0.01f);
        w.video_b.assign(kDitHidden, 0.0f);
        w.audio_w.assign(size_t(kDitHidden) * vhost::kAudioPatchDim, 0.02f);
        w.audio_b.assign(kDitHidden, 0.0f);
        w.t_table.assign(size_t(1025) * 8, 0.0f);
        for (int r = 0; r < 1024; ++r) w.t_table[size_t(r) * 8] = float(r) / 1024.0f;
        w.t_table[size_t(1024) * 8] = 5.0f;  // distinct at t=1.0 vs t=0.999 well above BF16 ULP
        w.rope_inv_freq.assign(16, 0.1f);
        w.adaln_w.resize(kDitLayers);
        w.adaln_b.resize(kDitLayers);
        for (int l = 0; l < kDitLayers; ++l) {
            w.adaln_w[size_t(l)].assign(size_t(18) * kDitHidden * 8, f32_to_bf16(0.0f));
            for (size_t r = 0; r < size_t(18) * kDitHidden; ++r)
                w.adaln_w[size_t(l)][r * 8] = f32_to_bf16(10.0f);
            w.adaln_b[size_t(l)].assign(size_t(18) * kDitHidden, f32_to_bf16(0.0f));
        }
        w.final_adaln_w.assign(size_t(2) * kDitHidden * 8, f32_to_bf16(0.0f));
        w.final_adaln_b.assign(size_t(2) * kDitHidden, f32_to_bf16(0.0f));
        const std::vector<float> dummy(64, 0.1f);
        w.shared = std::make_unique<TensorBank>("ref-dit-shared");
        for (const char *n : {"final.norm", "final.video_out.w", "final.video_out.b", "final.audio_out.w",
                              "final.audio_out.b"})
            w.shared->add(n, dummy.data(), dummy.size() * 4);
        w.shared->materialize();
        w.blocks = std::make_unique<TensorBank>("ref-dit-blocks");
        static const char *kNames[] = {"norm1",       "norm2",       "qkv.codes",   "qkv.scales",  "qkv.lora_A",
                                       "qkv.lora_B",  "q_norm",      "k_norm",      "out.codes",   "out.scales",
                                       "out.lora_A",  "out.lora_B",  "fc1.codes",   "fc1.scales",  "fc1.lora_A",
                                       "fc1.lora_B",  "fc2.codes",   "fc2.scales",  "fc2.lora_A",  "fc2.lora_B"};
        for (int l = 0; l < kDitLayers; ++l)
            for (const char *n : kNames)
                w.blocks->add("b" + std::to_string(l) + "." + n, dummy.data(), dummy.size() * 4);
        w.blocks->materialize();

        bool saw_step1_override = false;
        g_fake_kernel_fn = [&](const std::string &path, const Bindings &in, const Bindings &out) {
            if (path.find("stream_qkv") != std::string::npos) {
                const auto *shift = static_cast<const uint16_t *>(in.at("shift_msa").ptr);
                // On step 1 (tv != ta): slot 2 tag 0 evaluates at t=0.999 (~10*0.999 = ~10),
                // while slot 2 tag 2 is overridden to t=1.0 (10*5.0 = 50.0)!
                const float s2_t0 = bf16_to_f32(shift[size_t(2 * 3 + 0) * kDitHidden]);
                const float s2_t2 = bf16_to_f32(shift[size_t(2 * 3 + 2) * kDitHidden]);
                if (std::fabs(s2_t0 - 10.0f) < 0.5f && std::fabs(s2_t2 - 50.0f) < 0.5f)
                    saw_step1_override = true;
            } else if (path.find("stream_mlp") != std::string::npos) {
                std::memset(out.at("output").ptr, 0, out.at("output").size);
            } else if (path.find("stream_final") != std::string::npos) {
                std::memset(out.at("video_output").ptr, 0, out.at("video_output").size);
                std::memset(out.at("audio_output").ptr, 0, out.at("audio_output").size);
            }
        };

        VideoDit dit(dir, w);
        auto g = vhost::video_geometry_frames(5, 64, 64);  // latent_t=2, latent_h=4, latent_w=4 -> vrows=8, arows=16
        const std::vector<vhost::RefBlockSpec> refs = {
            {vhost::Layout::RefKind::image, 1, 4, 4, 0},
            {vhost::Layout::RefKind::video_audio, 2, 4, 4, 3},
            {vhost::Layout::RefKind::audio, 0, 0, 0, 2},
        };
        const int text_rows = 4;
        const std::vector<uint16_t> text_hidden(size_t(text_rows) * kDitTextDim, 0);
        const std::vector<uint16_t> refined(size_t(text_rows) * kDitHidden, f32_to_bf16(0.1f));
        const std::vector<int32_t> text_tags(size_t(text_rows), 1);
        const std::vector<float> cond_v(size_t(4 + 8) * vhost::kPatchDim, 0.25f);
        const std::vector<float> cond_a(size_t(6 + 4) * vhost::kAudioPatchDim, -0.25f);
        std::vector<float> vr(size_t(g.video_rows) * vhost::kPatchDim, 0.5f);
        std::vector<float> ar(size_t(g.audio_rows) * vhost::kAudioPatchDim, -0.5f);
        VideoDit::Timing dt;
        auto res = dit.run_ref(text_hidden, text_rows, g, refs, text_tags, cond_v, cond_a, vr, ar, 4, true, dt,
                               nullptr, "denoise", &refined, 2);
        CHECK(res.used == 4 + (4 + 6 + 8 + 4) + 16 + 8);
        CHECK(res.executed_steps == 2);
        CHECK(saw_step1_override);
        g_fake_kernel_fn = nullptr;
    }

    std::filesystem::remove_all(root);
    std::printf("Ref2VA media_io & VideoDit::run_ref (4-timestep AdaLN override): verified\n");
}
}  // namespace

int main() {
    try {
        test_arena();
        test_streamer();
        test_bank_in_arena();
        test_video_dit_lockstep_and_stop_step(true);
        test_video_dit_lockstep_and_stop_step(false);
        test_sol_vae_long_shots_and_tiling();
        test_video_lora_manager();
        test_ref2va_encoders_and_media_io();
    } catch (const std::exception &e) {
        std::fprintf(stderr, "unexpected exception: %s\n", e.what());
        return 2;
    }
    if (g_failures) {
        std::fprintf(stderr, "%d check(s) failed\n", g_failures);
        return 1;
    }
    std::printf("lowmem tests passed\n");
    return 0;
}
