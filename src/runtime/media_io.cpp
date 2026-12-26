#include "media_io.hpp"

#include <fcntl.h>
#include <signal.h>
#include <sys/wait.h>

#include <algorithm>
#include <cctype>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <unistd.h>
#include <fstream>
#include <regex>
#include <system_error>
#include <vector>

#include "common.hpp"
#include "stb_image_write.h"  // declarations only; the implementation lives in image_io.cpp

namespace axd {
namespace {

void put_u16(std::ostream &f, uint16_t v) {
    char b[2] = {char(v & 0xff), char((v >> 8) & 0xff)};
    f.write(b, sizeof(b));
}
void put_u32(std::ostream &f, uint32_t v) {
    char b[4] = {char(v & 0xff), char((v >> 8) & 0xff), char((v >> 16) & 0xff), char((v >> 24) & 0xff)};
    f.write(b, sizeof(b));
}
void put_tag(std::ostream &f, const char *tag) { f.write(tag, 4); }

void patch_u32(std::fstream &f, std::streampos pos, uint32_t v) {
    const std::streampos cur = f.tellp();
    f.seekp(pos);
    put_u32(f, v);
    f.seekp(cur);
}

std::string shell_quote(const std::string &s) {
    std::string out = "'";
    for (char c : s) {
        if (c == '\'') out += "'\\''";
        else out.push_back(c);
    }
    return out + "'";
}

bool command_exists(const std::string &exe) {
    const std::string cmd = "command -v " + shell_quote(exe) + " >/dev/null 2>&1";
    return std::system(cmd.c_str()) == 0;
}

std::string ffmpeg_executable() {
    const char *env = std::getenv("AXD_FFMPEG");
    if (env && (*env == '\0' || std::strcmp(env, "0") == 0 || std::strcmp(env, "none") == 0)) return {};
    if (!env) {  // an ffmpeg shipped next to this program wins over the one on PATH
        std::error_code ec;
        const auto self = std::filesystem::read_symlink("/proc/self/exe", ec);
        if (!ec) {
            const auto local = self.parent_path() / "ffmpeg";
            if (::access(local.c_str(), X_OK) == 0) return local.string();
        }
    }
    const std::string exe = env ? env : "ffmpeg";
    return command_exists(exe) ? exe : std::string();
}

// libx264 when this ffmpeg has it; otherwise its built-in MPEG-4 Part 2 encoder (some vendor
// ffmpeg builds ship without libx264, and asking for it makes ffmpeg exit before reading a frame).
std::string video_encoder_args(const std::string &ffmpeg) {
    static std::string cached_for, args;
    if (cached_for == ffmpeg && !args.empty()) return args;
    bool x264 = false;
    if (FILE *p = popen((shell_quote(ffmpeg) + " -hide_banner -encoders 2>/dev/null").c_str(), "r")) {
        char line[512];
        while (std::fgets(line, sizeof(line), p))
            if (std::strstr(line, " libx264 ")) x264 = true;
        pclose(p);
    }
    if (!x264) AXD_LOG("note: %s has no libx264; encoding MPEG-4 Part 2 video instead", ffmpeg.c_str());
    cached_for = ffmpeg;
    args = x264 ? "-c:v libx264 -preset medium -crf 18 -pix_fmt yuv420p " : "-c:v mpeg4 -q:v 2 -pix_fmt yuv420p ";
    return args;
}

// BT.601 limited-range RGB -> planar YUV 4:2:0 (what ffmpeg's default rgb24 -> yuv420p gives).
// Feeding ffmpeg yuv420p directly avoids its colour conversion, which some vendor builds get wrong.
void rgb_to_yuv420p(const uint8_t *rgb, int w, int h, std::vector<uint8_t> &out) {
    const size_t ys = size_t(w) * h, cs = ys / 4;
    out.resize(ys + 2 * cs);
    uint8_t *Y = out.data(), *U = Y + ys, *V = U + cs;
    for (int y = 0; y < h; ++y)
        for (int x = 0; x < w; ++x) {
            const uint8_t *p = rgb + (size_t(y) * w + x) * 3;
            Y[size_t(y) * w + x] = uint8_t(((66 * p[0] + 129 * p[1] + 25 * p[2] + 128) >> 8) + 16);
        }
    for (int y = 0; y < h; y += 2)
        for (int x = 0; x < w; x += 2) {
            int r = 0, g = 0, b = 0;
            for (int dy = 0; dy < 2; ++dy)
                for (int dx = 0; dx < 2; ++dx) {
                    const uint8_t *p = rgb + (size_t(y + dy) * w + x + dx) * 3;
                    r += p[0], g += p[1], b += p[2];
                }
            r = (r + 2) / 4, g = (g + 2) / 4, b = (b + 2) / 4;
            const size_t c = size_t(y / 2) * (w / 2) + x / 2;
            U[c] = uint8_t(((-38 * r - 74 * g + 112 * b + 128) >> 8) + 128);
            V[c] = uint8_t(((112 * r - 94 * g - 18 * b + 128) >> 8) + 128);
        }
}

std::string primary_stem(const std::string &path) {
    std::filesystem::path p(path);
    return (p.parent_path() / p.stem()).string();
}

bool write_wav_impl(const std::string &path, const Audio &audio) {
    if (audio.channels <= 0 || audio.sample_rate <= 0) return false;
    if (audio.samples.size() % size_t(audio.channels)) return false;
    std::error_code ec;
    const auto parent = std::filesystem::path(path).parent_path();
    if (!parent.empty()) std::filesystem::create_directories(parent, ec);
    if (ec) return false;

    std::ofstream f(path, std::ios::binary | std::ios::trunc);
    if (!f) return false;
    const uint64_t frames = audio.samples.size() / size_t(audio.channels);
    const uint32_t data_bytes = uint32_t(std::min<uint64_t>(frames * 2 * audio.channels, 0xfffffff0ull));
    put_tag(f, "RIFF");
    put_u32(f, 36 + data_bytes);
    put_tag(f, "WAVE");
    put_tag(f, "fmt ");
    put_u32(f, 16);
    put_u16(f, 1);  // PCM
    put_u16(f, uint16_t(audio.channels));
    put_u32(f, uint32_t(audio.sample_rate));
    put_u32(f, uint32_t(audio.sample_rate) * uint32_t(audio.channels) * 2);
    put_u16(f, uint16_t(audio.channels * 2));
    put_u16(f, 16);
    put_tag(f, "data");
    put_u32(f, data_bytes);
    const size_t words = data_bytes / 2;
    for (size_t i = 0; i < words; ++i) {
        float x = std::clamp(audio.samples[i], -1.0f, 1.0f);
        int v = int(std::lround(x * 32767.0f));
        put_u16(f, uint16_t(int16_t(std::clamp(v, -32768, 32767))));
    }
    return bool(f);
}

bool write_avi_impl(const std::string &path, const Video &video) {
    if (video.frames.empty()) return false;
    const int w = video.width > 0 ? video.width : video.frames.front().width;
    const int h = video.height > 0 ? video.height : video.frames.front().height;
    if (w <= 0 || h <= 0) return false;
    for (const auto &frame : video.frames)
        if (frame.width != w || frame.height != h || frame.rgb.size() != size_t(w) * h * 3) return false;
    const float fps = video.fps > 0 ? video.fps : 24.0f;
    const uint32_t frame_count = uint32_t(video.frames.size());

    // Encode every frame as JPEG so the fallback stays a compact "MJPG" AVI.
    struct JpegSink {
        std::vector<unsigned char> bytes;
    };
    auto collect = [](void *ctx, void *data, int size) {
        auto *s = static_cast<JpegSink *>(ctx);
        auto *p = static_cast<unsigned char *>(data);
        s->bytes.insert(s->bytes.end(), p, p + size);
    };
    std::vector<std::vector<unsigned char>> jpegs;
    jpegs.reserve(video.frames.size());
    uint32_t max_jpeg = 0;
    for (const auto &frame : video.frames) {
        JpegSink sink;
        if (!stbi_write_jpg_to_func(collect, &sink, w, h, 3, frame.rgb.data(), 92)) return false;
        max_jpeg = std::max(max_jpeg, uint32_t(sink.bytes.size()));
        jpegs.push_back(std::move(sink.bytes));
    }
    const uint32_t frame_bytes = std::max<uint32_t>(1, max_jpeg);

    std::error_code ec;
    const auto parent = std::filesystem::path(path).parent_path();
    if (!parent.empty()) std::filesystem::create_directories(parent, ec);
    if (ec) return false;
    std::fstream f(path, std::ios::binary | std::ios::in | std::ios::out | std::ios::trunc);
    if (!f) return false;

    put_tag(f, "RIFF");
    const std::streampos riff_size = f.tellp();
    put_u32(f, 0);
    put_tag(f, "AVI ");

    put_tag(f, "LIST");
    const std::streampos hdrl_size = f.tellp();
    put_u32(f, 0);
    const std::streampos hdrl_start = f.tellp();
    put_tag(f, "hdrl");
    put_tag(f, "avih");
    put_u32(f, 56);
    put_u32(f, uint32_t(std::lround(1000000.0 / double(fps))));
    put_u32(f, frame_bytes * uint32_t(std::max(1.0f, fps)));
    put_u32(f, 0);
    put_u32(f, 0);  // no index: readers build it while scanning movi
    put_u32(f, frame_count);
    put_u32(f, 0);
    put_u32(f, 1);
    put_u32(f, frame_bytes);
    put_u32(f, uint32_t(w));
    put_u32(f, uint32_t(h));
    for (int i = 0; i < 4; ++i) put_u32(f, 0);

    put_tag(f, "LIST");
    const std::streampos strl_size = f.tellp();
    put_u32(f, 0);
    const std::streampos strl_start = f.tellp();
    put_tag(f, "strl");
    put_tag(f, "strh");
    put_u32(f, 56);
    put_tag(f, "vids");
    put_tag(f, "MJPG");
    put_u32(f, 0);
    put_u16(f, 0);
    put_u16(f, 0);
    put_u32(f, 0);
    put_u32(f, 1);  // scale
    put_u32(f, uint32_t(std::max(1.0f, fps)));
    put_u32(f, 0);  // start
    put_u32(f, frame_count);
    put_u32(f, frame_bytes);
    put_u32(f, 0xffffffffu);
    put_u32(f, 0);
    put_u16(f, 0);
    put_u16(f, 0);
    put_u16(f, uint16_t(w));
    put_u16(f, uint16_t(h));

    put_tag(f, "strf");
    put_u32(f, 40);
    put_u32(f, 40);
    put_u32(f, uint32_t(w));
    put_u32(f, uint32_t(h));
    put_u16(f, 1);
    put_u16(f, 24);
    put_u32(f, 0x47504A4Du);  // 'MJPG'
    put_u32(f, frame_bytes);
    put_u32(f, 0);
    put_u32(f, 0);
    put_u32(f, 0);
    put_u32(f, 0);
    patch_u32(f, strl_size, uint32_t(f.tellp() - strl_start));
    patch_u32(f, hdrl_size, uint32_t(f.tellp() - hdrl_start));

    put_tag(f, "LIST");
    const std::streampos movi_size = f.tellp();
    put_u32(f, 0);
    const std::streampos movi_start = f.tellp();
    put_tag(f, "movi");
    for (const auto &jpeg : jpegs) {
        put_tag(f, "00dc");
        put_u32(f, uint32_t(jpeg.size()));
        f.write(reinterpret_cast<const char *>(jpeg.data()), std::streamsize(jpeg.size()));
        if (jpeg.size() & 1u) put_u16(f, 0);
    }
    patch_u32(f, movi_size, uint32_t(f.tellp() - movi_start));
    const auto end = f.tellp();
    patch_u32(f, riff_size, uint32_t(end - std::streampos(8)));
    f.flush();
    return bool(f);
}

}  // namespace

bool write_wav(const std::string &path, const Audio &audio) { return write_wav_impl(path, audio); }

bool write_avi(const std::string &path, const Video &video) { return write_avi_impl(path, video); }

std::string preferred_video_content_type() {
    static const std::string type = ffmpeg_executable().empty() ? "video/x-msvideo" : "video/mp4";
    return type;
}

MediaOutput write_video_media(const std::string &out_path, const Video &video, const Audio &audio) {
    MediaOutput out;
    out.requested = out_path;
    if (video.frames.empty()) fail("video has no decoded frames");

    const std::string ffmpeg = ffmpeg_executable();
    const std::string wav_tmp = primary_stem(out_path) + ".axd_audio.wav";
    if (!ffmpeg.empty()) {
        const bool have_audio = audio.channels > 0 && !audio.samples.empty();
        if (have_audio && !write_wav_impl(wav_tmp, audio)) {
            AXD_LOG("warning: could not write temporary WAV for ffmpeg muxing");
        }
        const bool use_audio = have_audio && std::filesystem::exists(wav_tmp);
        const int w = video.width > 0 ? video.width : video.frames.front().width;
        const int h = video.height > 0 ? video.height : video.frames.front().height;
        const float fps = video.fps > 0 ? video.fps : 24.0f;
        const bool yuv_in = w % 2 == 0 && h % 2 == 0;
        std::string cmd = shell_quote(ffmpeg) +
                          " -hide_banner -loglevel error -y -f rawvideo -pix_fmt " + (yuv_in ? "yuv420p" : "rgb24") + " -s " +
                          std::to_string(w) + "x" + std::to_string(h) + " -r " + std::to_string(fps) +
                          " -i pipe:0 ";
        if (use_audio) cmd += "-i " + shell_quote(wav_tmp) + " ";
        cmd += video_encoder_args(ffmpeg);
        if (use_audio) cmd += "-c:a aac -b:a 192k -shortest ";
        cmd += "-movflags +faststart " + shell_quote(out_path);
        // If ffmpeg exits early, writes to its pipe must fail with EPIPE (and fall back below)
        // instead of SIGPIPE killing the process after the whole generation.
        struct sigaction ign {}, prev {};
        ign.sa_handler = SIG_IGN;
        sigemptyset(&ign.sa_mask);
        sigaction(SIGPIPE, &ign, &prev);
        FILE *pipe = popen(cmd.c_str(), "w");
        bool ok = pipe != nullptr;
        if (pipe) {
            std::vector<uint8_t> yuv;
            for (const auto &frame : video.frames) {
                if (frame.width != w || frame.height != h) {
                    ok = false;
                    break;
                }
                const uint8_t *data = frame.rgb.data();
                size_t bytes = frame.rgb.size();
                if (yuv_in) {
                    rgb_to_yuv420p(frame.rgb.data(), w, h, yuv);
                    data = yuv.data(), bytes = yuv.size();
                }
                if (std::fwrite(data, 1, bytes, pipe) != bytes) {
                    ok = false;
                    break;
                }
            }
            const int rc = pclose(pipe);
            ok = ok && rc >= 0 && WIFEXITED(rc) && WEXITSTATUS(rc) == 0;
        }
        sigaction(SIGPIPE, &prev, nullptr);
        std::error_code ec;
        if (use_audio) std::filesystem::remove(wav_tmp, ec);
        if (ok && std::filesystem::exists(out_path)) {
            out.container = std::filesystem::path(out_path).extension().string();
            if (!out.container.empty() && out.container.front() == '.') out.container.erase(out.container.begin());
            out.files = {out_path};
            out.transcoded = true;
            return out;
        }
        std::filesystem::remove(out_path, ec);
        AXD_LOG("ffmpeg muxing failed; falling back to AVI + WAV");
    }

    const std::string stem = primary_stem(out_path);
    const std::string avi = stem + ".avi", wav = stem + ".wav";
    if (!write_avi_impl(avi, video)) fail("cannot write fallback AVI " + avi);
    out.files.push_back(avi);
    if (audio.channels > 0 && !audio.samples.empty()) {
        if (!write_wav_impl(wav, audio)) fail("cannot write fallback WAV " + wav);
        out.files.push_back(wav);
    }
    out.container = out.files.size() > 1 ? "avi+wav" : "avi";
    out.note = "ffmpeg not found or muxing failed; wrote MJPEG AVI and 16-bit PCM WAV";
    return out;
}

namespace {

uint16_t get_u16_le(const uint8_t *p) { return uint16_t(p[0]) | (uint16_t(p[1]) << 8); }
uint32_t get_u32_le(const uint8_t *p) {
    return uint32_t(p[0]) | (uint32_t(p[1]) << 8) | (uint32_t(p[2]) << 16) | (uint32_t(p[3]) << 24);
}

std::string ffprobe_executable(const std::string &ffmpeg) {
    if (!ffmpeg.empty()) {
        std::filesystem::path fp(ffmpeg);
        if (fp.has_parent_path()) {
            const auto sib = fp.parent_path() / "ffprobe";
            if (::access(sib.c_str(), X_OK) == 0) return sib.string();
        }
    }
    return command_exists("ffprobe") ? std::string("ffprobe") : std::string();
}

// Convert interleaved float32 audio to target_sample_rate / target_channels (linear resampler fallback).
Audio convert_audio_host(const Audio &in, int target_sr, int target_ch) {
    if (in.channels <= 0 || in.sample_rate <= 0) fail("audio has invalid sample_rate or channels");
    const size_t in_frames = in.samples.size() / size_t(in.channels);
    if (in_frames == 0) return {target_sr, target_ch, {}};
    if (in.sample_rate == target_sr && in.channels == target_ch) return in;

    // Step 1: channel map -> target_ch
    std::vector<float> ch_buf(in_frames * size_t(target_ch), 0.0f);
    for (size_t i = 0; i < in_frames; ++i) {
        if (in.channels == target_ch) {
            for (int c = 0; c < target_ch; ++c) ch_buf[i * size_t(target_ch) + c] = in.samples[i * size_t(in.channels) + c];
        } else if (in.channels == 1) {
            const float s = in.samples[i];
            for (int c = 0; c < target_ch; ++c) ch_buf[i * size_t(target_ch) + c] = s;
        } else if (target_ch == 1) {
            float acc = 0.0f;
            for (int c = 0; c < in.channels; ++c) acc += in.samples[i * size_t(in.channels) + c];
            ch_buf[i] = acc / float(in.channels);
        } else {
            for (int c = 0; c < target_ch; ++c)
                ch_buf[i * size_t(target_ch) + c] = in.samples[i * size_t(in.channels) + std::min(c, in.channels - 1)];
        }
    }
    if (in.sample_rate == target_sr) return {target_sr, target_ch, std::move(ch_buf)};

    // Step 2: linear resample to target_sr
    const size_t out_frames =
        std::max<size_t>(1, size_t(std::llround(double(in_frames) * double(target_sr) / double(in.sample_rate))));
    std::vector<float> out(out_frames * size_t(target_ch), 0.0f);
    const double ratio = double(in.sample_rate) / double(target_sr);
    for (size_t i = 0; i < out_frames; ++i) {
        const double pos = double(i) * ratio;
        const size_t i0 = std::min(in_frames - 1, size_t(std::floor(pos)));
        const size_t i1 = std::min(in_frames - 1, i0 + 1);
        const float frac = float(pos - double(i0));
        for (int c = 0; c < target_ch; ++c) {
            const float a = ch_buf[i0 * size_t(target_ch) + c];
            const float b = ch_buf[i1 * size_t(target_ch) + c];
            out[i * size_t(target_ch) + c] = a + frac * (b - a);
        }
    }
    return {target_sr, target_ch, std::move(out)};
}

// Parse PCM (16/24/32-bit int) or IEEE float32 RIFF/WAVE from a byte buffer.
bool parse_wav_bytes(const uint8_t *data, size_t size, Audio &out) {
    if (size < 44) return false;
    if (std::memcmp(data, "RIFF", 4) != 0 || std::memcmp(data + 8, "WAVE", 4) != 0) return false;
    uint16_t fmt_tag = 0, channels = 0, bits_per_sample = 0;
    uint32_t sample_rate = 0;
    bool have_fmt = false;
    const uint8_t *pcm = nullptr;
    size_t pcm_bytes = 0;
    size_t pos = 12;
    while (pos + 8 <= size) {
        const uint8_t *id = data + pos;
        const uint32_t chunk_sz = get_u32_le(data + pos + 4);
        pos += 8;
        if (pos > size) break;
        const size_t avail = std::min<size_t>(chunk_sz, size - pos);
        if (std::memcmp(id, "fmt ", 4) == 0 && avail >= 16) {
            fmt_tag = get_u16_le(data + pos);
            channels = get_u16_le(data + pos + 2);
            sample_rate = get_u32_le(data + pos + 4);
            bits_per_sample = get_u16_le(data + pos + 14);
            if (fmt_tag == 0xFFFE && avail >= 40) {  // WAVE_FORMAT_EXTENSIBLE: subformat tag in first 2 bytes of GUID
                fmt_tag = get_u16_le(data + pos + 24);
            }
            have_fmt = true;
        } else if (std::memcmp(id, "data", 4) == 0) {
            pcm = data + pos;
            pcm_bytes = avail;
        }
        pos += chunk_sz + (chunk_sz & 1u);
    }
    if (!have_fmt || !pcm || channels == 0 || sample_rate == 0) return false;
    const size_t bps = bits_per_sample / 8;
    if (bps == 0) return false;
    const size_t total_samples = pcm_bytes / bps;
    const size_t frames = total_samples / size_t(channels);
    const size_t count = frames * size_t(channels);
    out.sample_rate = int(sample_rate);
    out.channels = int(channels);
    out.samples.resize(count);
    if (fmt_tag == 1 && bits_per_sample == 16) {
        for (size_t i = 0; i < count; ++i) {
            const int16_t s = int16_t(get_u16_le(pcm + i * 2));
            out.samples[i] = std::clamp(float(s) / 32768.0f, -1.0f, 1.0f);
        }
        return true;
    }
    if (fmt_tag == 1 && bits_per_sample == 24) {
        for (size_t i = 0; i < count; ++i) {
            const uint8_t *p = pcm + i * 3;
            int32_t s = int32_t(p[0]) | (int32_t(p[1]) << 8) | (int32_t(p[2]) << 16);
            if (s & 0x800000) s |= int32_t(0xFF000000u);
            out.samples[i] = std::clamp(float(s) / 8388608.0f, -1.0f, 1.0f);
        }
        return true;
    }
    if (fmt_tag == 1 && bits_per_sample == 32) {
        for (size_t i = 0; i < count; ++i) {
            const int32_t s = int32_t(get_u32_le(pcm + i * 4));
            out.samples[i] = std::clamp(float(double(s) / 2147483648.0), -1.0f, 1.0f);
        }
        return true;
    }
    if (fmt_tag == 3 && bits_per_sample == 32) {
        for (size_t i = 0; i < count; ++i) {
            uint32_t bits = get_u32_le(pcm + i * 4);
            float f = 0.0f;
            std::memcpy(&f, &bits, 4);
            out.samples[i] = std::clamp(f, -1.0f, 1.0f);
        }
        return true;
    }
    return false;
}

bool read_pipe_all(const std::string &cmd, std::vector<uint8_t> &out) {
    out.clear();
    struct sigaction ign {}, prev {};
    ign.sa_handler = SIG_IGN;
    sigemptyset(&ign.sa_mask);
    sigaction(SIGPIPE, &ign, &prev);
    FILE *p = popen(cmd.c_str(), "r");
    bool ok = p != nullptr;
    if (p) {
        uint8_t buf[65536];
        size_t n = 0;
        while ((n = std::fread(buf, 1, sizeof(buf), p)) > 0) out.insert(out.end(), buf, buf + n);
        const int rc = pclose(p);
        ok = rc >= 0 && WIFEXITED(rc) && WEXITSTATUS(rc) == 0;
    }
    sigaction(SIGPIPE, &prev, nullptr);
    return ok;
}

bool decode_audio_via_ffmpeg(const std::string &ffmpeg, const std::string &path, int target_sr, int target_ch,
                             Audio &out, bool map_first_audio_only = false) {
    std::string cmd = shell_quote(ffmpeg) + " -hide_banner -loglevel error -i " + shell_quote(path);
    if (map_first_audio_only) cmd += " -map 0:a:0";
    cmd += " -vn -f f32le -acodec pcm_f32le -ar " + std::to_string(target_sr) + " -ac " + std::to_string(target_ch) +
           " pipe:1 2>/dev/null";
    std::vector<uint8_t> raw;
    if (!read_pipe_all(cmd, raw)) return false;
    const size_t frame_bytes = size_t(target_ch) * sizeof(float);
    const size_t frames = raw.size() / frame_bytes;
    if (frames == 0) return false;
    out.sample_rate = target_sr;
    out.channels = target_ch;
    out.samples.resize(frames * size_t(target_ch));
    std::memcpy(out.samples.data(), raw.data(), out.samples.size() * sizeof(float));
    for (float &v : out.samples) v = std::clamp(v, -1.0f, 1.0f);
    return true;
}

bool probe_video_size(const std::string &ffmpeg, const std::string &path, int &w, int &h) {
    w = h = 0;
    const std::string ffprobe = ffprobe_executable(ffmpeg);
    if (!ffprobe.empty()) {
        const std::string cmd = shell_quote(ffprobe) +
                                " -v error -select_streams v:0 -show_entries stream=width,height -of csv=s=x:p=0 " +
                                shell_quote(path) + " 2>/dev/null";
        std::vector<uint8_t> raw;
        if (read_pipe_all(cmd, raw) && !raw.empty()) {
            std::string s(raw.begin(), raw.end());
            int pw = 0, ph = 0;
            if (std::sscanf(s.c_str(), "%dx%d", &pw, &ph) == 2 && pw > 0 && ph > 0) {
                w = pw;
                h = ph;
                return true;
            }
        }
    }
    // Fallback: parse `Stream #0:... Video: ..., WxH` from `ffmpeg -i` stderr when ffprobe is absent.
    const std::string cmd = shell_quote(ffmpeg) + " -hide_banner -i " + shell_quote(path) + " 2>&1";
    std::vector<uint8_t> raw;
    read_pipe_all(cmd, raw);  // ffmpeg -i without output exits non-zero; parse stderr regardless
    const std::string text(raw.begin(), raw.end());
    static const std::regex re(R"(Video:[^\n]*?,\s*([0-9]{2,5})x([0-9]{2,5}))");
    std::smatch m;
    if (std::regex_search(text, m, re)) {
        w = std::stoi(m[1].str());
        h = std::stoi(m[2].str());
        return w > 0 && h > 0;
    }
    return false;
}

struct ScopedTempFile {
    std::string path;
    explicit ScopedTempFile(const std::string &bytes, const std::string &ext_hint) {
        std::string clean_ext;
        for (char c : ext_hint)
            if (std::isalnum(static_cast<unsigned char>(c)) || c == '.') clean_ext.push_back(c);
        if (clean_ext.empty() || clean_ext.front() != '.') clean_ext = ".bin";
        char tmpl[] = "/tmp/axd_media_XXXXXX";
        const int fd = ::mkstemp(tmpl);
        if (fd < 0) fail("cannot create temporary media file");
        ::close(fd);
        path = std::string(tmpl) + clean_ext;
        std::error_code ec;
        std::filesystem::rename(tmpl, path, ec);
        if (ec) {
            ::unlink(tmpl);
            fail("cannot rename temporary media file");
        }
        std::ofstream f(path, std::ios::binary | std::ios::trunc);
        if (!f.write(bytes.data(), std::streamsize(bytes.size()))) {
            std::filesystem::remove(path, ec);
            fail("cannot write temporary media file");
        }
    }
    ~ScopedTempFile() {
        if (!path.empty()) {
            std::error_code ec;
            std::filesystem::remove(path, ec);
        }
    }
};

}  // namespace

Audio load_audio(const std::string &path, int target_sample_rate, int target_channels) {
    if (target_sample_rate <= 0 || target_channels <= 0) fail("audio target sample_rate and channels must be positive");
    if (!std::filesystem::exists(path)) fail("audio file not found: " + path);

    // Fast path: native RIFF/WAVE reader (exact match or ffmpeg-less fallback).
    std::ifstream f(path, std::ios::binary);
    if (!f) fail("cannot open audio file: " + path);
    std::vector<uint8_t> bytes((std::istreambuf_iterator<char>(f)), std::istreambuf_iterator<char>());
    Audio wav;
    const bool is_wav = parse_wav_bytes(bytes.data(), bytes.size(), wav);
    if (is_wav && wav.sample_rate == target_sample_rate) {
        return convert_audio_host(wav, target_sample_rate, target_channels);
    }

    const std::string ffmpeg = ffmpeg_executable();
    if (!ffmpeg.empty()) {
        Audio dec;
        if (decode_audio_via_ffmpeg(ffmpeg, path, target_sample_rate, target_channels, dec)) return dec;
    }
    if (is_wav) return convert_audio_host(wav, target_sample_rate, target_channels);
    fail("cannot decode audio file " + path +
         (ffmpeg.empty() ? " (ffmpeg not found; only uncompressed WAV is supported without ffmpeg)" : ""));
}

Audio decode_audio_bytes(const std::string &bytes, const std::string &ext_hint, int target_sample_rate,
                         int target_channels) {
    if (bytes.empty()) fail("audio payload is empty");
    Audio wav;
    const bool is_wav = parse_wav_bytes(reinterpret_cast<const uint8_t *>(bytes.data()), bytes.size(), wav);
    if (is_wav && wav.sample_rate == target_sample_rate) {
        return convert_audio_host(wav, target_sample_rate, target_channels);
    }
    const std::string ffmpeg = ffmpeg_executable();
    if (!ffmpeg.empty()) {
        ScopedTempFile tmp(bytes, ext_hint.empty() ? ".wav" : ext_hint);
        Audio dec;
        if (decode_audio_via_ffmpeg(ffmpeg, tmp.path, target_sample_rate, target_channels, dec)) return dec;
    }
    if (is_wav) return convert_audio_host(wav, target_sample_rate, target_channels);
    fail("cannot decode audio bytes (provide WAV or ensure ffmpeg is installed)");
}

Video load_video(const std::string &path, int target_fps, bool load_audio_track, int max_frames) {
    if (target_fps <= 0) fail("video target_fps must be positive");
    if (!std::filesystem::exists(path)) fail("video file not found: " + path);
    const std::string ffmpeg = ffmpeg_executable();
    if (ffmpeg.empty()) fail("loading reference video " + path + " requires ffmpeg");

    int w = 0, h = 0;
    if (!probe_video_size(ffmpeg, path, w, h)) fail("cannot probe video dimensions from " + path);

    std::string cmd = shell_quote(ffmpeg) + " -hide_banner -loglevel error -i " + shell_quote(path) +
                      " -vf fps=" + std::to_string(target_fps);
    if (max_frames > 0) cmd += " -frames:v " + std::to_string(max_frames);
    cmd += " -f rawvideo -pix_fmt rgb24 pipe:1 2>/dev/null";
    std::vector<uint8_t> raw;
    if (!read_pipe_all(cmd, raw)) fail("ffmpeg failed to decode video frames from " + path);

    const size_t frame_bytes = size_t(w) * size_t(h) * 3;
    const size_t n_frames = frame_bytes ? raw.size() / frame_bytes : 0;
    if (n_frames == 0) fail("decoded 0 video frames from " + path);

    Video out;
    out.width = w;
    out.height = h;
    out.fps = float(target_fps);
    out.frames.resize(n_frames);
    for (size_t i = 0; i < n_frames; ++i) {
        auto &fr = out.frames[i];
        fr.width = w;
        fr.height = h;
        fr.rgb.assign(raw.begin() + std::ptrdiff_t(i * frame_bytes),
                      raw.begin() + std::ptrdiff_t((i + 1) * frame_bytes));
    }

    if (load_audio_track) {
        Audio embedded;
        if (decode_audio_via_ffmpeg(ffmpeg, path, 32000, 2, embedded, /*map_first_audio_only=*/true)) {
            out.audio = std::move(embedded);
        }
    }
    return out;
}

Video decode_video_bytes(const std::string &bytes, const std::string &ext_hint, int target_fps, bool load_audio_track,
                         int max_frames) {
    if (bytes.empty()) fail("video payload is empty");
    ScopedTempFile tmp(bytes, ext_hint.empty() ? ".mp4" : ext_hint);
    return load_video(tmp.path, target_fps, load_audio_track, max_frames);
}

}  // namespace axd
