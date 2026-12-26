// Video/audio delivery helpers.  H.264+AAC MP4 uses an external ffmpeg when
// available; otherwise the caller still receives a usable AVI and WAV pair.
#pragma once

#include <string>
#include <vector>

#include "task.hpp"

namespace axd {

struct MediaOutput {
    std::string requested;       // path passed by the caller
    std::string container;       // "mp4", "avi+wav", ...
    std::vector<std::string> files;  // files actually written, primary first
    bool transcoded = false;     // true when ffmpeg produced the requested file
    std::string note;
};

// Writes a 16-bit PCM RIFF/WAVE file. samples are interleaved float32.
bool write_wav(const std::string &path, const Audio &audio);

// Writes a Motion-JPEG ("MJPG") AVI (video only). The companion WAV carries audio.
bool write_avi(const std::string &path, const Video &video);

// Primary entry point. If ffmpeg is available (or AXD_FFMPEG names one), write
// exactly `out_path` as H.264/AAC MP4. Otherwise write `<stem>.avi` plus
// `<stem>.wav` and return both paths. Set AXD_FFMPEG=none to force fallback.
MediaOutput write_video_media(const std::string &out_path, const Video &video, const Audio &audio);

// Content type the next write_video_media call is expected to produce. Muxing can still
// fall back to AVI if ffmpeg is present but fails; callers with a written path should
// classify that path instead.
std::string preferred_video_content_type();

// Load a reference audio file (.wav/.mp3/.flac/...) as interleaved float32 samples at
// target_sample_rate (default 32 kHz) and target_channels (default stereo).
// Reads RIFF/WAVE natively when possible and uses ffmpeg for other formats/resampling.
Audio load_audio(const std::string &path, int target_sample_rate = 32000, int target_channels = 2);

// Decode reference audio from raw file bytes in memory (e.g. HTTP data URI / base64).
Audio decode_audio_bytes(const std::string &bytes, const std::string &ext_hint = ".wav",
                         int target_sample_rate = 32000, int target_channels = 2);

// Load a reference video file (.mp4/.avi/.mov/...) via ffmpeg into RGB24 frames at target_fps
// (default 24 fps), optionally extracting its embedded audio track at 32 kHz stereo float32
// into Video::audio.
Video load_video(const std::string &path, int target_fps = 24, bool load_audio_track = true,
                 int max_frames = 365);

// Decode reference video from raw file bytes in memory (e.g. HTTP data URI / base64).
Video decode_video_bytes(const std::string &bytes, const std::string &ext_hint = ".mp4",
                         int target_fps = 24, bool load_audio_track = true, int max_frames = 365);

}  // namespace axd
