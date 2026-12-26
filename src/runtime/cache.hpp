// Host-RAM SHA-256 hashing and bounded LRU cache (0 CMM, zero external dependencies).
// Used by H3VideoModel for prompt/vision embedding caching and keyframe/reference latent caching.
#pragma once

#include <array>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <list>
#include <map>
#include <memory>
#include <string>
#include <utility>
#include <vector>

#include "image_io.hpp"
#include "task.hpp"

namespace axd {

using Sha256Digest = std::array<uint8_t, 32>;

// FIPS 180-4 SHA-256 incremental hasher.
class Sha256 {
public:
    Sha256() { reset(); }

    void reset() {
        h_[0] = 0x6a09e667u;
        h_[1] = 0xbb67ae85u;
        h_[2] = 0x3c6ef372u;
        h_[3] = 0xa54ff53au;
        h_[4] = 0x510e527fu;
        h_[5] = 0x9b05688cu;
        h_[6] = 0x1f83d9abu;
        h_[7] = 0x5be0cd19u;
        total_bytes_ = 0;
        buf_len_ = 0;
    }

    void update(const void *data, size_t len) {
        const auto *p = static_cast<const uint8_t *>(data);
        total_bytes_ += len;
        if (buf_len_ > 0) {
            const size_t take = std::min(len, 64 - buf_len_);
            std::memcpy(buf_ + buf_len_, p, take);
            buf_len_ += take;
            p += take;
            len -= take;
            if (buf_len_ == 64) {
                compress(buf_);
                buf_len_ = 0;
            }
        }
        while (len >= 64) {
            compress(p);
            p += 64;
            len -= 64;
        }
        if (len > 0) {
            std::memcpy(buf_, p, len);
            buf_len_ = len;
        }
    }

    void update_u64(uint64_t v) {
        uint8_t le[8];
        for (int i = 0; i < 8; ++i) le[i] = uint8_t((v >> (8 * i)) & 0xFFu);
        update(le, 8);
    }

    void update_i32(int32_t v) { update_u64(uint64_t(uint32_t(v))); }

    // Length-prefixed byte slice / string so distinct concatenations never collide.
    void update_bytes(const void *data, size_t len) {
        update_u64(uint64_t(len));
        if (len > 0) update(data, len);
    }

    void update_str(const std::string &s) { update_bytes(s.data(), s.size()); }

    void update_image(const Image &img) {
        update_i32(img.width);
        update_i32(img.height);
        update_bytes(img.rgb.data(), img.rgb.size());
    }

    Sha256Digest final() {
        const uint64_t total_bits = total_bytes_ * 8;
        uint8_t pad = 0x80u;
        update(&pad, 1);
        uint8_t zero = 0;
        while (buf_len_ != 56) update(&zero, 1);
        uint8_t len_be[8];
        for (int i = 0; i < 8; ++i) len_be[i] = uint8_t((total_bits >> (56 - 8 * i)) & 0xFFu);
        update(len_be, 8);
        Sha256Digest out{};
        for (int i = 0; i < 8; ++i) {
            out[size_t(i) * 4 + 0] = uint8_t((h_[i] >> 24) & 0xFFu);
            out[size_t(i) * 4 + 1] = uint8_t((h_[i] >> 16) & 0xFFu);
            out[size_t(i) * 4 + 2] = uint8_t((h_[i] >> 8) & 0xFFu);
            out[size_t(i) * 4 + 3] = uint8_t(h_[i] & 0xFFu);
        }
        return out;
    }

    static std::string to_hex(const Sha256Digest &d) {
        static constexpr char kHex[] = "0123456789abcdef";
        std::string s(64, '0');
        for (size_t i = 0; i < 32; ++i) {
            s[i * 2] = kHex[d[i] >> 4];
            s[i * 2 + 1] = kHex[d[i] & 0x0Fu];
        }
        return s;
    }

private:
    static inline uint32_t rotr(uint32_t x, unsigned n) { return (x >> n) | (x << (32 - n)); }

    void compress(const uint8_t block[64]) {
        static constexpr uint32_t kK[64] = {
            0x428a2f98u, 0x71374491u, 0xb5c0fbcfu, 0xe9b5dba5u, 0x3956c25bu, 0x59f111f1u, 0x923f82a4u, 0xab1c5ed5u,
            0xd807aa98u, 0x12835b01u, 0x243185beu, 0x550c7dc3u, 0x72be5d74u, 0x80deb1feu, 0x9bdc06a7u, 0xc19bf174u,
            0xe49b69c1u, 0xefbe4786u, 0x0fc19dc6u, 0x240ca1ccu, 0x2de92c6fu, 0x4a7484aau, 0x5cb0a9dcu, 0x76f988dau,
            0x983e5152u, 0xa831c66du, 0xb00327c8u, 0xbf597fc7u, 0xc6e00bf3u, 0xd5a79147u, 0x06ca6351u, 0x14292967u,
            0x27b70a85u, 0x2e1b2138u, 0x4d2c6dfcu, 0x53380d13u, 0x650a7354u, 0x766a0abbu, 0x81c2c92eu, 0x92722c85u,
            0xa2bfe8a1u, 0xa81a664bu, 0xc24b8b70u, 0xc76c51a3u, 0xd192e819u, 0xd6990624u, 0xf40e3585u, 0x106aa070u,
            0x19a4c116u, 0x1e376c08u, 0x2748774cu, 0x34b0bcb5u, 0x391c0cb3u, 0x4ed8aa4au, 0x5b9cca4fu, 0x682e6ff3u,
            0x748f82eeu, 0x78a5636fu, 0x84c87814u, 0x8cc70208u, 0x90befffau, 0xa4506cebu, 0xbef9a3f7u, 0xc67178f2u,
        };
        uint32_t w[64];
        for (int i = 0; i < 16; ++i) {
            w[i] = (uint32_t(block[i * 4 + 0]) << 24) | (uint32_t(block[i * 4 + 1]) << 16) |
                   (uint32_t(block[i * 4 + 2]) << 8) | uint32_t(block[i * 4 + 3]);
        }
        for (int i = 16; i < 64; ++i) {
            const uint32_t s0 = rotr(w[i - 15], 7) ^ rotr(w[i - 15], 18) ^ (w[i - 15] >> 3);
            const uint32_t s1 = rotr(w[i - 2], 17) ^ rotr(w[i - 2], 19) ^ (w[i - 2] >> 10);
            w[i] = w[i - 16] + s0 + w[i - 7] + s1;
        }
        uint32_t a = h_[0], b = h_[1], c = h_[2], d = h_[3];
        uint32_t e = h_[4], f = h_[5], g = h_[6], h = h_[7];
        for (int i = 0; i < 64; ++i) {
            const uint32_t S1 = rotr(e, 6) ^ rotr(e, 11) ^ rotr(e, 25);
            const uint32_t ch = (e & f) ^ ((~e) & g);
            const uint32_t t1 = h + S1 + ch + kK[i] + w[i];
            const uint32_t S0 = rotr(a, 2) ^ rotr(a, 13) ^ rotr(a, 22);
            const uint32_t maj = (a & b) ^ (a & c) ^ (b & c);
            const uint32_t t2 = S0 + maj;
            h = g;
            g = f;
            f = e;
            e = d + t1;
            d = c;
            c = b;
            b = a;
            a = t1 + t2;
        }
        h_[0] += a;
        h_[1] += b;
        h_[2] += c;
        h_[3] += d;
        h_[4] += e;
        h_[5] += f;
        h_[6] += g;
        h_[7] += h;
    }

    uint32_t h_[8]{};
    uint64_t total_bytes_ = 0;
    uint8_t buf_[64]{};
    size_t buf_len_ = 0;
};

// Bounded host-RAM LRU cache returning immutable shared_ptr entries (zero-copy hits, eviction-safe).
template <typename Key, typename Value>
class LruCache {
public:
    explicit LruCache(size_t capacity = 8) : capacity_(capacity) {}

    std::shared_ptr<const Value> get(const Key &key) {
        auto it = index_.find(key);
        if (it == index_.end()) {
            ++misses_;
            return {};
        }
        order_.splice(order_.begin(), order_, it->second);
        ++hits_;
        return it->second->second;
    }

    std::shared_ptr<const Value> put(const Key &key, Value value) {
        auto ptr = std::make_shared<Value>(std::move(value));
        if (capacity_ == 0) return ptr;
        auto it = index_.find(key);
        if (it != index_.end()) {
            it->second->second = ptr;
            order_.splice(order_.begin(), order_, it->second);
            return ptr;
        }
        order_.emplace_front(key, ptr);
        index_[key] = order_.begin();
        while (order_.size() > capacity_) {
            index_.erase(order_.back().first);
            order_.pop_back();
        }
        return ptr;
    }

    void clear() {
        index_.clear();
        order_.clear();
    }

    size_t size() const { return order_.size(); }
    size_t capacity() const { return capacity_; }
    uint64_t hits() const { return hits_; }
    uint64_t misses() const { return misses_; }

private:
    using List = std::list<std::pair<Key, std::shared_ptr<Value>>>;
    size_t capacity_ = 8;
    List order_;
    std::map<Key, typename List::iterator> index_;
    uint64_t hits_ = 0;
    uint64_t misses_ = 0;
};

// Cache #1 key: SHA256(task, width, height, prompt, token_ids, token_tags, mm_types, prepared_images).
inline Sha256Digest video_text_cache_key(Task task, int width, int height, const std::string &prompt,
                                         const std::vector<int32_t> &token_ids,
                                         const std::vector<int32_t> &token_tags,
                                         const std::vector<int32_t> &mm_types,
                                         const std::vector<const Image *> &prepared_images) {
    Sha256 h;
    h.update_str("axd.video.text.v1");
    h.update_i32(int32_t(task));
    h.update_i32(width);
    h.update_i32(height);
    h.update_str(prompt);
    h.update_u64(uint64_t(token_ids.size()));
    for (int32_t id : token_ids) h.update_i32(id);
    h.update_u64(uint64_t(token_tags.size()));
    for (int32_t tag : token_tags) h.update_i32(tag);
    h.update_u64(uint64_t(mm_types.size()));
    for (int32_t m : mm_types) h.update_i32(m);
    h.update_u64(uint64_t(prepared_images.size()));
    for (const Image *img : prepared_images) h.update_image(*img);
    return h.final();
}

// Cache #2 key: SHA256(task, width, height, prepared_image_bytes).
inline Sha256Digest video_keyframe_cache_key(Task task, int width, int height, const Image &prepared_image) {
    Sha256 h;
    h.update_str("axd.video.keyframe.v1");
    h.update_i32(int32_t(task));
    h.update_i32(width);
    h.update_i32(height);
    h.update_image(prepared_image);
    return h.final();
}

// Cache key for encoded reference audio latent: SHA256(sample_rate, channels, float32 samples).
inline Sha256Digest ref_audio_cache_key(const Audio &audio) {
    Sha256 h;
    h.update_str("axd.video.ref_audio.v1");
    h.update_i32(audio.sample_rate);
    h.update_i32(audio.channels);
    h.update_bytes(audio.samples.data(), audio.samples.size() * sizeof(float));
    return h.final();
}

// Cache key for encoded reference video latent: SHA256(frame count, width, height, frame RGB bytes).
inline Sha256Digest ref_video_cache_key(const std::vector<Image> &frames) {
    Sha256 h;
    h.update_str("axd.video.ref_video.v1");
    h.update_u64(uint64_t(frames.size()));
    for (const auto &fr : frames) h.update_image(fr);
    return h.final();
}

}  // namespace axd
