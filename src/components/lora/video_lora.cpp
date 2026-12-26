#include "video_lora.hpp"

#include <dirent.h>
#include <fcntl.h>
#include <sys/stat.h>

#include <algorithm>
#include <atomic>
#include <cmath>
#include <cstring>
#include <regex>
#include <sstream>
#include <thread>
#include <tuple>

#include "common.hpp"
#include "safetensors.hpp"

namespace axd {

size_t video_lora_slot_bytes(int slot) {
    const int p = slot / 2;
    const bool is_b = (slot % 2) == 1;
    const size_t elems = is_b ? size_t(kVideoLoraOut[p]) * kVideoLoraRanks[p]
                              : size_t(kVideoLoraRanks[p]) * kVideoLoraIn[p];
    return elems * 2;  // BF16
}

namespace {

enum Proj { QKV = 0, OUT = 1, FC1 = 2, FC2 = 3 };
const char *const kProjName[4] = {"qkv", "out", "fc1", "fc2"};
const char *const kRefinerTensorName[4] = {"attn.qkv_proj", "attn.out_proj", "mlp.fc1", "mlp.fc2"};

constexpr int kAdalnRows = 96768;       // 18 * 5376
constexpr int kFinalAdalnRows = 10752;  // 2 * 5376
constexpr int kAdalnIn = 8;
constexpr unsigned kMaxBuildThreads = 4;

// Lightweight view into a memory-mapped safetensors tensor (or baked builtin block) — avoids materializing
// gigabytes of FP32 copies across all 50 layers simultaneously.
struct PieceView {
    int rank = 0;
    const TensorView *A = nullptr;  // [rank, in]
    const TensorView *B = nullptr;  // [rows, rank]
    int builtin_block = -1;         // >= 0: read <proj>.lora_{A,B} lazily from base_.builtin_block_paths[builtin_block]
    Proj builtin_proj = QKV;
    int row_offset = 0;
    bool swap_halves = false;
    float scale = 1.f;
};

struct Target {
    bool refiner = false;
    int index = 0;
    Proj proj = QKV;
    bool operator<(const Target &o) const {
        return std::tie(refiner, index, proj) < std::tie(o.refiner, o.index, o.proj);
    }
};

struct DiffView {
    const TensorView *tensor = nullptr;
    float scale = 1.f;
};

struct AdalnMod {
    std::vector<PieceView> lora_pieces;
    std::vector<DiffView> bias_diffs;
    std::vector<DiffView> weight_diffs;
};

void decode_tensor_f32(const TensorView &t, float *dst) {
    const size_t n = size_t(t.numel());
    if (t.dtype == "F32") {
        std::memcpy(dst, t.data, n * 4);
    } else if (t.dtype == "BF16") {
        const auto *p = reinterpret_cast<const uint16_t *>(t.data);
        for (size_t i = 0; i < n; ++i) dst[i] = bf16_to_f32(p[i]);
    } else if (t.dtype == "F16") {
        const auto *p = reinterpret_cast<const uint16_t *>(t.data);
        for (size_t i = 0; i < n; ++i) dst[i] = f16_to_f32(p[i]);
    } else {
        fail("LoRA tensor has unsupported dtype " + t.dtype);
    }
}

void decode_tensor_bf16_scaled(const TensorView &t, uint16_t *dst, float scale) {
    const size_t n = size_t(t.numel());
    if (scale == 1.f && t.dtype == "BF16") {
        std::memcpy(dst, t.data, n * 2);
        return;
    }
    if (t.dtype == "BF16") {
        const auto *p = reinterpret_cast<const uint16_t *>(t.data);
        for (size_t i = 0; i < n; ++i) dst[i] = f32_to_bf16(scale * bf16_to_f32(p[i]));
    } else if (t.dtype == "F32") {
        const auto *p = reinterpret_cast<const float *>(t.data);
        for (size_t i = 0; i < n; ++i) dst[i] = f32_to_bf16(scale * p[i]);
    } else if (t.dtype == "F16") {
        const auto *p = reinterpret_cast<const uint16_t *>(t.data);
        for (size_t i = 0; i < n; ++i) dst[i] = f32_to_bf16(scale * f16_to_f32(p[i]));
    } else {
        fail("LoRA tensor has unsupported dtype " + t.dtype);
    }
}

void decode_row_f32(const TensorView &t, size_t elem_offset, int count, float *dst) {
    if (t.dtype == "F32") {
        std::memcpy(dst, t.data + elem_offset * 4, size_t(count) * 4);
    } else if (t.dtype == "BF16") {
        const auto *p = reinterpret_cast<const uint16_t *>(t.data) + elem_offset;
        for (int i = 0; i < count; ++i) dst[i] = bf16_to_f32(p[i]);
    } else if (t.dtype == "F16") {
        const auto *p = reinterpret_cast<const uint16_t *>(t.data) + elem_offset;
        for (int i = 0; i < count; ++i) dst[i] = f16_to_f32(p[i]);
    } else {
        fail("LoRA tensor has unsupported dtype " + t.dtype);
    }
}

std::string normalize_key(std::string k) {
    for (bool changed = true; changed;) {
        changed = false;
        for (const char *p : {"base_model.model.", "model.diffusion_model.", "diffusion_model.", "transformer.",
                              "model_0.transformer.", "model."}) {
            const size_t n = std::strlen(p);
            if (k.compare(0, n, p) == 0) {
                k = k.substr(n);
                changed = true;
            }
        }
    }
    const size_t d = k.find(".default");
    if (d != std::string::npos) k.erase(d, 8);
    return k;
}

std::string kohya_to_dotted(const std::string &m) {
    static const std::regex re(
        R"(^lora_(?:unet|transformer)_(token_refiner_refiner_blocks|token_refiner_blocks|transformer_blocks|blocks)_(\d+)_(.+)$)");
    std::smatch s;
    if (!std::regex_match(m, s, re)) return m;
    std::string kind = s[1].str(), op = s[3].str();
    if (kind == "token_refiner_refiner_blocks") kind = "token_refiner.refiner_blocks";
    else if (kind == "token_refiner_blocks") kind = "token_refiner.blocks";
    static const std::pair<const char *, const char *> ops[] = {
        {"attn_qkv_proj", "attn.qkv_proj"},   {"attn_out_proj", "attn.out_proj"},
        {"mlp_fc1", "mlp.fc1"},               {"mlp_fc2", "mlp.fc2"},
        {"attn_to_q", "attn.to_q"},           {"attn_to_k", "attn.to_k"},
        {"attn_to_v", "attn.to_v"},           {"attn_to_out_0", "attn.to_out.0"},
        {"ff_net_0_proj", "ff.net.0.proj"},   {"ff_net_2", "ff.net.2"},
        {"adaln_proj_linear", "adaln_proj.linear"},
    };
    for (auto &o : ops)
        if (op == o.first) return kind + "." + s[2].str() + "." + o.second;
    return m;
}

bool map_proj_module(const std::string &m, Target &t, int &row_offset, int &rows, bool &swap) {
    static const std::regex re_diff(
        R"(^(transformer_blocks|token_refiner\.refiner_blocks)\.(\d+)\.(attn\.to_q|attn\.to_k|attn\.to_v|attn\.to_out\.0|ff\.net\.0\.proj|ff\.net\.2)$)");
    static const std::regex re_comfy(
        R"(^(blocks|token_refiner\.blocks)\.(\d+)\.(attn\.qkv_proj|attn\.out_proj|mlp\.fc1|mlp\.fc2)$)");
    std::smatch s;
    std::string kind, op;
    if (std::regex_match(m, s, re_diff) || std::regex_match(m, s, re_comfy)) {
        kind = s[1].str();
        op = s[3].str();
        t.index = std::stoi(s[2].str());
    } else {
        return false;
    }
    t.refiner = kind.rfind("token_refiner", 0) == 0;
    if (t.index < 0 || t.index >= (t.refiner ? 2 : kVideoLoraLayers)) return false;
    row_offset = 0;
    swap = false;
    if (op == "attn.to_q" || op == "attn.to_k" || op == "attn.to_v") {
        t.proj = QKV;
        rows = 7168;
        row_offset = op == "attn.to_q" ? 0 : op == "attn.to_k" ? 7168 : 14336;
    } else if (op == "attn.qkv_proj") {
        t.proj = QKV, rows = kVideoLoraOut[QKV];
    } else if (op == "attn.to_out.0" || op == "attn.out_proj") {
        t.proj = OUT, rows = kVideoLoraOut[OUT];
    } else if (op == "ff.net.0.proj") {
        t.proj = FC1, rows = kVideoLoraOut[FC1], swap = true;
    } else if (op == "mlp.fc1") {
        t.proj = FC1, rows = kVideoLoraOut[FC1], swap = false;
    } else {
        t.proj = FC2, rows = kVideoLoraOut[FC2];
    }
    return true;
}

// Match blocks.N.adaln_proj.linear or final_layer.adaln_proj.linear (returns block index 0..49, or -1 for final_layer, -2 if no match).
int map_adaln_module(const std::string &m) {
    if (m == "final_layer.adaln_proj.linear" || m == "norm_out.linear") return -1;
    static const std::regex re(R"(^(?:blocks|transformer_blocks)\.(\d+)\.adaln_proj\.linear$)");
    std::smatch s;
    if (std::regex_match(m, s, re)) {
        int idx = std::stoi(s[1].str());
        if (idx >= 0 && idx < kVideoLoraLayers) return idx;
    }
    return -2;
}

// Blocked FP32->FP64 symmetric Gram accumulation: G += X^T * X for X [rows, n] (updates upper triangle of G [n, n]).
// Uses 4x8 SIMD register tiles over 256-row strips so G stays out of the inner loop and FP32 strip sums flush to FP64.
void gram_xtx_accum(const float *X, int rows, int n, double *G) {
    constexpr int kStrip = 256;
    const int nb4 = (n + 3) / 4;
    std::vector<uint8_t> nz4(static_cast<size_t>(nb4));
    for (int r0 = 0; r0 < rows; r0 += kStrip) {
        const int r1 = std::min(rows, r0 + kStrip);
        // Quickly skip empty 4-col tiles (common in Diffusers split to_q/to_k/to_v LoRAs).
        std::fill(nz4.begin(), nz4.end(), 0);
        for (int r = r0; r < r1; ++r) {
            const float *row = X + size_t(r) * n;
            for (int bi = 0; bi < nb4; ++bi) {
                if (nz4[size_t(bi)]) continue;
                const int i0 = bi * 4;
                const int i1 = std::min(n, i0 + 4);
                for (int i = i0; i < i1; ++i) {
                    if (row[i] != 0.f) {
                        nz4[size_t(bi)] = 1;
                        break;
                    }
                }
            }
        }
        for (int i0 = 0; i0 < n; i0 += 4) {
            if (!nz4[size_t(i0 / 4)]) continue;
            const int im = std::min(4, n - i0);
            for (int j0 = (i0 & ~7); j0 < n; j0 += 8) {
                const int jm = std::min(8, n - j0);
                // Check if either 4-col half of [j0, j0+jm) is non-zero
                const bool jnz = nz4[size_t(j0 / 4)] || (j0 + 4 < n && nz4[size_t((j0 + 4) / 4)]);
                if (!jnz) continue;
                if (im == 4 && jm == 8) {
                    alignas(32) float acc[4][8] = {};
                    for (int r = r0; r < r1; ++r) {
                        const float *__restrict row = X + size_t(r) * n;
                        const float a0 = row[i0 + 0];
                        const float a1 = row[i0 + 1];
                        const float a2 = row[i0 + 2];
                        const float a3 = row[i0 + 3];
                        const float *__restrict bj = row + j0;
#pragma omp simd
                        for (int jj = 0; jj < 8; ++jj) {
                            const float v = bj[jj];
                            acc[0][jj] += a0 * v;
                            acc[1][jj] += a1 * v;
                            acc[2][jj] += a2 * v;
                            acc[3][jj] += a3 * v;
                        }
                    }
                    for (int ii = 0; ii < 4; ++ii) {
                        double *gi = G + size_t(i0 + ii) * n + j0;
                        const int jstart = std::max(0, (i0 + ii) - j0);
                        for (int jj = jstart; jj < 8; ++jj) gi[jj] += double(acc[ii][jj]);
                    }
                } else {
                    float acc[4][8] = {};
                    for (int r = r0; r < r1; ++r) {
                        const float *__restrict row = X + size_t(r) * n;
                        const float *__restrict bj = row + j0;
                        for (int ii = 0; ii < im; ++ii) {
                            const float ai = row[i0 + ii];
                            for (int jj = 0; jj < jm; ++jj) acc[ii][jj] += ai * bj[jj];
                        }
                    }
                    for (int ii = 0; ii < im; ++ii) {
                        double *gi = G + size_t(i0 + ii) * n + j0;
                        const int jstart = std::max(0, (i0 + ii) - j0);
                        for (int jj = jstart; jj < jm; ++jj) gi[jj] += double(acc[ii][jj]);
                    }
                }
            }
        }
    }
}

void mirror_upper_to_lower(std::vector<double> &G, int n) {
    for (int i = 0; i < n; ++i)
        for (int j = 0; j < i; ++j) G[size_t(i) * n + j] = G[size_t(j) * n + i];
}

// Compute GA = A * A^T for A [n, in] by transposing 256-col strips into [strip, n] and reusing gram_xtx_accum.
void gram_aat(const float *A, int n, int in, std::vector<double> &GA) {
    GA.assign(size_t(n) * n, 0.0);
    constexpr int kStrip = 256;
    std::vector<float> AT(size_t(kStrip) * n);
    for (int c0 = 0; c0 < in; c0 += kStrip) {
        const int cm = std::min(kStrip, in - c0);
        for (int i = 0; i < n; ++i) {
            const float *ai = A + size_t(i) * in + c0;
            for (int c = 0; c < cm; ++c) AT[size_t(c) * n + i] = ai[c];
        }
        gram_xtx_accum(AT.data(), cm, n, GA.data());
    }
    mirror_upper_to_lower(GA, n);
}

// Solve R * X = Y in-place for upper triangular R [n, n] and row-major Y [n, m] (unit-stride SIMD over m).
void solve_upper(const std::vector<double> &R, int n, std::vector<double> &Y, int m) {
    for (int i = n - 1; i >= 0; --i) {
        double *yi = &Y[size_t(i) * m];
        for (int k = i + 1; k < n; ++k) {
            const double rik = R[size_t(i) * n + k];
            const double *yk = &Y[size_t(k) * m];
#pragma omp simd
            for (int c = 0; c < m; ++c) yi[c] -= rik * yk[c];
        }
        const double inv = 1.0 / R[size_t(i) * n + i];
#pragma omp simd
        for (int c = 0; c < m; ++c) yi[c] *= inv;
    }
}

// Symmetric eigendecomposition M = V * diag(d) * V^T using Householder tridiagonalization (tred2) + implicit QL (tql2).
// Outputs eigenvalues in `d[n]` and eigenvectors as ROWS of `VT[n, n]` (i.e. VT[j, :] = column j of V),
// keeping every inner loop unit-stride contiguous for SIMD.
void sym_eigen_tred2_tql2(std::vector<double> A, int n, std::vector<double> &d, std::vector<double> &VT) {
    d.assign(size_t(n), 0.0);
    std::vector<double> e(size_t(n), 0.0);

    // 1. Householder tridiagonalization (lower triangle of A).
    for (int i = n - 1; i >= 1; --i) {
        const int l = i - 1;
        double *ui = &A[size_t(i) * n];
        double scale = 0.0;
        for (int k = 0; k <= l; ++k) scale += std::fabs(ui[k]);
        if (scale == 0.0 || l == 0) {
            e[size_t(i)] = ui[l];
            d[size_t(i)] = 0.0;
            continue;
        }
        const double inv_scale = 1.0 / scale;
        double h = 0.0;
        for (int k = 0; k <= l; ++k) {
            ui[k] *= inv_scale;
            h += ui[k] * ui[k];
        }
        const double f0 = ui[l];
        const double g0 = (f0 >= 0.0) ? -std::sqrt(h) : std::sqrt(h);
        e[size_t(i)] = scale * g0;
        h -= f0 * g0;
        ui[l] = f0 - g0;

        // Compute p = A_sub * u into e[0..l] using only lower triangle of A (both loops unit-stride).
        std::fill(e.begin(), e.begin() + l + 1, 0.0);
        for (int j = 0; j <= l; ++j) {
            const double *aj = &A[size_t(j) * n];
            const double uj = ui[j];
            double gj = 0.0;
#pragma omp simd reduction(+ : gj)
            for (int k = 0; k < j; ++k) gj += aj[k] * ui[k];
            gj += aj[j] * uj;
            e[size_t(j)] += gj;
#pragma omp simd
            for (int k = 0; k < j; ++k) e[size_t(k)] += aj[k] * uj;
        }
        const double inv_h = 1.0 / h;
        double utp = 0.0;
#pragma omp simd reduction(+ : utp)
        for (int k = 0; k <= l; ++k) {
            e[size_t(k)] *= inv_h;
            utp += e[size_t(k)] * ui[k];
        }
        const double hh = utp / (h + h);
#pragma omp simd
        for (int k = 0; k <= l; ++k) e[size_t(k)] -= hh * ui[k];

        // Symmetric rank-2 update of lower triangle of A.
        for (int j = 0; j <= l; ++j) {
            const double fj = ui[j];
            const double gj = e[size_t(j)];
            double *aj = &A[size_t(j) * n];
#pragma omp simd
            for (int k = 0; k <= j; ++k) aj[k] -= fj * e[size_t(k)] + gj * ui[k];
        }
        d[size_t(i)] = h;
    }

    // 2. Accumulate orthogonal matrix Q into VT (VT[j, :] = column j of Q).
    VT.assign(size_t(n) * n, 0.0);
    for (int i = 0; i < n; ++i) VT[size_t(i) * n + i] = 1.0;
    d[0] = A[0];
    for (int i = 1; i < n; ++i) {
        const double h = d[size_t(i)];
        const int l = i - 1;
        if (h != 0.0) {
            const double *ui = &A[size_t(i) * n];
            const double inv_h = 1.0 / h;
            for (int j = 0; j <= l; ++j) {
                double *zj = &VT[size_t(j) * n];
                double g = 0.0;
#pragma omp simd reduction(+ : g)
                for (int k = 0; k <= l; ++k) g += ui[k] * zj[k];
                g *= inv_h;
#pragma omp simd
                for (int k = 0; k <= l; ++k) zj[k] -= g * ui[k];
            }
        }
        d[size_t(i)] = A[size_t(i) * n + i];
    }

    // 3. Implicit QL with Wilkinson shift on tridiagonal (d, e), updating VT rows with unit-stride SIMD.
    for (int i = 1; i < n; ++i) e[size_t(i - 1)] = e[size_t(i)];
    e[size_t(n - 1)] = 0.0;
    double norm_est = 0.0;
    for (int i = 0; i < n; ++i) norm_est = std::max(norm_est, std::fabs(d[size_t(i)]) + std::fabs(e[size_t(i)]));
    const double eps_norm = 1e-14 * norm_est;
    for (int l = 0; l < n; ++l) {
        int iter = 0;
        while (true) {
            int m = l;
            for (; m < n - 1; ++m) {
                const double dd = std::fabs(d[size_t(m)]) + std::fabs(d[size_t(m + 1)]);
                if (std::fabs(e[size_t(m)]) <= std::max(1e-15 * dd, eps_norm)) break;
            }
            if (m == l) break;
            if (++iter > 120) break;
            double g = (d[size_t(l + 1)] - d[size_t(l)]) / (2.0 * e[size_t(l)]);
            double r = std::hypot(g, 1.0);
            g = d[size_t(m)] - d[size_t(l)] + e[size_t(l)] / (g + std::copysign(r, g));
            double s = 1.0, c = 1.0, p = 0.0;
            int i = m - 1;
            for (; i >= l; --i) {
                const double f = s * e[size_t(i)];
                const double b = c * e[size_t(i)];
                r = std::hypot(f, g);
                e[size_t(i + 1)] = r;
                if (r == 0.0) {
                    d[size_t(i + 1)] -= p;
                    e[size_t(m)] = 0.0;
                    break;
                }
                s = f / r;
                c = g / r;
                g = d[size_t(i + 1)] - p;
                r = (d[size_t(i)] - g) * s + 2.0 * c * b;
                p = s * r;
                d[size_t(i + 1)] = g + p;
                g = c * r - b;
                double *zi = &VT[size_t(i) * n];
                double *zi1 = &VT[size_t(i + 1) * n];
#pragma omp simd
                for (int k = 0; k < n; ++k) {
                    const double zk = zi[k], zk1 = zi1[k];
                    zi1[k] = s * zk + c * zk1;
                    zi[k] = c * zk - s * zk1;
                }
            }
            if (r == 0.0 && i >= l) continue;
            d[size_t(l)] -= p;
            e[size_t(l)] = g;
            e[size_t(m)] = 0.0;
        }
    }
}

// Try fast exact low-rank oblique-projector update when d = n - k is small (e.g. rank 400 -> 384, d = 16):
//   Pi = I - P Q^T  (Q^T P = I_d, where P = U_A D V_drop, Q = U_A D^{-1} V_drop)
//   Permuting the d well-conditioned pivot rows of Q to [0..d-1] and kept rows to [d..n-1]:
//     B_new = B_1 - B_2 Z^T,   A_new = A_1 - P_1 (Q^T A),   where Z^T = (Q_2^T)^{-1} Q_1^T
// Computes the EXACT same rank-k optimal matrix W_k = B Pi A at ~20x lower FLOPs and zero Bn/An FP32 buffers.
bool try_lowrank_projector_bf16(const std::vector<float> &B, const std::vector<float> &A, int out, int in, int n, int k,
                                int K_pad, const std::vector<double> &P, const std::vector<double> &Q,
                                const std::vector<double> &col_norm, std::vector<uint16_t> &A_out,
                                std::vector<uint16_t> &B_out) {
    const int d = n - k;
    if (d <= 0 || d * 4 >= k) return false;

    // 1. Householder QR with column pivoting on QT = Q^T [d, n] to choose d well-conditioned pivots.
    std::vector<double> QT(size_t(d) * n);
    std::vector<double> col_norm2(size_t(n), 0.0);
    std::vector<int> perm(static_cast<size_t>(n));
    for (int j = 0; j < n; ++j) {
        perm[size_t(j)] = j;
        double s2 = 0.0;
        for (int r = 0; r < d; ++r) {
            const double v = Q[size_t(j) * d + r];
            QT[size_t(r) * n + j] = v;
            s2 += v * v;
        }
        col_norm2[size_t(j)] = s2;
    }

    std::vector<double> hv(static_cast<size_t>(d));
    std::vector<double> hw(static_cast<size_t>(n));
    for (int step = 0; step < d; ++step) {
        int piv = step;
        double best = col_norm2[size_t(step)];
        for (int j = step + 1; j < n; ++j) {
            if (col_norm2[size_t(j)] > best) best = col_norm2[size_t(j)], piv = j;
        }
        if (piv != step) {
            std::swap(perm[size_t(step)], perm[size_t(piv)]);
            std::swap(col_norm2[size_t(step)], col_norm2[size_t(piv)]);
            for (int r = 0; r < d; ++r) std::swap(QT[size_t(r) * n + step], QT[size_t(r) * n + piv]);
        }
        double norm2 = 0.0;
        for (int r = step; r < d; ++r) {
            const double v = QT[size_t(r) * n + step];
            norm2 += v * v;
        }
        if (!(norm2 > 1e-30)) return false;
        const double x0 = QT[size_t(step) * n + step];
        const double alpha = -std::copysign(std::sqrt(norm2), x0);
        const int len = d - step;
        hv[0] = x0 - alpha;
        double v2 = hv[0] * hv[0];
        for (int r = 1; r < len; ++r) {
            hv[size_t(r)] = QT[size_t(step + r) * n + step];
            v2 += hv[size_t(r)] * hv[size_t(r)];
        }
        QT[size_t(step) * n + step] = alpha;
        for (int r = step + 1; r < d; ++r) QT[size_t(r) * n + step] = 0.0;
        if (v2 > 0.0 && step + 1 < n) {
            const double beta = 2.0 / v2;
            const int rem = n - (step + 1);
            std::fill(hw.begin(), hw.begin() + rem, 0.0);
            for (int r = 0; r < len; ++r) {
                const double hr = beta * hv[size_t(r)];
                const double *qr = &QT[size_t(step + r) * n + step + 1];
#pragma omp simd
                for (int j = 0; j < rem; ++j) hw[size_t(j)] += hr * qr[j];
            }
            for (int r = 0; r < len; ++r) {
                const double hr = hv[size_t(r)];
                double *qr = &QT[size_t(step + r) * n + step + 1];
#pragma omp simd
                for (int j = 0; j < rem; ++j) qr[j] -= hr * hw[size_t(j)];
            }
            for (int j = step + 1; j < n; ++j) {
                double s2 = 0.0;
                for (int r = step + 1; r < d; ++r) {
                    const double v = QT[size_t(r) * n + j];
                    s2 += v * v;
                }
                col_norm2[size_t(j)] = s2;
            }
        }
    }

    // 3. Extract R11 [d, d] and R12 [d, k], check conditioning, solve R11 * ZT = R12.
    std::vector<double> R11(size_t(d) * d, 0.0), ZT(size_t(d) * k, 0.0);
    double max_diag = 0.0, min_diag = 1e300;
    for (int r = 0; r < d; ++r) {
        const double diag = std::fabs(QT[size_t(r) * n + r]);
        max_diag = std::max(max_diag, diag);
        min_diag = std::min(min_diag, diag);
        for (int c = r; c < d; ++c) R11[size_t(r) * d + c] = QT[size_t(r) * n + c];
        for (int c = 0; c < k; ++c) ZT[size_t(r) * k + c] = QT[size_t(r) * n + d + c];
    }
    if (!(max_diag > 0.0) || min_diag <= 1e-6 * max_diag) return false;
    solve_upper(R11, d, ZT, k);

    // Scale-invariant numerical safety check:
    //  - Each row of Y = Q^T A has exact 2-norm 1.0, so q_cond = max_r sum_t |Q[t,r]| * ||A[t,:]||_2 bounds cancellation.
    //  - For B_1 - B_2 Z^T, check max |Z^T[r,j]| * ||B_2[:,r]||_2 relative to max ||B[:,:]||_2.
    double max_zt = 0.0;
    for (double v : ZT) max_zt = std::max(max_zt, std::fabs(v));
    double q_cond = 0.0;
    for (int r = 0; r < d; ++r) {
        double s = 0.0;
        for (int t = 0; t < n; ++t) s += std::fabs(Q[size_t(t) * d + r]) * col_norm[size_t(t)];
        q_cond = std::max(q_cond, s);
    }
    double max_norm = 0.0;
    for (double v : col_norm) max_norm = std::max(max_norm, v);
    double b_amp = 0.0;
    for (int r = 0; r < d; ++r) {
        const double nr = col_norm[size_t(perm[size_t(r)])];
        for (int j = 0; j < k; ++j) b_amp = std::max(b_amp, std::fabs(ZT[size_t(r) * k + j]) * nr);
    }
    if (!std::isfinite(max_zt) || !std::isfinite(q_cond) || max_zt > 64.0 || q_cond > 256.0 ||
        (max_norm > 0.0 && b_amp > 64.0 * max_norm))
        return false;

    std::vector<float> ZTf(size_t(d) * k);
    for (size_t i = 0; i < ZTf.size(); ++i) ZTf[i] = float(ZT[i]);

    // 4. B_out = B_1 - B_2 * ZT  (streamed directly to BF16, zero Bn FP32 allocation).
    B_out.assign(size_t(out) * K_pad, 0);
    std::vector<float> brow(static_cast<size_t>(k));
    std::vector<float> b2(static_cast<size_t>(d));
    const int *p_drop = perm.data();
    const int *p_keep = perm.data() + d;
    for (int o = 0; o < out; ++o) {
        const float *src = B.data() + size_t(o) * n;
        for (int j = 0; j < k; ++j) brow[size_t(j)] = src[p_keep[j]];
        for (int r = 0; r < d; ++r) b2[size_t(r)] = src[p_drop[r]];
        for (int r = 0; r < d; ++r) {
            const float v = b2[size_t(r)];
            if (v == 0.f) continue;
            const float *zr = &ZTf[size_t(r) * k];
#pragma omp simd
            for (int j = 0; j < k; ++j) brow[size_t(j)] -= v * zr[j];
        }
        uint16_t *dst = B_out.data() + size_t(o) * K_pad;
        for (int j = 0; j < k; ++j) dst[j] = f32_to_bf16(brow[size_t(j)]);
    }

    // 5. Y = Q^T * A [d, in], then A_out = A_1 - P_1 * Y  (streamed directly to BF16, zero An FP32 allocation).
    std::vector<float> Y(size_t(d) * in, 0.f);
    for (int t = 0; t < n; ++t) {
        const float *at = A.data() + size_t(t) * in;
        for (int r = 0; r < d; ++r) {
            const float w = float(Q[size_t(t) * d + r]);
            if (w == 0.f) continue;
            float *yr = &Y[size_t(r) * in];
#pragma omp simd
            for (int c = 0; c < in; ++c) yr[c] += w * at[c];
        }
    }
    A_out.assign(size_t(K_pad) * in, 0);
    std::vector<float> arow(static_cast<size_t>(in));
    for (int j = 0; j < k; ++j) {
        const int src_row = p_keep[j];
        std::memcpy(arow.data(), A.data() + size_t(src_row) * in, size_t(in) * 4);
        for (int r = 0; r < d; ++r) {
            const float w = float(P[size_t(src_row) * d + r]);
            if (w == 0.f) continue;
            const float *yr = &Y[size_t(r) * in];
#pragma omp simd
            for (int c = 0; c < in; ++c) arow[c] -= w * yr[c];
        }
        uint16_t *dst = A_out.data() + size_t(j) * in;
        for (int c = 0; c < in; ++c) dst[c] = f32_to_bf16(arow[size_t(c)]);
    }
    return true;
}

// Blocked SIMD GEMM B [out, n] * TB [n, k] -> B_out [out, K_pad] BF16 (general fallback when d >= k/4).
void gemm_b_tb_to_bf16(const float *B, const float *TB, int out, int n, int k, int K_pad, std::vector<uint16_t> &B_out) {
    B_out.assign(size_t(out) * K_pad, 0);
    constexpr int kTileO = 64;
    std::vector<float> tile(size_t(kTileO) * k);
    for (int o0 = 0; o0 < out; o0 += kTileO) {
        const int om = std::min(kTileO, out - o0);
        std::fill(tile.begin(), tile.begin() + size_t(om) * k, 0.f);
        for (int o = 0; o < om; o += 4) {
            const int im = std::min(4, om - o);
            if (im == 4) {
                const float *b0 = B + size_t(o0 + o + 0) * n;
                const float *b1 = B + size_t(o0 + o + 1) * n;
                const float *b2 = B + size_t(o0 + o + 2) * n;
                const float *b3 = B + size_t(o0 + o + 3) * n;
                float *c0 = tile.data() + size_t(o + 0) * k;
                float *c1 = tile.data() + size_t(o + 1) * k;
                float *c2 = tile.data() + size_t(o + 2) * k;
                float *c3 = tile.data() + size_t(o + 3) * k;
                for (int t = 0; t < n; ++t) {
                    const float a0 = b0[t], a1 = b1[t], a2 = b2[t], a3 = b3[t];
                    const float *__restrict tr = TB + size_t(t) * k;
#pragma omp simd
                    for (int j = 0; j < k; ++j) {
                        const float v = tr[j];
                        c0[j] += a0 * v;
                        c1[j] += a1 * v;
                        c2[j] += a2 * v;
                        c3[j] += a3 * v;
                    }
                }
            } else {
                for (int ii = 0; ii < im; ++ii) {
                    const float *bi = B + size_t(o0 + o + ii) * n;
                    float *ci = tile.data() + size_t(o + ii) * k;
                    for (int t = 0; t < n; ++t) {
                        const float a = bi[t];
                        const float *__restrict tr = TB + size_t(t) * k;
#pragma omp simd
                        for (int j = 0; j < k; ++j) ci[j] += a * tr[j];
                    }
                }
            }
        }
        for (int o = 0; o < om; ++o) {
            const float *src = tile.data() + size_t(o) * k;
            uint16_t *dst = B_out.data() + size_t(o0 + o) * K_pad;
            for (int j = 0; j < k; ++j) dst[j] = f32_to_bf16(src[j]);
        }
    }
}

// Truncate B [out, n] * A [n, in] to rank k (padded to K_pad) in BF16 via exact dual-Gram + Cholesky + Householder-QL.
double truncate_rank_to_bf16(std::vector<float> &B, std::vector<float> &A, int out, int in, int n, int k, int K_pad,
                             std::vector<uint16_t> &A_out, std::vector<uint16_t> &B_out) {
    // 1. Compact away exact-zero rank-1 terms and equilibrate column/row 2-norms (preserves B * A identically).
    std::vector<double> sb(size_t(n), 0.0), sa(size_t(n), 0.0);
    for (int o = 0; o < out; ++o) {
        const float *brow = B.data() + size_t(o) * n;
        for (int r = 0; r < n; ++r) {
            const double v = brow[r];
            sb[size_t(r)] += v * v;
        }
    }
    for (int r = 0; r < n; ++r) {
        const float *arow = A.data() + size_t(r) * in;
        double s2 = 0.0;
#pragma omp simd reduction(+ : s2)
        for (int c = 0; c < in; ++c) s2 += double(arow[c]) * double(arow[c]);
        sa[size_t(r)] = s2;
    }
    std::vector<int> nz;
    nz.reserve(size_t(n));
    for (int r = 0; r < n; ++r)
        if (sb[size_t(r)] > 0.0 && sa[size_t(r)] > 0.0) nz.push_back(r);

    const int m = int(nz.size());
    if (m == 0) {
        A_out.assign(size_t(K_pad) * in, 0);
        B_out.assign(size_t(out) * K_pad, 0);
        return 1.0;
    }
    if (m <= k) {
        A_out.assign(size_t(K_pad) * in, 0);
        B_out.assign(size_t(out) * K_pad, 0);
        for (int j = 0; j < m; ++j) {
            const float *arow = A.data() + size_t(nz[size_t(j)]) * in;
            uint16_t *dst = A_out.data() + size_t(j) * in;
            for (int c = 0; c < in; ++c) dst[c] = f32_to_bf16(arow[c]);
        }
        for (int o = 0; o < out; ++o) {
            const float *brow = B.data() + size_t(o) * n;
            uint16_t *dst = B_out.data() + size_t(o) * K_pad;
            for (int j = 0; j < m; ++j) dst[j] = f32_to_bf16(brow[nz[size_t(j)]]);
        }
        return 1.0;
    }

    // Compact (if needed) and equilibrate so ||B[:, r]||_2 == ||A[r, :]||_2 for every r in [0, m).
    std::vector<float> scale_b(static_cast<size_t>(m)), scale_a(static_cast<size_t>(m));
    for (int j = 0; j < m; ++j) {
        const int r = nz[size_t(j)];
        const double nb = std::sqrt(sb[size_t(r)]);
        const double na = std::sqrt(sa[size_t(r)]);
        const double g = std::sqrt(na / nb);
        scale_b[size_t(j)] = float(g);
        scale_a[size_t(j)] = float(1.0 / g);
    }
    if (m < n) {
        std::vector<float> Bc(size_t(out) * m), Ac(size_t(m) * in);
        for (int o = 0; o < out; ++o) {
            const float *src = B.data() + size_t(o) * n;
            float *dst = Bc.data() + size_t(o) * m;
            for (int j = 0; j < m; ++j) dst[j] = src[nz[size_t(j)]] * scale_b[size_t(j)];
        }
        for (int j = 0; j < m; ++j) {
            const float *src = A.data() + size_t(nz[size_t(j)]) * in;
            float *dst = Ac.data() + size_t(j) * in;
            const float s = scale_a[size_t(j)];
#pragma omp simd
            for (int c = 0; c < in; ++c) dst[c] = src[c] * s;
        }
        B.swap(Bc);
        A.swap(Ac);
        n = m;
    } else {
        for (int o = 0; o < out; ++o) {
            float *row = B.data() + size_t(o) * n;
#pragma omp simd
            for (int r = 0; r < n; ++r) row[r] *= scale_b[size_t(r)];
        }
        for (int r = 0; r < n; ++r) {
            float *row = A.data() + size_t(r) * in;
            const float s = scale_a[size_t(r)];
#pragma omp simd
            for (int c = 0; c < in; ++c) row[c] *= s;
        }
    }

    // 2. Blocked SIMD Gram matrices GB = B^T B and GA = A A^T.
    std::vector<double> GB(size_t(n) * n, 0.0), GA;
    gram_xtx_accum(B.data(), out, n, GB.data());
    mirror_upper_to_lower(GB, n);
    gram_aat(A.data(), n, in, GA);
    std::vector<double> col_norm(static_cast<size_t>(n));
    double tr_ga = 0.0;
    for (int i = 0; i < n; ++i) {
        const double gii = std::max(0.0, GA[size_t(i) * n + i]);
        col_norm[size_t(i)] = std::sqrt(gii);
        tr_ga += gii;
    }

    // 3. Spectral whitening of GA = U_A * diag(lam) * U_A^T (immune to rank-deficient / colinear LoRAs).
    std::vector<double> lam, UAT;
    sym_eigen_tred2_tql2(std::move(GA), n, lam, UAT);
    double lam_max = 0.0;
    for (double v : lam) lam_max = std::max(lam_max, v);
    if (!(lam_max > 0.0)) {
        A_out.assign(size_t(K_pad) * in, 0);
        B_out.assign(size_t(out) * K_pad, 0);
        return 1.0;
    }
    const double eig_tol = std::max(1e-7 * lam_max, 1e-5 * (tr_ga / double(n)));
    std::vector<int> active_a;
    active_a.reserve(size_t(n));
    for (int i = 0; i < n; ++i)
        if (lam[size_t(i)] > eig_tol) active_a.push_back(i);
    const int rA = int(active_a.size());
    if (rA == 0) {
        A_out.assign(size_t(K_pad) * in, 0);
        B_out.assign(size_t(out) * K_pad, 0);
        return 1.0;
    }

    auto emit_from_tb_ta = [&](const std::vector<double> &TB, const std::vector<double> &TA, int rank_out) {
        std::vector<float> TBf(size_t(n) * rank_out);
        for (size_t i = 0; i < TBf.size(); ++i) TBf[i] = float(TB[i]);
        gemm_b_tb_to_bf16(B.data(), TBf.data(), out, n, rank_out, K_pad, B_out);

        A_out.assign(size_t(K_pad) * in, 0);
        std::vector<float> arow(static_cast<size_t>(in));
        for (int j = 0; j < rank_out; ++j) {
            std::fill(arow.begin(), arow.end(), 0.f);
            for (int t = 0; t < n; ++t) {
                const float w = float(TA[size_t(t) * rank_out + j]);
                if (w == 0.f) continue;
                const float *at = A.data() + size_t(t) * in;
#pragma omp simd
                for (int c = 0; c < in; ++c) arow[size_t(c)] += w * at[c];
            }
            uint16_t *dst = A_out.data() + size_t(j) * in;
            for (int c = 0; c < in; ++c) dst[c] = f32_to_bf16(arow[size_t(c)]);
        }
    };

    // Exact rank-deficient fast exit: if A's numerical rank rA <= k, no truncation is needed!
    if (rA <= k) {
        std::vector<double> TB(size_t(n) * rA), TA(size_t(n) * rA);
        for (int p = 0; p < rA; ++p) {
            const int idx = active_a[size_t(p)];
            const double sp = std::sqrt(lam[size_t(idx)]);
            const double inv_sp = 1.0 / sp;
            const double *up = &UAT[size_t(idx) * n];
            for (int t = 0; t < n; ++t) {
                TB[size_t(t) * rA + p] = up[t] * sp;
                TA[size_t(t) * rA + p] = up[t] * inv_sp;
            }
        }
        emit_from_tb_ta(TB, TA, rA);
        return 1.0;
    }

    // 4. Form symmetric M = D_+ * U_{A,+}^T * GB * U_{A,+} * D_+ [rA, rA] (all unit-stride SIMD).
    std::vector<double> sp(static_cast<size_t>(rA)), inv_sp(static_cast<size_t>(rA));
    for (int p = 0; p < rA; ++p) {
        sp[size_t(p)] = std::sqrt(lam[size_t(active_a[size_t(p)])]);
        inv_sp[size_t(p)] = 1.0 / sp[size_t(p)];
    }
    std::vector<double> T(size_t(rA) * n, 0.0);
    for (int p = 0; p < rA; ++p) {
        const double *up = &UAT[size_t(active_a[size_t(p)]) * n];
        const double s = sp[size_t(p)];
        double *tp = &T[size_t(p) * n];
        for (int t = 0; t < n; ++t) {
            const double w = s * up[t];
            const double *gbt = &GB[size_t(t) * n];
#pragma omp simd
            for (int j = 0; j < n; ++j) tp[j] += w * gbt[j];
        }
    }
    GB.clear();
    GB.shrink_to_fit();

    std::vector<double> M(size_t(rA) * rA, 0.0);
    for (int p = 0; p < rA; ++p) {
        const double *tp = &T[size_t(p) * n];
        for (int q = p; q < rA; ++q) {
            const double *uq = &UAT[size_t(active_a[size_t(q)]) * n];
            double dot = 0.0;
#pragma omp simd reduction(+ : dot)
            for (int t = 0; t < n; ++t) dot += tp[t] * uq[t];
            const double val = dot * sp[size_t(q)];
            M[size_t(p) * rA + q] = val;
            M[size_t(q) * rA + p] = val;
        }
    }
    T.clear();
    T.shrink_to_fit();

    // 5. Symmetric eigendecomposition M = V * diag(sig2) * V^T (Householder tridiagonalization + implicit QL).
    std::vector<double> sig2, VT;
    sym_eigen_tred2_tql2(std::move(M), rA, sig2, VT);

    std::vector<int> order(static_cast<size_t>(rA));
    double total = 0.0, kept = 0.0;
    for (int j = 0; j < rA; ++j) {
        if (sig2[size_t(j)] < 0.0) sig2[size_t(j)] = 0.0;
        total += sig2[size_t(j)];
        order[size_t(j)] = j;
    }
    std::sort(order.begin(), order.end(), [&](int x, int y) { return sig2[size_t(x)] > sig2[size_t(y)]; });
    for (int j = 0; j < k; ++j) kept += sig2[size_t(order[size_t(j)])];

    // 6. Fast exact low-rank oblique-projector update when full-rank GA (rA == n) and d = n - k is small (e.g. 400 -> 384).
    if (rA == n && (n - k) * 4 < k) {
        const int d = n - k;
        std::vector<double> P(size_t(n) * d, 0.0), Q(size_t(n) * d, 0.0);
        for (int p = 0; p < n; ++p) {
            const double *up = &UAT[size_t(active_a[size_t(p)]) * n];
            const double s = sp[size_t(p)], is = inv_sp[size_t(p)];
            for (int r = 0; r < d; ++r) {
                const double vpr = VT[size_t(order[size_t(k + r)]) * n + p];
                const double wp = s * vpr, wq = is * vpr;
                for (int t = 0; t < n; ++t) {
                    P[size_t(t) * d + r] += up[t] * wp;
                    Q[size_t(t) * d + r] += up[t] * wq;
                }
            }
        }
        if (try_lowrank_projector_bf16(B, A, out, in, n, k, K_pad, P, Q, col_norm, A_out, B_out))
            return total > 0.0 ? kept / total : 1.0;
    }

    // 7. General exact fallback: TB = U_{A,+} D_+ V_k Sigma^{-1/2} [n, k], TA = U_{A,+} D_+^{-1} V_k Sigma^{+1/2} [n, k],
    //    so ||B_out[:, j]||_2 == ||A_out[j, :]||_2 == sqrt(sigma_j) (balanced BF16 dynamic range).
    std::vector<double> TB(size_t(n) * k, 0.0), TA(size_t(n) * k, 0.0);
    std::vector<double> sv(static_cast<size_t>(k)), isv(static_cast<size_t>(k));
    std::vector<double> bal_b(static_cast<size_t>(k), 1.0), bal_a(static_cast<size_t>(k), 1.0);
    for (int j = 0; j < k; ++j) {
        const double s2 = sig2[size_t(order[size_t(j)])];
        if (s2 > 0.0) {
            const double sq = std::pow(s2, 0.25);  // sqrt(sigma_j)
            bal_b[size_t(j)] = 1.0 / sq;
            bal_a[size_t(j)] = sq;
        }
    }
    for (int p = 0; p < rA; ++p) {
        const double *up = &UAT[size_t(active_a[size_t(p)]) * n];
        const double s = sp[size_t(p)], is = inv_sp[size_t(p)];
        for (int j = 0; j < k; ++j) {
            const double vpj = VT[size_t(order[size_t(j)]) * rA + p];
            sv[size_t(j)] = s * vpj * bal_b[size_t(j)];
            isv[size_t(j)] = is * vpj * bal_a[size_t(j)];
        }
        for (int t = 0; t < n; ++t) {
            const double u = up[t];
            double *tbt = &TB[size_t(t) * k];
            double *tat = &TA[size_t(t) * k];
#pragma omp simd
            for (int j = 0; j < k; ++j) {
                tbt[j] += u * sv[size_t(j)];
                tat[j] += u * isv[size_t(j)];
            }
        }
    }
    emit_from_tb_ta(TB, TA, k);
    return total > 0.0 ? kept / total : 1.0;
}

std::string fmt_scale(float s) {
    std::ostringstream o;
    o << s;
    return o.str();
}

void merge_adaln_host(const std::vector<uint16_t> &base_w, const std::vector<uint16_t> &base_b,
                      const AdalnMod &mod, int rows, std::vector<uint16_t> &out_w, std::vector<uint16_t> &out_b) {
    out_w = base_w;
    out_b = base_b;
    if (!mod.lora_pieces.empty() || !mod.weight_diffs.empty()) {
        std::vector<float> wf(size_t(rows) * kAdalnIn);
        for (size_t i = 0; i < wf.size(); ++i) wf[i] = bf16_to_f32(base_w[i]);
        for (const auto &wd : mod.weight_diffs) {
            std::vector<float> tmp(size_t(wd.tensor->numel()));
            decode_tensor_f32(*wd.tensor, tmp.data());
            for (size_t i = 0; i < wf.size(); ++i) wf[i] += wd.scale * tmp[i];
        }
        for (const auto &p : mod.lora_pieces) {
            std::vector<float> pa(size_t(p.A->numel())), pb(size_t(p.B->numel()));
            decode_tensor_f32(*p.A, pa.data());
            decode_tensor_f32(*p.B, pb.data());
            for (int o = 0; o < rows; ++o) {
                float *dst = &wf[size_t(o) * kAdalnIn];
                const float *brow = &pb[size_t(o) * p.rank];
                for (int r = 0; r < p.rank; ++r) {
                    const float b = p.scale * brow[r];
                    if (b == 0.f) continue;
                    const float *arow = &pa[size_t(r) * kAdalnIn];
                    for (int c = 0; c < kAdalnIn; ++c) dst[c] += b * arow[c];
                }
            }
        }
        out_w.resize(wf.size());
        for (size_t i = 0; i < wf.size(); ++i) out_w[i] = f32_to_bf16(wf[i]);
    }
    if (!mod.bias_diffs.empty()) {
        std::vector<float> bf(static_cast<size_t>(rows));
        for (int o = 0; o < rows; ++o) bf[size_t(o)] = bf16_to_f32(base_b[size_t(o)]);
        for (const auto &bd : mod.bias_diffs) {
            std::vector<float> tmp(size_t(bd.tensor->numel()));
            decode_tensor_f32(*bd.tensor, tmp.data());
            for (int o = 0; o < rows; ++o) bf[size_t(o)] += bd.scale * tmp[size_t(o)];
        }
        out_b.resize(size_t(rows));
        for (int o = 0; o < rows; ++o) out_b[size_t(o)] = f32_to_bf16(bf[size_t(o)]);
    }
}

}  // namespace

VideoLoraManager::VideoLoraManager(std::string lora_dir, VideoLoraBase base, int cache_size)
    : dir_(std::move(lora_dir)), base_(std::move(base)), cache_size_(std::max(1, cache_size)) {}

VideoLoraManager::~VideoLoraManager() = default;

std::vector<std::string> VideoLoraManager::available() const {
    std::vector<std::string> out;
    if (!base_.builtin_block_paths.empty()) out.push_back("builtin");
    if (!dir_.empty()) {
        if (DIR *d = opendir(dir_.c_str())) {
            while (auto *e = readdir(d)) {
                std::string n = e->d_name;
                if (n.size() > 12 && n.compare(n.size() - 12, 12, ".safetensors") == 0)
                    out.push_back(n.substr(0, n.size() - 12));
            }
            closedir(d);
        }
    }
    std::sort(out.begin(), out.end());
    out.erase(std::unique(out.begin(), out.end()), out.end());
    return out;
}

std::string VideoLoraManager::resolve(const std::string &name) const {
    struct stat st {};
    if (name.find('/') != std::string::npos) {
        if (stat(name.c_str(), &st) == 0) return name;
        fail("video LoRA file not found: " + name);
    }
    if (dir_.empty()) fail("video LoRA '" + name + "' requires --lora-dir (or an explicit path)");
    std::string p = dir_ + "/" + name;
    if (stat(p.c_str(), &st) == 0) return p;
    p += ".safetensors";
    if (stat(p.c_str(), &st) == 0) return p;
    fail("video LoRA '" + name + "' not found in " + dir_);
}

const VideoLoraSet &VideoLoraManager::get(const std::vector<LoraSpec> &specs) {
    std::vector<LoraSpec> sorted = specs;
    std::sort(sorted.begin(), sorted.end(), [](auto &a, auto &b) { return a.name < b.name; });
    std::string key;
    for (auto &s : sorted) key += s.name + "@" + fmt_scale(s.scale) + ";";
    for (auto it = cache_.begin(); it != cache_.end(); ++it) {
        if ((*it)->key == key) {
            cache_.splice(cache_.begin(), cache_, it);
            return *cache_.front();
        }
    }
    // Evict oldest cached set(s) BEFORE allocating/building the new set so peak host RAM never spikes
    // to (cache_size_ + 1) sets on 15 GiB Linux RAM boards.
    while (int(cache_.size()) >= cache_size_) cache_.pop_back();
    const double t0 = now_s();
    auto set = build(sorted, key);
    AXD_LOG("video LoRA set [%s] built in %.2f s (host %.1f MiB, blocks=%d refiner=%d adaln=%d)", key.c_str(),
            now_s() - t0, set->host_bytes / 1048576.0, int(set->has_blocks), int(set->has_refiner),
            int(set->has_adaln));
    cache_.push_front(std::move(set));
    return *cache_.front();
}

std::unique_ptr<VideoLoraSet> VideoLoraManager::build(const std::vector<LoraSpec> &specs, const std::string &key) {
    std::vector<std::unique_ptr<SafeTensors>> open_files;
    std::map<Target, std::vector<PieceView>> pieces;
    std::map<int, AdalnMod> adaln_mods;  // 0..49 for blocks, -1 for final_layer

    for (const auto &spec : specs) {
        if (spec.name == "builtin" || spec.name == "turbo") {
            if (int(base_.builtin_block_paths.size()) != kVideoLoraLayers)
                fail("video LoRA 'builtin' requested, but model directory has no baked per-block LoRA files");
            for (int b = 0; b < kVideoLoraLayers; ++b) {
                SafeTensors st(base_.builtin_block_paths[size_t(b)]);
                for (int p = 0; p < 4; ++p) {
                    const std::string a_name = std::string(kProjName[p]) + ".lora_A";
                    const std::string b_name = std::string(kProjName[p]) + ".lora_B";
                    if (!st.has(a_name) || !st.has(b_name)) continue;
                    const auto &ta = st.get(a_name);
                    PieceView pc;
                    pc.rank = int(ta.shape.at(0));
                    pc.builtin_block = b;
                    pc.builtin_proj = Proj(p);
                    pc.scale = spec.scale;  // baked B already carries alpha/rank
                    pieces[{false, b, Proj(p)}].push_back(pc);
                }
            }
            continue;
        }

        open_files.push_back(std::make_unique<SafeTensors>(resolve(spec.name)));
        const SafeTensors &st = *open_files.back();
        struct Mod {
            const TensorView *A = nullptr, *B = nullptr;
            const TensorView *bias_diff = nullptr, *weight_diff = nullptr;
            float alpha = -1.f;
        };
        std::map<std::string, Mod> mods;
        std::vector<std::string> unknown;
        for (const auto &k : st.names()) {
            const std::string n = normalize_key(k);
            auto ends = [&](const char *suf) {
                const size_t l = std::strlen(suf);
                return n.size() > l && n.compare(n.size() - l, l, suf) == 0;
            };
            if (ends(".lora_A.weight") || ends(".lora_down.weight")) {
                mods[n.substr(0, n.rfind(".lora_"))].A = &st.get(k);
            } else if (ends(".lora_B.weight") || ends(".lora_up.weight")) {
                mods[n.substr(0, n.rfind(".lora_"))].B = &st.get(k);
            } else if (ends(".lora_A") || ends(".lora_down")) {
                mods[n.substr(0, n.rfind(".lora_"))].A = &st.get(k);
            } else if (ends(".lora_B") || ends(".lora_up")) {
                mods[n.substr(0, n.rfind(".lora_"))].B = &st.get(k);
            } else if (ends(".alpha")) {
                float a_val = 0.f;
                decode_tensor_f32(st.get(k), &a_val);
                mods[n.substr(0, n.size() - 6)].alpha = a_val;
            } else if (ends(".bias.diff")) {
                mods[n.substr(0, n.size() - 10)].bias_diff = &st.get(k);
            } else if (ends(".diff_b")) {
                mods[n.substr(0, n.size() - 7)].bias_diff = &st.get(k);
            } else if (ends(".weight.diff")) {
                mods[n.substr(0, n.size() - 12)].weight_diff = &st.get(k);
            } else {
                unknown.push_back(k);
            }
        }

        for (auto &kv : mods) {
            const std::string dotted = kohya_to_dotted(kv.first);
            const auto &m = kv.second;

            // Check AdaLN first (DMD pruned 8-step turbo LoRAs adapt blocks.N.adaln_proj.linear & final_layer.adaln_proj.linear).
            const int adaln_idx = map_adaln_module(dotted);
            if (adaln_idx != -2) {
                const int expected_rows = adaln_idx < 0 ? kFinalAdalnRows : kAdalnRows;
                auto &am = adaln_mods[adaln_idx];
                if (m.A || m.B) {
                    if (!m.A || !m.B) fail(spec.name + ": AdaLN module " + kv.first + " missing lora_A or lora_B");
                    const int r = int(m.A->shape.at(0));
                    const int in = int(m.A->shape.at(1));
                    if (in != kAdalnIn || int(m.B->shape.at(0)) != expected_rows || int(m.B->shape.at(1)) != r)
                        fail(spec.name + ": AdaLN " + kv.first + " shape mismatch");
                    PieceView pc;
                    pc.rank = r;
                    pc.A = m.A;
                    pc.B = m.B;
                    pc.scale = spec.scale * (m.alpha > 0.f ? m.alpha / float(r) : 1.f);
                    am.lora_pieces.push_back(pc);
                }
                if (m.bias_diff) {
                    if (int(m.bias_diff->numel()) != expected_rows)
                        fail(spec.name + ": AdaLN bias.diff size mismatch on " + kv.first);
                    am.bias_diffs.push_back({m.bias_diff, spec.scale});
                }
                if (m.weight_diff) {
                    if (int(m.weight_diff->numel()) != expected_rows * kAdalnIn)
                        fail(spec.name + ": AdaLN weight.diff size mismatch on " + kv.first);
                    am.weight_diffs.push_back({m.weight_diff, spec.scale});
                }
                continue;
            }

            Target t{};
            int off = 0, rows = 0;
            bool swap = false;
            if (!map_proj_module(dotted, t, off, rows, swap)) {
                unknown.push_back(kv.first);
                continue;
            }
            if (!m.A || !m.B) fail(spec.name + ": module " + kv.first + " is missing lora_A or lora_B");
            if (m.bias_diff || m.weight_diff) fail(spec.name + ": unsupported diff tensor on " + kv.first);
            const int r = int(m.A->shape.at(0));
            const int in = int(m.A->shape.at(1));
            if (in != kVideoLoraIn[t.proj] || int(m.B->shape.at(1)) != r || int(m.B->shape.at(0)) != rows)
                fail(spec.name + ": " + kv.first + " has shape A[" + std::to_string(r) + "," + std::to_string(in) +
                     "] B[" + std::to_string(m.B->shape.at(0)) + "," + std::to_string(m.B->shape.at(1)) +
                     "], expected A[r," + std::to_string(kVideoLoraIn[t.proj]) + "] B[" + std::to_string(rows) + ",r]");
            PieceView pc;
            pc.rank = r;
            pc.A = m.A;
            pc.B = m.B;
            pc.row_offset = off;
            pc.swap_halves = swap;
            pc.scale = spec.scale * (m.alpha > 0.f ? m.alpha / float(r) : 1.f);
            pieces[t].push_back(pc);
        }

        if (!unknown.empty()) {
            std::string msg = spec.name + ": unsupported video LoRA keys (" + std::to_string(unknown.size()) + "):";
            for (size_t i = 0; i < unknown.size() && i < 12; ++i) msg += " " + unknown[i];
            fail(msg);
        }
    }

    auto set = std::make_unique<VideoLoraSet>();
    set->key = key;
    set->block_ab.resize(kVideoLoraLayers);
    set->block_active.assign(kVideoLoraLayers, false);

    auto pack = [&](const std::vector<PieceView> &ps, Proj proj, const SafeTensors *builtin_st,
                    std::vector<uint16_t> &A, std::vector<uint16_t> &B, int K) {
        const int in = kVideoLoraIn[proj], out = kVideoLoraOut[proj];
        int total = 0;
        for (const auto &p : ps) total += p.rank;
        if (total == 0) {
            if (K <= 0) K = 1;
            A.assign(size_t(K) * in, 0);
            B.assign(size_t(out) * K, 0);
            return;
        }
        if (K <= 0) K = total;

        auto resolve_views = [&](const PieceView &p, const TensorView *&ta, const TensorView *&tb) {
            if (p.builtin_block >= 0) {
                const std::string a_name = std::string(kProjName[p.builtin_proj]) + ".lora_A";
                const std::string b_name = std::string(kProjName[p.builtin_proj]) + ".lora_B";
                ta = &builtin_st->get(a_name);
                tb = &builtin_st->get(b_name);
            } else {
                ta = p.A;
                tb = p.B;
            }
        };

        // Fast zero-temporary-FP32 path when total <= K (single LoRA or stacked within kernel rank cap).
        if (total <= K) {
            A.assign(size_t(K) * in, 0);
            B.assign(size_t(out) * K, 0);
            std::vector<float> row_tmp;
            int r0 = 0;
            for (const auto &p : ps) {
                const TensorView *ta = nullptr, *tb = nullptr;
                resolve_views(p, ta, tb);
                decode_tensor_bf16_scaled(*ta, A.data() + size_t(r0) * in, 1.f);
                const int rows = int(tb->shape.at(0));
                const int half = out / 2;
                row_tmp.resize(size_t(p.rank));
                for (int o = 0; o < rows; ++o) {
                    int dst = p.row_offset + o;
                    if (p.swap_halves) dst = dst < half ? dst + half : dst - half;
                    decode_row_f32(*tb, size_t(o) * p.rank, p.rank, row_tmp.data());
                    uint16_t *bd = B.data() + size_t(dst) * K + r0;
                    for (int r = 0; r < p.rank; ++r) bd[r] = f32_to_bf16(p.scale * row_tmp[size_t(r)]);
                }
                r0 += p.rank;
            }
            return;
        }

        // Stacked rank > K: materialize FP32 scratch ONLY for this single projection, truncate via exact dual-Gram
        // SVD directly to BF16, and immediately release At/Bt when this call returns.
        std::vector<float> At(size_t(total) * in), Bt(size_t(out) * total, 0.f);
        std::vector<float> row_tmp;
        int r0 = 0;
        for (const auto &p : ps) {
            const TensorView *ta = nullptr, *tb = nullptr;
            resolve_views(p, ta, tb);
            decode_tensor_f32(*ta, At.data() + size_t(r0) * in);
            const int rows = int(tb->shape.at(0));
            const int half = out / 2;
            row_tmp.resize(size_t(p.rank));
            for (int o = 0; o < rows; ++o) {
                int dst = p.row_offset + o;
                if (p.swap_halves) dst = dst < half ? dst + half : dst - half;
                decode_row_f32(*tb, size_t(o) * p.rank, p.rank, row_tmp.data());
                float *bd = Bt.data() + size_t(dst) * total + r0;
                for (int r = 0; r < p.rank; ++r) bd[r] = p.scale * row_tmp[size_t(r)];
            }
            r0 += p.rank;
        }
        row_tmp.clear();
        row_tmp.shrink_to_fit();

        const double kept = truncate_rank_to_bf16(Bt, At, out, in, total, K, K, A, B);
        AXD_LOG("video LoRA rank %d > %d on %s: truncated SVD keeps %.2f%% energy", total, K, kProjName[proj],
                kept * 100.0);
    };

    const unsigned build_threads = std::min(kMaxBuildThreads, std::max(1u, std::thread::hardware_concurrency()));

    // ---- 1. DiT blocks: dynamic work-stealing over active blocks on <= 4 threads (bounded RAM & thermals)
    std::vector<int> active;
    for (int b = 0; b < kVideoLoraLayers; ++b) {
        for (int p = 0; p < 4; ++p) {
            if (pieces.count({false, b, Proj(p)})) {
                active.push_back(b);
                break;
            }
        }
    }
    if (!active.empty()) {
        set->has_blocks = true;
        std::atomic<size_t> next_idx{0};
        std::exception_ptr err;
        std::atomic<bool> failed{false};
        const unsigned nw = unsigned(std::min<size_t>(build_threads, active.size()));
        auto worker = [&] {
            try {
                for (size_t idx; !failed.load(std::memory_order_relaxed) && (idx = next_idx++) < active.size();) {
                    const int b = active[idx];
                    bool need_builtin = false;
                    for (int p = 0; p < 4 && !need_builtin; ++p) {
                        auto it = pieces.find({false, b, Proj(p)});
                        if (it == pieces.end()) continue;
                        for (const auto &pc : it->second)
                            if (pc.builtin_block >= 0) need_builtin = true;
                    }
                    std::unique_ptr<SafeTensors> builtin_st;
                    if (need_builtin) builtin_st = std::make_unique<SafeTensors>(base_.builtin_block_paths[size_t(b)]);
                    for (int p = 0; p < 4; ++p) {
                        auto it = pieces.find({false, b, Proj(p)});
                        pack(it != pieces.end() ? it->second : std::vector<PieceView>{}, Proj(p), builtin_st.get(),
                             set->block_ab[size_t(b)][size_t(2 * p)], set->block_ab[size_t(b)][size_t(2 * p + 1)],
                             kVideoLoraRanks[p]);
                    }
                    if (builtin_st) ::posix_fadvise(builtin_st->fd(), 0, 0, POSIX_FADV_DONTNEED);
                }
            } catch (...) {
                if (!failed.exchange(true)) err = std::current_exception();
            }
        };
        if (nw <= 1) {
            worker();
        } else {
            std::vector<std::thread> pool;
            pool.reserve(nw);
            for (unsigned t = 0; t < nw; ++t) pool.emplace_back(worker);
            for (auto &th : pool) th.join();
        }
        if (err) std::rethrow_exception(err);
        for (int b : active) {
            set->block_active[size_t(b)] = true;
            for (int i = 0; i < 8; ++i) set->host_bytes += set->block_ab[size_t(b)][size_t(i)].size() * 2;
        }
    }

    // ---- 2. Token refiner (2 layers): merge W' = W + B*A on host
    bool refiner_touched = false;
    for (const auto &kv : pieces) refiner_touched |= kv.first.refiner;
    if (refiner_touched) {
        if (base_.shared_path.empty()) fail("video LoRA adapts token_refiner, but shared weight path is unset");
        SafeTensors shared(base_.shared_path);
        set->has_refiner = true;
        for (const auto &kv : pieces) {
            if (!kv.first.refiner) continue;
            const Proj proj = kv.first.proj;
            const int in = kVideoLoraIn[proj], out = kVideoLoraOut[proj];
            std::vector<uint16_t> A, B;
            pack(kv.second, proj, nullptr, A, B, 0);
            const int K = int(A.size() / size_t(in));
            const std::string name = "tr." + std::to_string(kv.first.index) + "." + kRefinerTensorName[proj];
            const auto &w = shared.get(name);
            if (w.dtype != "BF16") fail("expected BF16 token refiner weight for " + name);
            const auto *wp = reinterpret_cast<const uint16_t *>(w.data);
            std::vector<float> Af(A.size());
            for (size_t i = 0; i < A.size(); ++i) Af[i] = bf16_to_f32(A[i]);
            std::vector<uint16_t> merged(size_t(out) * in);
            parallel_for(
                size_t(out),
                [&](size_t o0, size_t o1) {
                    std::vector<float> row(static_cast<size_t>(in));
                    for (size_t o = o0; o < o1; ++o) {
                        for (int k = 0; k < in; ++k) row[size_t(k)] = bf16_to_f32(wp[o * in + k]);
                        for (int r = 0; r < K; ++r) {
                            const float bv = bf16_to_f32(B[o * K + r]);
                            if (bv == 0.f) continue;
                            const float *a = &Af[size_t(r) * in];
#pragma omp simd
                            for (int k = 0; k < in; ++k) row[size_t(k)] += bv * a[k];
                        }
                        for (int k = 0; k < in; ++k) merged[o * in + k] = f32_to_bf16(row[size_t(k)]);
                    }
                },
                build_threads);
            set->host_bytes += merged.size() * 2;
            set->refiner_weights[name] = std::move(merged);
        }
        ::posix_fadvise(shared.fd(), 0, 0, POSIX_FADV_DONTNEED);
    }

    // ---- 3. AdaLN overrides (blocks.0..49 & final_layer)
    if (!adaln_mods.empty()) {
        if (!base_.adaln_w || !base_.adaln_b || !base_.final_adaln_w || !base_.final_adaln_b)
            fail("video LoRA adapts adaln_proj, but base AdaLN weights were not provided");
        set->has_adaln = true;
        set->adaln_w.resize(kVideoLoraLayers);
        set->adaln_b.resize(kVideoLoraLayers);
        std::vector<int> blk_idxs;
        for (const auto &kv : adaln_mods) {
            if (kv.first < 0) {
                merge_adaln_host(*base_.final_adaln_w, *base_.final_adaln_b, kv.second, kFinalAdalnRows,
                                 set->final_adaln_w, set->final_adaln_b);
                set->host_bytes += (set->final_adaln_w.size() + set->final_adaln_b.size()) * 2;
            } else {
                blk_idxs.push_back(kv.first);
            }
        }
        parallel_for(
            blk_idxs.size(),
            [&](size_t i0, size_t i1) {
                for (size_t i = i0; i < i1; ++i) {
                    const int b = blk_idxs[i];
                    merge_adaln_host((*base_.adaln_w)[size_t(b)], (*base_.adaln_b)[size_t(b)], adaln_mods.at(b),
                                     kAdalnRows, set->adaln_w[size_t(b)], set->adaln_b[size_t(b)]);
                }
            },
            build_threads);
        for (int b : blk_idxs)
            set->host_bytes += (set->adaln_w[size_t(b)].size() + set->adaln_b[size_t(b)].size()) * 2;
    }

    // Advise kernel to drop read-once LoRA safetensors pages from page cache so NPU DMA/CMM has maximum free RAM.
    for (const auto &st : open_files) ::posix_fadvise(st->fd(), 0, 0, POSIX_FADV_DONTNEED);

    return set;
}

}  // namespace axd
