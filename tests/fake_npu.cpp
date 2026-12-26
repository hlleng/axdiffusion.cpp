// Host stand-in for the NPU wrapper (npu.hpp): device memory is ordinary memory, so the backend-independent
// runtime pieces (arena, layer streaming, tensor banks placed in an arena) can be tested without a board.
#include <atomic>
#include <cerrno>
#include <cstdlib>
#include <cstring>
#include <functional>
#include <unistd.h>

#include "arena.hpp"
#include "common.hpp"
#include "npu.hpp"
#include "direct_io.hpp"

namespace axd {

size_t g_fake_max_block = 0;      // tests set this to exercise the multi-slab path
std::atomic<size_t> g_fake_live_bytes{0};    // device bytes currently allocated
std::atomic<size_t> g_fake_allocations{0};   // DeviceBuffer constructions so far
std::atomic<int> g_fake_read_delay_us{0};    // slow disk
std::atomic<int> g_fake_fail_read_after{-1}; // fail the n-th read from now (-1: never)

using FakeKernelFn = std::function<void(const std::string &path, const Bindings &inputs, const Bindings &outputs)>;
FakeKernelFn g_fake_kernel_fn;

struct FakeModelIO {
    std::vector<std::pair<std::string, size_t>> inputs;
    std::vector<std::pair<std::string, size_t>> outputs;
};
using FakeModelIOFn = std::function<FakeModelIO(const std::string &path)>;
FakeModelIOFn g_fake_model_io_fn;

Runtime::Runtime(int device) : device_(device) {}
Runtime::~Runtime() = default;
void Runtime::cmm(size_t &used, size_t &total) const {
    used = g_fake_live_bytes.load();
    total = size_t(64) << 30;
}
void Runtime::bind_thread() const {}
void Runtime::bind_current_thread() {}

Stream::Stream() = default;
Stream::~Stream() = default;
void Stream::sync() {}

Model::Model(const std::string &path) : path_(path) {
    if (g_fake_model_io_fn) {
        auto io = g_fake_model_io_fn(path_);
        for (const auto &kv : io.inputs) inputs_.push_back({kv.first, kv.second});
        for (const auto &kv : io.outputs) outputs_.push_back({kv.first, kv.second});
    }
}
Model::~Model() = default;
void Model::run(const Bindings &inputs, const Bindings &outputs) {
    if (g_fake_kernel_fn) g_fake_kernel_fn(path_, inputs, outputs);
}
void Model::submit(Stream &, const Bindings &inputs, const Bindings &outputs) {
    if (g_fake_kernel_fn) g_fake_kernel_fn(path_, inputs, outputs);
}
bool Model::has_input(const std::string &name) const {
    for (const auto &i : inputs_)
        if (i.name == name) return true;
    return false;
}
size_t Model::input_size(const std::string &name) const {
    for (const auto &i : inputs_)
        if (i.name == name) return size_t(i.size);
    return 0;
}
size_t Model::output_size(const std::string &name) const {
    for (const auto &o : outputs_)
        if (o.name == name) return size_t(o.size);
    return 0;
}
std::vector<std::string> Model::input_names() const {
    std::vector<std::string> r;
    for (const auto &i : inputs_) r.push_back(i.name);
    return r;
}
std::vector<std::string> Model::output_names() const {
    std::vector<std::string> r;
    for (const auto &o : outputs_) r.push_back(o.name);
    return r;
}
std::string Model::describe() const { return path_; }
void Model::bind(const Bindings &, const Bindings &) {}
Buf Model::default_output(const std::string &, size_t) { return Buf(); }

Buf Buf::view(size_t offset, size_t n) const {
    if (offset + n > size) fail("device buffer view out of range");
    return Buf(static_cast<uint8_t *>(ptr) + offset, n);
}
void Buf::upload(const void *host, size_t n, size_t offset) const {
    if (offset + n > size) fail("upload larger than device buffer");
    std::memcpy(static_cast<uint8_t *>(ptr) + offset, host, n);
}
void Buf::download(void *host, size_t n, size_t offset) const {
    if (offset + n > size) fail("download larger than device buffer");
    std::memcpy(host, static_cast<uint8_t *>(ptr) + offset, n);
}
void Buf::copy_from(const Buf &src, size_t n, size_t dst_offset, size_t src_offset) const {
    std::memmove(static_cast<uint8_t *>(ptr) + dst_offset, static_cast<uint8_t *>(src.ptr) + src_offset, n);
}
void Buf::fill_zero() const { std::memset(ptr, 0, size); }

DeviceBuffer::DeviceBuffer(size_t size, const std::string &name) : size_(size) {
    if (g_fake_max_block && size > g_fake_max_block) fail("device buffer " + name + " is larger than one block");
    // page aligned, like real device memory
    if (::posix_memalign(&ptr_, 4096, size ? size : 1) != 0) fail("out of host memory");
    g_fake_live_bytes += size;
    ++g_fake_allocations;
}
DeviceBuffer::~DeviceBuffer() {
    if (ptr_) g_fake_live_bytes -= size_;
    std::free(ptr_);
}
DeviceBuffer::DeviceBuffer(DeviceBuffer &&o) noexcept : ptr_(o.ptr_), size_(o.size_) {
    o.ptr_ = nullptr;
    o.size_ = 0;
}
DeviceBuffer &DeviceBuffer::operator=(DeviceBuffer &&o) noexcept {
    if (this != &o) {
        if (ptr_) g_fake_live_bytes -= size_;
        std::free(ptr_);
        ptr_ = o.ptr_;
        size_ = o.size_;
        o.ptr_ = nullptr;
        o.size_ = 0;
    }
    return *this;
}

size_t device_max_block() { return g_fake_max_block; }

void device_read_file(const Buf &dst, int fd, uint64_t offset, size_t n) {
    if (n > dst.size) fail("device_read_file: range larger than the device buffer");
    if (g_fake_fail_read_after >= 0 && g_fake_fail_read_after.fetch_sub(1) == 0) fail("injected read failure");
    if (int us = g_fake_read_delay_us) ::usleep(useconds_t(us));
    read_file_direct(fd, offset, n, [&](const uint8_t *data, size_t done, size_t len) {
        std::memcpy(static_cast<uint8_t *>(dst.ptr) + done, data, len);
    });
}

// TensorBank: the same logic as the real backends, with device_read_file as the file path.
void TensorBank::add(const std::string &name, const void *src, size_t size) {
    if (allocated_) fail("tensor bank " + name_ + " already materialized");
    size_t offset = (total_ + 255) / 256 * 256;
    pending_.push_back({name, offset, src, size});
    specs_.push_back(pending_.back());
    total_ = offset + size;
}
void TensorBank::add_file(const std::string &name, int fd, uint64_t file_offset, size_t size) {
    if (allocated_) fail("tensor bank " + name_ + " already materialized");
    size_t offset = (total_ + 255) / 256 * 256;
    pending_.push_back({name, offset, nullptr, size, fd, file_offset});
    specs_.push_back(pending_.back());
    total_ = offset + size;
}
void TensorBank::place_in(Arena &arena) {
    if (allocated_) fail("tensor bank " + name_ + " already materialized");
    arena_ = &arena;
}
void TensorBank::allocate() {
    if (allocated_) return;
    allocated_ = true;
    if (arena_) {
        for (auto &p : pending_) entries_[p.name] = arena_->alloc(p.size, 256);
        return;
    }
    storage_.emplace_back(total_, name_);
    Buf all = storage_.front().buf();
    for (auto &p : pending_) entries_[p.name] = all.view(p.offset, p.size);
}
void TensorBank::unload() {
    if (!arena_) fail("tensor bank " + name_ + " is not placed in an arena");
    entries_.clear();
    pending_ = specs_;
    allocated_ = false;
}

void TensorBank::fill() { materialize(); }
void TensorBank::materialize() {
    allocate();
    for (auto &p : pending_) {
        const Buf dst = entries_.at(p.name);
        if (p.src) dst.upload(p.src, p.size);
        else if (p.fd >= 0) device_read_file(dst, p.fd, p.file_offset, p.size);
    }
    pending_.clear();
}
Buf TensorBank::get(const std::string &name) const {
    auto it = entries_.find(name);
    if (it == entries_.end()) fail("tensor '" + name + "' not found in bank " + name_);
    return it->second;
}

void materialize_parallel(const std::vector<TensorBank *> &banks, unsigned) {
    for (TensorBank *b : banks)
        if (b) b->materialize();
}

}  // namespace axd
