#include "job_queue.hpp"

#include <algorithm>
#include <chrono>
#include <random>

#include "common.hpp"

namespace axd {

const char *job_state_name(JobState s) {
    switch (s) {
        case JobState::queued: return "queued";
        case JobState::running: return "running";
        case JobState::done: return "succeeded";
        case JobState::failed: return "failed";
        case JobState::cancelled: return "cancelled";
    }
    return "unknown";
}

JobQueue::JobQueue(ModelPlugin &model, size_t keep_finished) : model_(model), keep_(keep_finished) {
    thread_ = std::thread([this] { worker(); });
}

JobQueue::~JobQueue() {
    shutdown();
    if (thread_.joinable()) thread_.join();
}

std::shared_ptr<Job> JobQueue::submit(Request req) {
    auto job = std::make_shared<Job>();
    job->request = std::move(req);
    job->created = now_s();
    std::lock_guard<std::mutex> lk(mu_);
    if (stop_) fail("server is shutting down");
    static std::mt19937_64 rng(std::random_device{}());
    char id[48];
    std::snprintf(id, sizeof(id), "job_%06llu_%08llx", (unsigned long long)next_id_++,
                  (unsigned long long)(rng() & 0xFFFFFFFFull));
    job->id = id;
    job->position = int(queue_.size());
    Job *raw = job.get();
    job->progress.report = [this, raw](const std::string &stage, int step, int total) {
        std::lock_guard<std::mutex> l(mu_);
        if (stage == "two-stage") raw->two_stage = true;
        raw->stage = stage;
        raw->step = step;
        raw->total = total;
        ++updates_[raw];
        done_cv_.notify_all();
    };
    jobs_[job->id] = job;
    queue_.push_back(QueueItem{job, nullptr});
    cv_.notify_one();
    return job;
}

BatchSubmission JobQueue::submit_batch(Request req, const std::vector<uint64_t> &seeds) {
    if (seeds.empty() || seeds.size() > 8) fail("batch seeds count must be between 1 and 8");
    const double created = now_s();
    auto bw = std::make_shared<BatchWork>();
    bw->request = std::move(req);
    bw->request.seeds = seeds;
    bw->request.seed = seeds[0];
    bw->progress = std::make_shared<Progress>();

    // Lightweight metadata template for child jobs (avoid duplicating raw RGB input images K times).
    Request child_meta;
    child_meta.task = bw->request.task;
    child_meta.prompt = bw->request.prompt;
    child_meta.negative_prompt = bw->request.negative_prompt;
    child_meta.width = bw->request.width;
    child_meta.height = bw->request.height;
    child_meta.frames = bw->request.frames;
    child_meta.fps = bw->request.fps;
    child_meta.steps = bw->request.steps;
    child_meta.stop_step = bw->request.stop_step;
    child_meta.seed_mode = bw->request.seed_mode;
    child_meta.cfg = bw->request.cfg;
    child_meta.loras = bw->request.loras;
    child_meta.keyframe_indices = bw->request.keyframe_indices;
    child_meta.refine_steps = bw->request.refine_steps;

    std::lock_guard<std::mutex> lk(mu_);
    if (stop_) fail("server is shutting down");
    static std::mt19937_64 rng(std::random_device{}());
    char bid[48];
    std::snprintf(bid, sizeof(bid), "batch_%06llu_%08llx", (unsigned long long)next_batch_id_++,
                  (unsigned long long)(rng() & 0xFFFFFFFFull));
    bw->batch_id = bid;
    const int pos = int(queue_.size());
    bw->children.reserve(seeds.size());
    for (size_t i = 0; i < seeds.size(); ++i) {
        auto child = std::make_shared<Job>();
        char id[48];
        std::snprintf(id, sizeof(id), "job_%06llu_%08llx", (unsigned long long)next_id_++,
                      (unsigned long long)(rng() & 0xFFFFFFFFull));
        child->id = id;
        child->batch_id = bw->batch_id;
        child->batch_index = int(i);
        child->request = child_meta;
        child->request.seed = seeds[i];
        child->created = created;
        child->position = pos;
        jobs_[child->id] = child;
        bw->children.push_back(std::move(child));
    }
    std::weak_ptr<BatchWork> weak_bw = bw;
    bw->progress->report = [this, weak_bw](const std::string &stage, int step, int total) {
        auto strong = weak_bw.lock();
        if (!strong) return;
        std::lock_guard<std::mutex> l(mu_);
        for (auto &child : strong->children) {
            if (child->state != JobState::running) continue;
            if (stage == "two-stage") child->two_stage = true;
            child->stage = stage;
            child->step = step;
            child->total = total;
            ++updates_[child.get()];
        }
        done_cv_.notify_all();
    };
    batches_[bw->batch_id] = bw;
    queue_.push_back(QueueItem{nullptr, bw});
    cv_.notify_one();
    return BatchSubmission{bw->batch_id, bw->children};
}

std::shared_ptr<Job> JobQueue::find(const std::string &id) {
    std::lock_guard<std::mutex> lk(mu_);
    auto it = jobs_.find(id);
    return it == jobs_.end() ? nullptr : it->second;
}

std::vector<std::shared_ptr<Job>> JobQueue::recent(size_t limit) const {
    std::lock_guard<std::mutex> lk(mu_);
    std::vector<std::shared_ptr<Job>> out;
    out.reserve(limit ? std::min(limit, jobs_.size()) : jobs_.size());
    for (auto it = jobs_.rbegin(); it != jobs_.rend() && (!limit || out.size() < limit); ++it)
        out.push_back(it->second);
    std::sort(out.begin(), out.end(), [](const auto &a, const auto &b) {
        if (a->created != b->created) return a->created > b->created;
        return a->id > b->id;
    });
    return out;
}

bool JobQueue::cancel(const std::string &id) {
    std::lock_guard<std::mutex> lk(mu_);
    std::shared_ptr<BatchWork> bw;
    auto bit = batches_.find(id);
    if (bit != batches_.end()) {
        bw = bit->second;
    } else {
        auto it = jobs_.find(id);
        if (it == jobs_.end()) return false;
        auto &job = it->second;
        if (!job->batch_id.empty()) {
            auto b2 = batches_.find(job->batch_id);
            if (b2 != batches_.end()) bw = b2->second;
            else {
                job->progress.cancel = true;
                return true;
            }
        } else {
            job->progress.cancel = true;
            if (job->state == JobState::queued) {
                for (auto q = queue_.begin(); q != queue_.end(); ++q)
                    if (q->single && q->single.get() == job.get()) {
                        queue_.erase(q);
                        break;
                    }
                job->state = JobState::cancelled;
                job->finished = now_s();
                finished_order_.push_back(job->id);
                ++updates_[job.get()];
                prune_finished_locked();
                done_cv_.notify_all();
            }
            return true;
        }
    }

    // Cancel entire lockstep batch (works identically via batch_id or any child job_id).
    bw->progress->cancel = true;
    for (auto &child : bw->children) child->progress.cancel = true;
    bool removed_from_queue = false;
    for (auto q = queue_.begin(); q != queue_.end(); ++q) {
        if (q->batch && q->batch.get() == bw.get()) {
            queue_.erase(q);
            removed_from_queue = true;
            break;
        }
    }
    if (removed_from_queue) {
        const double finished = now_s();
        for (auto &child : bw->children) {
            if (child->state == JobState::queued) {
                child->state = JobState::cancelled;
                child->finished = finished;
                finished_order_.push_back(child->id);
                ++updates_[child.get()];
            }
        }
        prune_finished_locked();
        done_cv_.notify_all();
    }
    return true;
}

bool JobQueue::wait(const std::shared_ptr<Job> &job, double timeout_s) {
    std::unique_lock<std::mutex> lk(mu_);
    return done_cv_.wait_for(lk, std::chrono::duration<double>(timeout_s), [&] {
        return job->state != JobState::queued && job->state != JobState::running;
    });
}

uint64_t JobQueue::wait_update(const std::shared_ptr<Job> &job, uint64_t seen, double timeout_s) {
    std::unique_lock<std::mutex> lk(mu_);
    done_cv_.wait_for(lk, std::chrono::duration<double>(timeout_s), [&] { return updates_[job.get()] != seen; });
    return updates_[job.get()];
}

namespace {
std::string shape_key(const Request &r) {
    return std::string(task_name(r.task)) + "|" + std::to_string(r.width) + "x" + std::to_string(r.height) + "|" +
           std::to_string(r.images.size()) + "|" + (r.loras.empty() ? "" : "lora") + "|" +
           std::to_string(r.refine_steps) + "|" + std::to_string(r.stop_step) + "|" +
           std::to_string(r.seeds.empty() ? 1 : r.seeds.size());
}
}  // namespace

std::vector<QueueEntry> JobQueue::snapshot() const {
    std::lock_guard<std::mutex> lk(mu_);
    std::vector<QueueEntry> out;
    const double now = now_s();
    double ahead = 0;
    auto add = [&](const Job &j, const Request &shape_req, bool running, bool advance_ahead) {
        QueueEntry e;
        e.id = j.id;
        e.task = task_name(j.request.task);
        e.stage = j.stage;
        e.running = running;
        e.width = j.request.width;
        e.height = j.request.height;
        e.step = j.step;
        e.total = j.total;
        e.waited_s = now - j.created;
        e.elapsed_s = running ? now - j.started : 0;
        auto it = typical_s_.find(shape_key(shape_req));
        e.expect_s = it != typical_s_.end() ? it->second : mean_s_;
        e.start_in_s = running ? 0 : ahead;
        if (advance_ahead) ahead += running ? std::max(1.0, e.expect_s - e.elapsed_s) : e.expect_s;
        out.push_back(std::move(e));
    };
    if (running_) add(*running_, running_->request, true, true);
    if (running_batch_) {
        bool first = true;
        for (auto &c : running_batch_->children) {
            if (c->state != JobState::running) continue;
            add(*c, running_batch_->request, true, first);
            first = false;
        }
    }
    for (auto &item : queue_) {
        if (item.single) {
            add(*item.single, item.single->request, false, true);
        } else if (item.batch) {
            bool first = true;
            for (auto &c : item.batch->children) {
                add(*c, item.batch->request, false, first);
                first = false;
            }
        }
    }
    return out;
}

size_t JobQueue::pending() const {
    std::lock_guard<std::mutex> lk(mu_);
    return queue_.size();
}

void JobQueue::shutdown() {
    std::lock_guard<std::mutex> lk(mu_);
    if (stop_) return;
    stop_ = true;
    const double finished = now_s();
    for (auto &item : queue_) {
        if (item.single) {
            item.single->state = JobState::cancelled;
            item.single->error = "server shutting down";
            item.single->finished = finished;
            ++updates_[item.single.get()];
        } else if (item.batch) {
            item.batch->progress->cancel = true;
            for (auto &child : item.batch->children) {
                child->state = JobState::cancelled;
                child->error = "server shutting down";
                child->finished = finished;
                ++updates_[child.get()];
            }
        }
    }
    queue_.clear();
    cv_.notify_all();
    done_cv_.notify_all();
}

void JobQueue::prune_finished_locked() {
    while (finished_order_.size() > keep_) {
        auto it = jobs_.find(finished_order_.front());
        if (it != jobs_.end()) {
            updates_.erase(it->second.get());
            jobs_.erase(it);
        }
        finished_order_.pop_front();
    }
    for (auto it = batches_.begin(); it != batches_.end();) {
        const auto &bw = it->second;
        bool active = (running_batch_.get() == bw.get());
        if (!active) {
            for (const auto &q : queue_)
                if (q.batch.get() == bw.get()) {
                    active = true;
                    break;
                }
        }
        bool any_child_known = false;
        if (!active) {
            for (const auto &c : bw->children)
                if (jobs_.count(c->id)) {
                    any_child_known = true;
                    break;
                }
        }
        if (!active && !any_child_known) it = batches_.erase(it);
        else ++it;
    }
}

void JobQueue::sample_cmm() {
    try {
        size_t used = 0, total = 0;
        model_.runtime().cmm(used, total);
        cmm_used_ = used;
        cmm_total_ = total;
    } catch (const std::exception &) {
    }
}

void JobQueue::worker() {
    model_.runtime().bind_thread();  // this thread owns the NPU
    sample_cmm();
    for (;;) {
        QueueItem item;
        {
            std::unique_lock<std::mutex> lk(mu_);
            cv_.wait(lk, [&] { return stop_ || !queue_.empty(); });
            if (queue_.empty()) return;  // stop requested and nothing left
            item = std::move(queue_.front());
            queue_.pop_front();
            const double started = now_s();
            if (item.single) {
                item.single->state = JobState::running;
                item.single->started = started;
                running_ = item.single;
                ++updates_[item.single.get()];
            } else if (item.batch) {
                running_batch_ = item.batch;
                for (auto &c : item.batch->children) {
                    c->state = JobState::running;
                    c->started = started;
                    ++updates_[c.get()];
                }
            }
            done_cv_.notify_all();
        }
        if (item.single) {
            auto &job = item.single;
            JobState final_state = JobState::done;
            std::string error;
            Result result;
            try {
                result = model_.run(job->request, job->progress);
            } catch (const Cancelled &) {
                final_state = JobState::cancelled;
            } catch (const std::exception &e) {
                final_state = JobState::failed;
                error = e.what();
            }
            sample_cmm();
            std::lock_guard<std::mutex> lk(mu_);
            job->result = std::move(result);
            job->state = final_state;
            job->error = error;
            job->finished = now_s();
            running_.reset();
            if (final_state == JobState::done) {
                ++served_;
                const double took = job->finished - job->started;
                typical_s_[shape_key(job->request)] = took;
                mean_s_ = (mean_s_ * mean_n_ + took) / (mean_n_ + 1);
                ++mean_n_;
            }
            ++updates_[job.get()];
            finished_order_.push_back(job->id);
            prune_finished_locked();
            done_cv_.notify_all();
        } else if (item.batch) {
            auto &bw = item.batch;
            const double batch_started = bw->children.empty() ? now_s() : bw->children.front()->started;
            JobState final_state = JobState::done;
            std::string error;
            try {
                model_.run_batch(bw->request, *bw->progress, [&](size_t idx, Result &&res) {
                    if (idx >= bw->children.size()) return;
                    std::lock_guard<std::mutex> lk(mu_);
                    auto &child = bw->children[idx];
                    if (child->state == JobState::running) {
                        child->result = std::move(res);
                        child->state = JobState::done;
                        child->finished = now_s();
                        ++served_;
                        ++updates_[child.get()];
                        done_cv_.notify_all();
                    }
                });
            } catch (const Cancelled &) {
                final_state = JobState::cancelled;
            } catch (const std::exception &e) {
                final_state = JobState::failed;
                error = e.what();
            }
            sample_cmm();
            std::lock_guard<std::mutex> lk(mu_);
            const double finished = now_s();
            for (auto &child : bw->children) {
                if (child->state == JobState::running) {
                    child->state = final_state == JobState::done ? JobState::failed : final_state;
                    child->error = final_state == JobState::done ? "batch item produced no result" : error;
                    child->finished = finished;
                    ++updates_[child.get()];
                }
                finished_order_.push_back(child->id);
            }
            running_batch_.reset();
            if (final_state == JobState::done) {
                const double took = finished - batch_started;
                typical_s_[shape_key(bw->request)] = took;
                mean_s_ = (mean_s_ * mean_n_ + took) / (mean_n_ + 1);
                ++mean_n_;
            }
            prune_finished_locked();
            done_cv_.notify_all();
        }
    }
}

}  // namespace axd
