#include "parallel.hpp"

#include <algorithm>
#include <atomic>
#include <chrono>
#include <condition_variable>
#include <exception>
#include <mutex>
#include <system_error>
#include <thread>

#ifndef _WIN32
#include <unistd.h>
#endif

namespace ash {
namespace {

long process() {
#ifdef _WIN32
    return 0;
#else
    return (long)getpid();
#endif
}

// Threads that wait for work, since starting new ones each time is slow.
class Team {
public:
    // Runs work here and on up to `helpers` other threads, and waits for them.
    void run(std::size_t helpers, const std::function<void(bool)>& work) {
        hire(helpers);
        {
            std::lock_guard<std::mutex> hold(lock_);
            work_ = &work;
            wanted_ = std::min(helpers, size_);
        }
        wake_.notify_all();
        work(true);
        wait_a_little([&] { return running_ == 0; });
        std::unique_lock<std::mutex> hold(lock_);
        wanted_ = 0;
        done_.wait(hold, [&] { return running_ == 0; });
    }

private:
    // The next piece of work often comes within microseconds, and going to sleep takes longer than that.
    template <class Done>
    static void wait_a_little(Done done) {
        auto end = std::chrono::steady_clock::now() + std::chrono::microseconds(50);
        while (!done() && std::chrono::steady_clock::now() < end) std::this_thread::yield();
    }

    void hire(std::size_t helpers) {
        try {
            for (; size_ < helpers; size_++) std::thread([this] { serve(); }).detach();
        } catch (const std::system_error&) {   // no more threads: go on with these
        }
    }

    void serve() {
        std::unique_lock<std::mutex> hold(lock_);
        for (;;) {
            wake_.wait(hold, [&] { return wanted_ > 0; });
            wanted_--;
            running_++;
            const std::function<void(bool)>& work = *work_;
            hold.unlock();
            work(false);
            hold.lock();
            if (--running_ == 0) done_.notify_one();
            hold.unlock();
            wait_a_little([&] { return wanted_ > 0; });
            hold.lock();
        }
    }

    std::mutex lock_;
    std::condition_variable wake_, done_;
    const std::function<void(bool)>* work_ = nullptr;
    std::size_t size_ = 0;
    std::atomic<std::size_t> wanted_{0}, running_{0};          // changed only with lock_
};

// Never deleted, because its threads may still be waiting when Python exits.
// A forked process has none of the threads, so it needs a new team.
Team& team() {
    static Team* made = new Team;
    static long owner = process();
    if (owner != process()) {
        made = new Team;
        owner = process();
    }
    return *made;
}

std::atomic<bool> busy{false};
std::atomic<std::size_t> wanted_cores{0};

}  // namespace

std::size_t cores() {
    static const std::size_t all = std::max(1u, std::thread::hardware_concurrency());
    std::size_t wanted = wanted_cores;
    return wanted ? wanted : all;
}

void set_cores(std::size_t count) { wanted_cores = count; }

void in_parallel(std::size_t count, double nanoseconds,
                 const std::function<void(std::size_t)>& job) {
    constexpr double WORTH_A_THREAD = 10e3;
    std::size_t workers = std::min(cores(), count);
    if (nanoseconds < WORTH_A_THREAD * (double)workers)
        workers = (std::size_t)(nanoseconds / WORTH_A_THREAD);
    // The team may be busy if this is called while handling a signal.
    if (workers < 2 || busy.exchange(true)) {
        for (std::size_t i = 0; i < count; i++) {
            check_interrupt();
            job(i);
        }
        return;
    }

    std::atomic<std::size_t> next{0};
    std::atomic<bool> stop{false};
    std::exception_ptr error;
    std::mutex lock;
    const std::function<void(bool)> work = [&](bool main) {
        try {
            for (std::size_t i; !stop && (i = next++) < count;) {
                if (main) check_interrupt();
                job(i);
            }
        } catch (...) {
            std::lock_guard<std::mutex> hold(lock);
            if (!error) error = std::current_exception();
            stop = true;
        }
    };
    team().run(workers - 1, work);
    busy = false;
    if (error) std::rethrow_exception(error);
}

}  // namespace ash
