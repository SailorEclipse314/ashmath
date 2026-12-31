// Sharing work between the processor's cores.
#pragma once

#include <cstddef>
#include <functional>

namespace ash {

// Called now and then during long work. Lets Ctrl-C stop it. It does nothing
// on other threads than the main one, so jobs given to in_parallel may call it.
inline void (*check_interrupt)() = [] {};

// Runs job(0) ... job(count - 1), in any order, on as many cores as the work is
// worth. nanoseconds is roughly what it all takes on one core. If jobs throw,
// the rest are skipped and one of the exceptions is thrown here.
void in_parallel(std::size_t count, double nanoseconds,
                 const std::function<void(std::size_t)>& job);

// How many cores in_parallel may use: all of them, unless set_cores asks for another number.
// set_cores(0) goes back to all.
std::size_t cores();
void set_cores(std::size_t count);

}  // namespace ash
