//! `SIGTERM` / `SIGINT` for a graceful shutdown, without a signal handler.
//!
//! [`block_termination`] blocks both signals in the calling thread; every
//! thread spawned after it inherits the mask, so neither signal's default
//! action (kill the process) can fire anywhere.  One thread then takes them
//! with `sigwait` ([`wait`]) and does the shutdown in ordinary code.  Child
//! processes (`curl`, `ffmpeg`) are unaffected: `std::process::Command`
//! resets the signal mask in the child.

/// Block `SIGTERM` and `SIGINT` in this thread and in every thread it spawns
/// from now on.  Call it first thing in `main`, before any thread exists.
pub fn block_termination() -> libc::sigset_t {
    // SAFETY: a zeroed sigset_t is initialised by sigemptyset before use;
    // the calls only read and write that local set and this thread's mask.
    unsafe {
        let mut set: libc::sigset_t = std::mem::zeroed();
        libc::sigemptyset(&mut set);
        libc::sigaddset(&mut set, libc::SIGTERM);
        libc::sigaddset(&mut set, libc::SIGINT);
        libc::pthread_sigmask(libc::SIG_BLOCK, &set, std::ptr::null_mut());
        set
    }
}

/// Wait for one of the signals in `set` (blocked beforehand) and return it.
pub fn wait(set: &libc::sigset_t) -> i32 {
    loop {
        let mut sig: libc::c_int = 0;
        // SAFETY: `set` is a valid, initialised signal set; `sig` is a local.
        if unsafe { libc::sigwait(set, &mut sig) } == 0 {
            return sig;
        }
    }
}

/// Exit at once, without `atexit` handlers: tearing down the CUDA runtime
/// under an engine thread that is mid-step would fail that step, and the
/// streams would end with an error event instead of simply being cut.
pub fn exit_now(code: i32) -> ! {
    // SAFETY: _exit(2) takes no pointers and does not return.
    unsafe { libc::_exit(code) }
}

pub fn name(sig: i32) -> &'static str {
    match sig {
        libc::SIGTERM => "SIGTERM",
        libc::SIGINT => "SIGINT",
        _ => "signal",
    }
}
