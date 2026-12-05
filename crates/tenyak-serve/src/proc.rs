//! Running helper processes (`curl`, `ffprobe`, `ffmpeg`) with a deadline.

use std::process::{Child, ExitStatus};
use std::time::{Duration, Instant};

/// Wait for `child`, killing it if it is still running after `limit`.
/// `None` when it had to be killed or could not be waited on.
pub fn wait_with_deadline(child: &mut Child, limit: Duration) -> Option<ExitStatus> {
    let end = Instant::now() + limit;
    loop {
        match child.try_wait() {
            Ok(Some(s)) => return Some(s),
            Ok(None) => {}
            Err(_) => return None,
        }
        if Instant::now() >= end {
            let _ = child.kill();
            let _ = child.wait();
            return None;
        }
        std::thread::sleep(Duration::from_millis(10));
    }
}

/// Kill `child` after `limit` unless `done` is set first; for a child whose
/// output is being read on the calling thread.
pub fn watchdog(pid: u32, limit: Duration, done: std::sync::Arc<std::sync::atomic::AtomicBool>) {
    std::thread::spawn(move || {
        let end = Instant::now() + limit;
        while Instant::now() < end {
            if done.load(std::sync::atomic::Ordering::Relaxed) {
                return;
            }
            std::thread::sleep(Duration::from_millis(50));
        }
        if !done.load(std::sync::atomic::Ordering::Relaxed) {
            // SAFETY: plain kill(2) on a pid we spawned and have not reaped.
            unsafe {
                libc::kill(pid as libc::pid_t, libc::SIGKILL);
            }
        }
    });
}
