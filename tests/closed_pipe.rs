//! A reader that closes after one line has what it needs.
//!
//! Every subcommand that writes the standard output is run as a child. The
//! test reads one line and closes the pipe. The child has more to write, so
//! the next write meets a closed pipe. A full disk is a different error and
//! still has to be reported.

use std::io::{BufRead, BufReader, Write};
use std::os::unix::io::AsRawFd;
use std::path::Path;
use std::process::{Command, Stdio};
use std::time::{Duration, Instant};

/// Requested pipe capacity. The kernel rounds it up to a page.
const PIPE_CAPACITY: i32 = 4096;
const F_SETPIPE_SZ: i32 = 1031;
const F_GETPIPE_SZ: i32 = 1032;

struct Case {
    name: &'static str,
    args: Vec<String>,
    stdin: String,
}

#[test]
fn a_reader_that_closes_after_one_line_ends_quietly() {
    let dir = std::env::temp_dir().join(format!("landfold-pipe-{}", std::process::id()));
    std::fs::create_dir_all(&dir).expect("temp directory");
    let mut failures = Vec::new();
    for case in cases(&dir) {
        let outcome = run(&case);
        let stderr = outcome.stderr;
        let interrupted = !outcome.status.success()
            || stderr.contains("Error:")
            || stderr.contains("panic")
            || stderr.contains("Broken pipe");
        if interrupted {
            failures.push(format!(
                "{} status {} first {:?} stderr {}",
                case.name, outcome.status, outcome.first, stderr
            ));
        }
    }
    let _ = std::fs::remove_dir_all(&dir);
    assert!(
        failures.is_empty(),
        "a closed pipe was reported:\n{}",
        failures.join("\n")
    );
}

#[test]
fn a_full_disk_is_still_reported() {
    let full = std::fs::File::options()
        .write(true)
        .open("/dev/full")
        .expect("full device");
    let mut child = Command::new(env!("CARGO_BIN_EXE_landfold"))
        .args(["dist", "-D", "1"])
        .stdin(Stdio::piped())
        .stdout(full)
        .stderr(Stdio::piped())
        .spawn()
        .expect("spawn");
    child
        .stdin
        .as_mut()
        .expect("stdin")
        .write_all(b"0\n1\n2\n")
        .expect("write stdin");
    drop(child.stdin.take());
    let output = child.wait_with_output().expect("wait");
    assert!(
        !output.status.success(),
        "a full disk exited {}",
        output.status
    );
    let stderr = String::from_utf8_lossy(&output.stderr);
    assert!(
        stderr.contains("Error:"),
        "a full disk produced no error text: {stderr}"
    );
}

fn cases(dir: &Path) -> Vec<Case> {
    let refs = write_file(dir, "refs", "0\n1\n");
    let high = write_file(dir, "high", "0\n1\n2\n3\n");
    let low = write_file(dir, "low", "0 0\n1 0\n0 1\n1 1\n");
    let points = column(3000);
    let mut cases = vec![
        Case {
            name: "embed",
            args: vec![
                "embed".into(),
                "-D".into(),
                "1".into(),
                "-d".into(),
                "1".into(),
                "--axis".into(),
                refs.clone(),
                "--steps".into(),
                "0".into(),
            ],
            stdin: points.clone(),
        },
        Case {
            name: "project",
            args: vec![
                "project".into(),
                "-D".into(),
                "1".into(),
                "-d".into(),
                "1".into(),
                "--axis".into(),
                refs.clone(),
                "--high-file".into(),
                high,
                "--low-file".into(),
                low.clone(),
            ],
            stdin: points.clone(),
        },
        Case {
            name: "landmarks",
            args: vec![
                "landmarks".into(),
                "-D".into(),
                "1".into(),
                "-n".into(),
                "3000".into(),
            ],
            stdin: points,
        },
        Case {
            name: "dist",
            args: vec!["dist".into(), "-D".into(), "1".into()],
            stdin: column(80),
        },
        Case {
            name: "mds",
            args: vec![
                "mds".into(),
                "-D".into(),
                "1".into(),
                "-d".into(),
                "1".into(),
                "--distances".into(),
            ],
            stdin: column(80),
        },
        Case {
            name: "fes",
            args: vec![
                "fes".into(),
                "--nx".into(),
                "40".into(),
                "--ny".into(),
                "30".into(),
            ],
            stdin: "0 0\n1 0\n0 1\n1 1\n0.2 0.3\n".into(),
        },
        Case {
            name: "field",
            args: vec![
                "field".into(),
                "-D".into(),
                "1".into(),
                "--low-file".into(),
                low,
                "--refs".into(),
                refs,
                "--nx".into(),
                "30".into(),
                "--ny".into(),
                "30".into(),
            ],
            stdin: "0\n1\n2\n3\n".into(),
        },
    ];
    cases.extend(feature_cases(dir));
    cases
}

#[cfg(all(feature = "readcon", feature = "rgdesc"))]
fn feature_cases(dir: &Path) -> Vec<Case> {
    let root = Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/goldens/eon_neb");
    let frame = std::fs::read_to_string(root.join("neb.con")).expect("neb.con");
    let repeated = frame.repeat(40);
    let input = write_file(dir, "frames.con", &repeated);
    vec![Case {
        name: "describe",
        args: vec![
            "describe".into(),
            "--input".into(),
            input,
            "--descriptor".into(),
            "inverse-distance".into(),
        ],
        stdin: String::new(),
    }]
}

#[cfg(not(all(feature = "readcon", feature = "rgdesc")))]
fn feature_cases(_dir: &Path) -> Vec<Case> {
    Vec::new()
}

#[cfg(feature = "readcon")]
#[test]
fn provenance_closes_after_its_one_line() {
    let root = Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/goldens/eon_neb");
    let case = Case {
        name: "provenance",
        args: vec![
            "provenance".into(),
            "--input".into(),
            root.join("neb.con").display().to_string(),
            "--results".into(),
            root.join("results.dat").display().to_string(),
            "--run-id".into(),
            "neb".into(),
        ],
        stdin: String::new(),
    };
    let outcome = run(&case);
    assert!(
        outcome.status.success(),
        "status {} stderr {}",
        outcome.status,
        outcome.stderr
    );
    assert!(!outcome.stderr.contains("panic"), "{}", outcome.stderr);
    assert!(
        !outcome.stderr.contains("Broken pipe"),
        "{}",
        outcome.stderr
    );
}

struct Outcome {
    status: std::process::ExitStatus,
    first: String,
    stderr: String,
}

fn run(case: &Case) -> Outcome {
    let mut child = Command::new(env!("CARGO_BIN_EXE_landfold"))
        .args(&case.args)
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn()
        .unwrap_or_else(|error| panic!("spawn {}: {error}", case.name));
    let stdout = child.stdout.take().expect("stdout");
    let capacity = set_pipe_capacity(stdout.as_raw_fd());
    assert!(
        (1..=8192).contains(&capacity),
        "{} pipe capacity {capacity}",
        case.name
    );
    child
        .stdin
        .as_mut()
        .expect("stdin")
        .write_all(case.stdin.as_bytes())
        .unwrap_or_else(|error| panic!("stdin {}: {error}", case.name));
    drop(child.stdin.take());
    let mut reader = BufReader::new(stdout);
    let mut first = String::new();
    reader
        .read_line(&mut first)
        .unwrap_or_else(|error| panic!("read {}: {error}", case.name));
    drop(reader);
    let status = wait_for(&mut child, case.name);
    let mut stderr = String::new();
    child
        .stderr
        .take()
        .expect("stderr")
        .read_to_string(&mut stderr)
        .expect("stderr text");
    Outcome {
        status,
        first,
        stderr,
    }
}

fn wait_for(child: &mut std::process::Child, name: &str) -> std::process::ExitStatus {
    let started = Instant::now();
    loop {
        if let Some(status) = child.try_wait().expect("try_wait") {
            return status;
        }
        if started.elapsed() > Duration::from_secs(60) {
            let _ = child.kill();
            panic!("{name} did not exit after the reader closed");
        }
        std::thread::sleep(Duration::from_millis(20));
    }
}

fn set_pipe_capacity(fd: i32) -> i32 {
    unsafe extern "C" {
        fn fcntl(fd: i32, cmd: i32, ...) -> i32;
    }
    let set = unsafe { fcntl(fd, F_SETPIPE_SZ, PIPE_CAPACITY) };
    assert!(set > 0, "F_SETPIPE_SZ returned {set}");
    unsafe { fcntl(fd, F_GETPIPE_SZ) }
}

fn column(n: usize) -> String {
    (0..n).map(|i| format!("{i}\n")).collect()
}

fn write_file(dir: &Path, name: &str, body: &str) -> String {
    let path = dir.join(name);
    std::fs::write(&path, body).unwrap_or_else(|error| panic!("write {name}: {error}"));
    path.display().to_string()
}

use std::io::Read;
