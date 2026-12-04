//! Devices in processes of their own: the `atomsim` program as client and
//! as worker, as `HOST:DEVICE` starts it on another machine.

use std::process::Command;

fn validate(device: &str, case: &str) -> String {
    let exe = env!("CARGO_BIN_EXE_atomsim");
    let out = Command::new(exe).args(["validate", "--device", device, "--case", case]).env("ATOMSIM_WORKER", exe).output().unwrap();
    let text = format!("{}{}", String::from_utf8_lossy(&out.stdout), String::from_utf8_lossy(&out.stderr));
    assert!(out.status.success(), "{device}, {case}:\n{text}");
    text
}

#[test]
fn workers_share_a_grid() {
    // two workers, one with twice the share of the other
    let text = validate("local:cpu+2*local:cpu", "cantilever-cg");
    assert!(text.contains("2 devices: local: cpu") && text.contains("1 of 1 checks passed"), "{text}");
    // a worker and a device of this process: time stepping, and the multigrid solvers on a thin plate
    assert!(validate("local:cpu+cpu", "ring-down").contains("1 of 1 checks passed"));
    assert!(validate("cpu+local:cpu+cpu", "thin-plate-multigrid").contains("3 of 3 checks passed"));
}

#[test]
fn a_worker_that_does_not_start_is_reported() {
    let exe = env!("CARGO_BIN_EXE_atomsim");
    let out = Command::new(exe).args(["validate", "--device", "local:cpu", "--case", "cantilever-cg"]).env("ATOMSIM_WORKER", "/nonexistent/atomsim").output().unwrap();
    let text = String::from_utf8_lossy(&out.stderr).to_string();
    assert!(!out.status.success() && text.contains("starting the worker local"), "{text}");
    // a device that the machine of the worker does not have
    let out = Command::new(exe).args(["validate", "--device", "local:cuda:7", "--case", "cantilever-cg"]).env("ATOMSIM_WORKER", exe).output().unwrap();
    let text = String::from_utf8_lossy(&out.stderr).to_string();
    assert!(!out.status.success() && text.contains("the worker local did not start"), "{text}");
}

/// A device of "another machine": the command that reaches it stands in for
/// ssh and starts the worker here.
#[cfg(unix)]
#[test]
fn a_device_of_another_machine() {
    use std::os::unix::fs::PermissionsExt;
    let exe = env!("CARGO_BIN_EXE_atomsim");
    let dir = std::env::temp_dir().join(format!("atomsim-ssh-{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    let fake = dir.join("ssh");
    // (the machine's name is the first argument, the command to run there the rest)
    std::fs::write(&fake, "#!/bin/sh\necho \"reached $1\" >&2\nshift\necho 'a line of the login shell'\nexec \"$@\"\n").unwrap();
    std::fs::set_permissions(&fake, std::fs::Permissions::from_mode(0o755)).unwrap();
    let out = Command::new(exe).args(["validate", "--device", "cpu+lab-a:cpu", "--case", "cantilever-cg"]).env("ATOMSIM_WORKER", exe).env("ATOMSIM_SSH", &fake).output().unwrap();
    let text = format!("{}{}", String::from_utf8_lossy(&out.stdout), String::from_utf8_lossy(&out.stderr));
    std::fs::remove_dir_all(&dir).unwrap();
    assert!(out.status.success() && text.contains("reached lab-a") && text.contains("+ lab-a: cpu") && text.contains("1 of 1 checks passed"), "{text}");
}
