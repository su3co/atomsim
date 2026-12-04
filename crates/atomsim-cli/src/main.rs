//! The `atomsim` program: see the library of this crate.

fn main() {
    let args: Vec<String> = std::env::args().skip(1).collect();
    std::process::exit(atomsim_cli::run_command(&args));
}
