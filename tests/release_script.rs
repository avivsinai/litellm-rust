//! Regression test for scripts/release.sh: releases from v0.5.2 on dropped the
//! older CHANGELOG.md sections instead of keeping them.

use std::path::Path;
use std::process::Command;

const OLDER_SECTIONS: &str =
    "## [0.2.0] - 2026-02-02\n### Added\n- Second.\n\n## [0.1.0] - 2026-01-01\n- First.\n";

/// Runs a command in `dir` against the throwaway repository only: GIT_DIR is
/// pinned, because `dir` is inside this checkout's target directory.
fn run(dir: &Path, program: &Path, args: &[&str]) {
    let output = Command::new(program)
        .args(args)
        .current_dir(dir)
        .env_clear()
        .env("PATH", std::env::var_os("PATH").unwrap())
        .env("GIT_DIR", dir.join(".git"))
        .env("GIT_AUTHOR_NAME", "test")
        .env("GIT_AUTHOR_EMAIL", "test@example.com")
        .env("GIT_COMMITTER_NAME", "test")
        .env("GIT_COMMITTER_EMAIL", "test@example.com")
        .output()
        .unwrap();
    assert!(
        output.status.success(),
        "{} {args:?}: {}",
        program.display(),
        String::from_utf8_lossy(&output.stderr)
    );
}

#[test]
fn release_keeps_older_changelog_sections() {
    let dir = Path::new(env!("CARGO_TARGET_TMPDIR")).join("release_script");
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).unwrap();
    std::fs::write(
        dir.join("Cargo.toml"),
        "[package]\nname = \"fixture\"\nversion = \"0.2.0\"\n",
    )
    .unwrap();
    let changelog = dir.join("CHANGELOG.md");
    std::fs::write(
        &changelog,
        format!("# Changelog\n\n## [Unreleased]\n\n### Fixed\n- Third.\n\n{OLDER_SECTIONS}"),
    )
    .unwrap();

    let git = Path::new("git");
    run(&dir, git, &["init", "--quiet", "--initial-branch=main"]);
    run(&dir, git, &["add", "."]);
    run(&dir, git, &["commit", "--quiet", "-m", "fixture"]);
    run(&dir, git, &["remote", "add", "origin", "."]);
    let script = Path::new(env!("CARGO_MANIFEST_DIR")).join("scripts/release.sh");
    run(&dir, &script, &["--no-push", "--skip-verify", "0.3.0"]);

    let changelog = std::fs::read_to_string(changelog).unwrap();
    assert!(
        changelog.contains("## [Unreleased]\n\n## [0.3.0] - "),
        "{changelog}"
    );
    assert!(
        changelog.ends_with(&format!("\n### Fixed\n- Third.\n\n{OLDER_SECTIONS}")),
        "older sections must be kept:\n{changelog}"
    );
}
