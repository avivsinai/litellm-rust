//! Regression tests for the release tooling: scripts/release.sh dropped the older
//! CHANGELOG.md sections from v0.5.2 on, and release.yml failed when it was run
//! again after it made the tag.

use std::path::Path;
use std::process::Command;

const OLDER_SECTIONS: &str =
    "## [0.2.0] - 2026-02-02\n### Added\n- Second.\n\n## [0.1.0] - 2026-01-01\n- First.\n";

/// Runs a command in `dir` against the throwaway repository only: GIT_DIR is
/// pinned, because `dir` is inside this checkout's target directory.
/// Returns the output.
fn run(dir: &Path, program: &Path, args: &[&str]) -> String {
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
    String::from_utf8(output.stdout).unwrap()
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

/// The `run: |` script of a step in the release workflow.
fn release_step(name: &str) -> String {
    let workflow = include_str!("../.github/workflows/release.yml");
    let step = workflow
        .split("- name: ")
        .find(|step| step.starts_with(name))
        .unwrap();
    let (_, script) = step.split_once("run: |\n").unwrap();
    script
        .lines()
        .take_while(|line| line.is_empty() || line.starts_with("          "))
        .map(|line| format!("{}\n", line.trim_start_matches("          ")))
        .collect()
}

#[test]
fn release_workflow_accepts_its_own_tag_when_run_again() {
    let dir = Path::new(env!("CARGO_TARGET_TMPDIR")).join("release_workflow");
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).unwrap();
    let git = |args: &[&str]| run(&dir, Path::new("git"), args).trim().to_string();
    git(&["init", "--quiet"]);
    git(&["remote", "add", "origin", "."]);
    let [released, other] = ["released", "other"].map(|message| {
        git(&["commit", "--quiet", "--allow-empty", "-m", message]);
        git(&["rev-parse", "HEAD"])
    });

    let run_step = |name: &str, sha: &str| {
        // Like GitHub, this `gh api` refuses to create a ref that exists.
        let gh =
            r#"gh() { local sha="${6#sha=}"; git update-ref "${4#ref=}" "$sha" "${sha//?/0}"; }"#;
        Command::new("bash")
            .args(["-c", &format!("{gh}\n{}", release_step(name))])
            .current_dir(&dir)
            .env_clear()
            .env("PATH", std::env::var_os("PATH").unwrap())
            .env("GIT_DIR", dir.join(".git"))
            .env("GITHUB_OUTPUT", dir.join("output"))
            .env("GITHUB_REPOSITORY", "owner/repo")
            .env("GITHUB_SHA", sha)
            .env("COMMIT_MESSAGE", "chore(release): v1.2.3 (#1)")
            .env("TAG", "v1.2.3")
            .env("RELEASE_SHA", sha)
            .output()
            .unwrap()
    };
    let create_tag = "Create release tag after validation";
    for attempt in ["first run", "second run"] {
        for name in ["Resolve release metadata", create_tag] {
            let output = run_step(name, &released);
            assert!(output.status.success(), "{attempt}, {name}: {output:?}");
        }
        assert_eq!(git(&["rev-parse", "refs/tags/v1.2.3"]), released);
    }

    let output = run_step(create_tag, &other);
    assert!(
        !output.status.success(),
        "a tag of another commit: {output:?}"
    );
    assert_eq!(git(&["rev-parse", "refs/tags/v1.2.3"]), released);
}
