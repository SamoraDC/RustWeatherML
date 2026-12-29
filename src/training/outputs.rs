//! Keep the study command away from release files, source data, and protected research records.
use anyhow::{bail, ensure, Context, Result};
use std::{
    fs,
    io::ErrorKind,
    path::{Component, Path, PathBuf},
};

/// Paths in the project cache. Check parent entries even when the last component does not exist.
fn regular_path(path: &Path) -> Result<PathBuf> {
    ensure!(
        !path.components().any(|c| matches!(c, Component::ParentDir)),
        "parent traversal in {}",
        path.display()
    );
    let mut full = std::env::current_dir()?;
    full.push(path);
    let mut tested = PathBuf::new();
    for part in full.components() {
        tested.push(part);
        match fs::symlink_metadata(&tested) {
            Ok(meta) => ensure!(!meta.file_type().is_symlink(), "symlink in {}", tested.display()),
            Err(e) if e.kind() == ErrorKind::NotFound => {}
            Err(e) => return Err(e).with_context(|| tested.display().to_string()),
        }
    }
    Ok(tested)
}

pub fn cache_root(cache: &Path) -> Result<PathBuf> {
    let root = regular_path(Path::new("data/cache"))?;
    let actual = regular_path(cache)?;
    ensure!(
        actual.starts_with(&root),
        "study cache must be under {}",
        root.display()
    );
    if let Some(first) = actual.strip_prefix(&root)?.components().next() {
        allowed(first)?;
    }
    Ok(actual)
}

fn allowed(part: Component<'_>) -> Result<()> {
    let first = part.as_os_str().to_str().context("non-UTF-8 path")?;
    ensure!(
        !matches!(
            first,
            "pesquisa" | "networks" | "nwp" | "pool.bin" | "metar" | "meteostat"
        ),
        "cannot overwrite source data or checkpoints"
    );
    Ok(())
}

/// Only an exact, physically separated input is a valid source for this trial.
pub fn input(path: &Path, expected: &str) -> Result<PathBuf> {
    let actual = regular_path(path)?;
    ensure!(actual == regular_path(Path::new(expected))?, "expected {expected}");
    Ok(actual)
}

pub fn artifact(cache: &Path, path: &Path) -> Result<PathBuf> {
    let cache = cache_root(cache)?;
    let path = regular_path(path)?;
    let local = path
        .strip_prefix(&cache)
        .context("study outputs must stay in the cache")?;
    let Some(first) = local.components().next() else {
        bail!("expected a file or subdirectory in the cache")
    };
    allowed(first)?;
    Ok(path)
}

pub fn checkpoint_dir(cache: &Path) -> Result<PathBuf> {
    let dir = regular_path(&cache_root(cache)?.join("networks"))?;
    fs::create_dir_all(&dir)?;
    Ok(dir)
}

/// Never truncate an existing result. Repeating an identical report is harmless.
pub fn write_once(path: &Path, bytes: &[u8]) -> Result<()> {
    use std::io::Write;
    let path = regular_path(path)?;
    fs::create_dir_all(path.parent().context("missing parent")?)?;
    match fs::File::create_new(&path) {
        Ok(mut file) => {
            file.write_all(bytes)?;
            file.sync_all()?;
        }
        Err(e) if e.kind() == ErrorKind::AlreadyExists => {
            ensure!(
                fs::read(&path)? == bytes,
                "refusing to change the previous {}",
                path.display()
            );
        }
        Err(e) => return Err(e.into()),
    }
    Ok(())
}

/// Check even a pre-existing checkpoint itself. An isolated draft prevents a partial write becoming a hit.
pub fn checkpoint(dir: &Path, name: &str) -> Result<PathBuf> {
    ensure!(
        matches!(
            Path::new(name).components().collect::<Vec<_>>().as_slice(),
            [Component::Normal(_)]
        ),
        "invalid checkpoint name"
    );
    regular_path(&dir.join(name))
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn lexical_prefix_cannot_escape_the_cache() {
        let cache = Path::new("data/cache");
        assert!(artifact(cache, Path::new("data/cache/trial/metrics.json")).is_ok());
        for p in [
            "data/cache",
            "data/cache/../models/v4",
            "models/v4",
            "data/cache/pesquisa/estudo",
            "data/cache/networks/model.json",
            "data/cache/pool.bin",
            "data/cacheX/copy",
        ] {
            assert!(artifact(cache, Path::new(p)).is_err(), "{p}");
        }
        assert!(cache_root(Path::new("models/v4")).is_err());
    }
    #[test]
    fn repeated_output_does_not_replace_a_result() {
        let tmp = tempfile::tempdir().unwrap();
        let path = tmp.path().join("here");
        write_once(&path, b"first").unwrap();
        write_once(&path, b"first").unwrap();
        assert!(write_once(&path, b"second").is_err());
        assert_eq!(fs::read(path).unwrap(), b"first");
        assert!(checkpoint(tmp.path(), "../outside").is_err());
        assert!(cache_root(Path::new("data/cache/networks/trial")).is_err());
    }
    #[cfg(unix)]
    #[test]
    fn a_symlink_in_the_middle_is_detected() {
        use std::os::unix::fs::symlink;
        let root = tempfile::tempdir().unwrap();
        symlink(root.path(), root.path().join("redirect")).unwrap();
        assert!(regular_path(&root.path().join("redirect/missing/output")).is_err());
    }
}
