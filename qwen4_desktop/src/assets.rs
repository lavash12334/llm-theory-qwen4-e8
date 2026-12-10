use std::{
    env,
    path::{Path, PathBuf},
};

#[derive(Default)]
pub(crate) struct Assets {
    pub(crate) engine: Option<PathBuf>,
    pub(crate) models: Vec<PathBuf>,
    roots: Vec<PathBuf>,
}

impl Assets {
    pub(crate) fn discover() -> Self {
        let mut roots = Vec::new();
        if let Ok(executable) = env::current_exe()
            && let Some(dir) = executable.parent()
        {
            roots.push(dir.to_owned());
            // Also support unbundled `cargo run` / target/release artifacts.
            if let Some(repo) = dir
                .ancestors()
                .find(|p| p.ends_with("qwen4_desktop"))
                .and_then(Path::parent)
            {
                roots.push(repo.to_owned());
            }
        }
        if let Some(dir) = env::var_os("QWEN4_DESKTOP_ASSETS")
            .map(PathBuf::from)
            .filter(|p| p.is_absolute())
        {
            roots.push(dir);
        }
        #[cfg(windows)]
        roots.push(PathBuf::from(r"C:\LLM_theory"));
        Self::find(roots)
    }

    fn find(roots: Vec<PathBuf>) -> Self {
        let exe = format!("qwen4_e8_engine{}", env::consts::EXE_SUFFIX);
        let engine = roots
            .iter()
            .flat_map(|dir| {
                [
                    dir.join(&exe),
                    dir.join("qwen4_e8_engine/target/release").join(&exe),
                ]
            })
            .find(|p| p.is_file());
        let mut seen = std::collections::HashSet::new();
        let models = roots
            .iter()
            .flat_map(|dir| {
                [
                    "out_qwen4_e8",
                    "out_qwen4_e8_uncensored",
                    "out_qwen4_e8_awq",
                ]
                .map(|name| dir.join(name))
            })
            .filter(|p| p.join("qwen4_e8.index.json").is_file() && p.join("qwen4_e8.bin").is_file())
            .filter(|p| seen.insert(p.canonicalize().unwrap_or_else(|_| p.clone())))
            .collect();
        Self {
            engine,
            models,
            roots,
        }
    }

    pub(crate) fn tokenizer(&self, model: &Path) -> Option<PathBuf> {
        std::iter::once(model)
            .chain(model.parent())
            .chain(self.roots.iter().map(PathBuf::as_path))
            .map(|root| root.join("tokenizer.json"))
            .find(|p| p.is_file())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::fs;

    #[test]
    fn bundle_has_priority_and_incomplete_models_are_omitted() {
        let bundle = tempfile::tempdir().unwrap();
        let installed = tempfile::tempdir().unwrap();
        let exe = format!("qwen4_e8_engine{}", std::env::consts::EXE_SUFFIX);
        let base = installed.path().join("out_qwen4_e8");
        let incomplete = bundle.path().join("out_qwen4_e8_uncensored");
        for dir in [&base, &incomplete] {
            fs::create_dir(dir).unwrap();
            fs::write(dir.join("qwen4_e8.index.json"), "{}").unwrap();
        }
        fs::write(base.join("qwen4_e8.bin"), "").unwrap();
        fs::write(bundle.path().join(&exe), "").unwrap();
        fs::write(installed.path().join(&exe), "").unwrap();
        fs::write(installed.path().join("tokenizer.json"), "").unwrap();
        fs::write(base.join("tokenizer.json"), "").unwrap();

        let assets = Assets::find(vec![bundle.path().into(), installed.path().into()]);
        assert_eq!(assets.engine, Some(bundle.path().join(exe)));
        assert_eq!(assets.models, vec![base.clone()]);
        assert_eq!(assets.tokenizer(&base), Some(base.join("tokenizer.json")));
    }
}
