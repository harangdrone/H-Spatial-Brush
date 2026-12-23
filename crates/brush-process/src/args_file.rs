use std::path::Path;

use brush_vfs::BrushVfs;
use clap::Parser;
use tokio::io::AsyncReadExt;

use crate::config::TrainStreamConfig;

/// Split an args string into tokens. Whitespace separates tokens, except inside
/// double or single quotes, so a value such as `--export-path "/Volumes/My SSD/out"`
/// stays one token. A backslash inside double quotes escapes the next `"` or `\`.
pub fn split_args_str(content: &str) -> Vec<String> {
    let mut out = Vec::new();
    let mut cur = String::new();
    let mut in_token = false;
    let mut quote: Option<char> = None;
    let mut chars = content.chars().peekable();
    while let Some(c) = chars.next() {
        match quote {
            Some(q) => {
                if c == q {
                    quote = None;
                } else if q == '"' && c == '\\' && matches!(chars.peek(), Some('"' | '\\')) {
                    cur.push(chars.next().unwrap_or('\\'));
                } else {
                    cur.push(c);
                }
            }
            None => {
                if c.is_whitespace() {
                    if in_token {
                        out.push(std::mem::take(&mut cur));
                        in_token = false;
                    }
                } else if c == '"' || c == '\'' {
                    quote = Some(c);
                    in_token = true;
                } else {
                    cur.push(c);
                    in_token = true;
                }
            }
        }
    }
    if in_token {
        out.push(cur);
    }
    out
}

/// Quote a token for an args string if it is empty or holds whitespace or quotes.
fn quote_token(t: &str) -> String {
    if !t.is_empty()
        && !t
            .chars()
            .any(|c| c.is_whitespace() || c == '"' || c == '\'')
    {
        return t.to_owned();
    }
    let mut q = String::with_capacity(t.len() + 2);
    q.push('"');
    for c in t.chars() {
        if c == '"' || c == '\\' {
            q.push('\\');
        }
        q.push(c);
    }
    q.push('"');
    q
}

/// Load `TrainStreamConfig` from args.txt via VFS.
pub async fn load_config_from_vfs(vfs: &BrushVfs) -> Option<TrainStreamConfig> {
    let args_path = Path::new("args.txt");

    // Check if args.txt exists in the VFS
    if !vfs
        .file_paths()
        .any(|p| p.file_name().and_then(|n| n.to_str()) == Some("args.txt"))
    {
        return None;
    }

    let mut reader = match vfs.reader_at_path(args_path).await {
        Ok(r) => r,
        Err(e) => {
            log::warn!("Failed to open args: {e}");
            return None;
        }
    };

    let mut content = String::new();
    if let Err(e) = reader.read_to_string(&mut content).await {
        log::warn!("Failed to read args: {e}");
        return None;
    }

    let file_args = split_args_str(&content);
    if file_args.is_empty() {
        return None;
    }

    log::info!("Loaded settings from args");
    let mut all_args = vec!["brush".to_owned()];
    all_args.extend(file_args);

    TrainStreamConfig::try_parse_from(&all_args).ok()
}

/// Convert a `TrainStreamConfig` back to command-line arguments, one entry per
/// option: the flag followed by its value tokens, kept as separate tokens so values
/// with spaces (paths) are never split. Only includes values that differ from the defaults.
pub fn config_to_arg_tokens(config: &TrainStreamConfig) -> Vec<Vec<String>> {
    use serde_json::Value;

    let config_json = serde_json::to_value(config).unwrap_or(Value::Null);
    let default_json = serde_json::to_value(TrainStreamConfig::default()).unwrap_or(Value::Null);

    let mut args = Vec::new();

    if let (Value::Object(config_map), Value::Object(default_map)) = (config_json, default_json) {
        for (key, value) in config_map {
            // Skip if value equals default
            if default_map.get(&key) == Some(&value) {
                continue;
            }

            // Skip null values (None options that are also None by default would be caught above)
            if value.is_null() {
                continue;
            }

            let arg_name = format!("--{key}");
            match value {
                Value::Bool(b) => {
                    // For booleans, only output flag if true (and different from default)
                    if b {
                        args.push(vec![arg_name]);
                    }
                }
                Value::String(s) => args.push(vec![arg_name, s]),
                Value::Number(n) => args.push(vec![arg_name, n.to_string()]),
                Value::Array(items) => {
                    // Multi-value clap args (e.g. `num_args = 3`) take each element as its own token.
                    let mut tokens = vec![arg_name];
                    tokens.extend(items.iter().map(|v| match v {
                        Value::String(s) => s.clone(),
                        other => other.to_string(),
                    }));
                    args.push(tokens);
                }
                other => args.push(vec![arg_name, other.to_string()]),
            }
        }
    }

    args
}

/// Convert a `TrainStreamConfig` back to command-line argument format for saving
/// (one string per option, values quoted when they hold whitespace so
/// `split_args_str` reads them back). Only includes values that differ from the defaults.
pub fn config_to_args(config: &TrainStreamConfig) -> Vec<String> {
    config_to_arg_tokens(config)
        .iter()
        .map(|tokens| {
            tokens
                .iter()
                .map(|t| quote_token(t))
                .collect::<Vec<_>>()
                .join(" ")
        })
        .collect()
}

/// Merge an initial config (e.g., from args.txt) with CLI arguments.
/// CLI arguments take precedence over the initial config values.
pub fn merge_configs(
    initial_config: &TrainStreamConfig,
    cli_config: &TrainStreamConfig,
) -> TrainStreamConfig {
    // Combine: initial first, then CLI. Tokens are passed as they are, never
    // re-split on whitespace, so paths with spaces survive.
    let mut all_args = vec!["brush".to_owned()];
    for tokens in config_to_arg_tokens(initial_config)
        .into_iter()
        .chain(config_to_arg_tokens(cli_config))
    {
        all_args.extend(tokens);
    }

    // Parse the combined arguments
    match TrainStreamConfig::try_parse_from(&all_args) {
        Ok(config) => config,
        Err(e) => {
            log::warn!("Failed to parse merged config: {e}");
            cli_config.clone()
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use wasm_bindgen_test::wasm_bindgen_test;

    #[wasm_bindgen_test(unsupported = test)]
    fn test_config_to_args_only_includes_changes() {
        let mut config = TrainStreamConfig::default();
        config.train_config.total_train_iters = 5000;
        config.model_config.sh_degree = 2;
        config.load_config.max_frames = Some(10);
        let args = config_to_args(&config);

        // Should have exactly 3 args for the 3 changes
        assert_eq!(args.len(), 3, "Should have 3 args, got: {args:?}");
        // Verify they contain the right values
        let args_str = args.join(" ");
        assert!(
            args_str.contains("--total-train-iters 5000"),
            "Missing total-train-iters"
        );
        assert!(args_str.contains("--sh-degree 2"), "Missing sh-degree");
        assert!(args_str.contains("--max-frames 10"), "Missing max-frames");
    }

    #[wasm_bindgen_test(unsupported = test)]
    fn test_config_to_args_vec_round_trip() {
        let mut config = TrainStreamConfig::default();
        config.train_config.background_color = vec![1.0, 0.5, 0.25];
        let merged = merge_configs(&config, &TrainStreamConfig::default());
        assert_eq!(merged.train_config.background_color, vec![1.0, 0.5, 0.25]);
    }

    #[wasm_bindgen_test(unsupported = test)]
    fn test_config_round_trip() {
        let mut original = TrainStreamConfig::default();
        original.train_config.total_train_iters = 5000;
        original.model_config.sh_degree = 2;
        original.load_config.max_frames = Some(10);
        original.process_config.seed = 123;

        // Convert to args
        let args = config_to_args(&original);

        // Parse args back
        let mut cli_args = vec!["brush".to_owned()];
        cli_args.extend(split_args_str(&args.join(" ")));

        let parsed = TrainStreamConfig::try_parse_from(&cli_args).expect("Should parse");
        assert_eq!(parsed.train_config.total_train_iters, 5000);
        assert_eq!(parsed.model_config.sh_degree, 2);
        assert_eq!(parsed.load_config.max_frames, Some(10));
        assert_eq!(parsed.process_config.seed, 123);
    }

    #[wasm_bindgen_test(unsupported = test)]
    fn test_merge_keeps_paths_with_spaces() {
        let mut initial = TrainStreamConfig::default();
        initial.train_config.total_train_iters = 5000;
        let mut cli = TrainStreamConfig::default();
        cli.process_config.export_path = "/Volumes/My SSD/test run/work/train".to_owned();
        cli.process_config.resume = Some("/Volumes/My SSD/ck pt/train.hsck".to_owned());
        let merged = merge_configs(&initial, &cli);
        assert_eq!(
            merged.train_config.total_train_iters, 5000,
            "initial config was dropped"
        );
        assert_eq!(
            merged.process_config.export_path,
            "/Volumes/My SSD/test run/work/train"
        );
        assert_eq!(
            merged.process_config.resume.as_deref(),
            Some("/Volumes/My SSD/ck pt/train.hsck")
        );
    }

    #[wasm_bindgen_test(unsupported = test)]
    fn test_args_file_round_trip_with_spaces_and_quotes() {
        let mut config = TrainStreamConfig::default();
        config.process_config.export_path = "C:\\My Data\\say \"hi\"".to_owned();
        config.process_config.export_name = "it's {iter}.ply".to_owned();
        config.train_config.total_train_iters = 1234;
        // What the app's Save button writes, read back the way load_config_from_vfs does.
        let text = config_to_args(&config).join(" ");
        let mut all = vec!["brush".to_owned()];
        all.extend(split_args_str(&text));
        let parsed = TrainStreamConfig::try_parse_from(&all).expect("Should parse");
        assert_eq!(
            parsed.process_config.export_path,
            config.process_config.export_path
        );
        assert_eq!(
            parsed.process_config.export_name,
            config.process_config.export_name
        );
        assert_eq!(parsed.train_config.total_train_iters, 1234);
    }

    #[wasm_bindgen_test(unsupported = test)]
    fn test_split_args_str_plain() {
        assert_eq!(
            split_args_str("  --a 1\n--b  x  "),
            vec!["--a", "1", "--b", "x"]
        );
        assert_eq!(
            split_args_str("--p \"a b\" --q ''"),
            vec!["--p", "a b", "--q", ""]
        );
    }
}
