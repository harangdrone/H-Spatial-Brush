# cubecl-common in this folder

`crates/cubecl-common` is a copy of that crate from https://github.com/ArthurBrussee/cubecl at commit
303a491e6901907e5310fb84fb67b42d287630fd (branch `brush/fixes-68fff47`, version 0.12.0-pre.2; a fork of
https://github.com/tracel-ai/cubecl). CubeCL is under the MIT license or the Apache License 2.0: see `LICENSE-MIT`,
`LICENSE-APACHE` and `NOTICE.md`, copied from that repository.

Changes made by H-Spatial (each changed file says so in its first line):

- FP4/FP8 support that brush-cli does not use is removed. `src/float/fp4/cvt.rs` is not part of this copy, and the crate no
  longer depends on `float8`. The types `e2m1`, `e4m3` and `e5m2` remain, with their bit patterns and named constants;
  converting other values to or from these formats stops with an error. The tests of those conversions are removed.
  Changed files: `Cargo.toml`, `src/float/fp4/mod.rs`, `src/float/fp4/fp4_e2m1.rs`, `src/float/fp8/fp8_e4m3.rs`,
  `src/float/fp8/fp8_e5m2.rs`.
- `Cargo.toml` in this folder is the workspace file of that repository, reduced to this one crate; the other CubeCL
  crates are taken from the repository above.
