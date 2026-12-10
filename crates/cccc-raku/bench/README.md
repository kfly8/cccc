# How long getting the RakuAST of a file takes

A quick measurement for the question of whether cccc can run `mutsu` as a
separate process for each Raku file, instead of linking it as a library.

`bench.sh` times getting the AST of the 30 roast files in `files.txt`
(2,490 lines), each timed 3 times:

- `mutsu --dump-rakuast-json FILE`, one process per file;
- for comparison, Rakudo's `.AST.raku`, one process per file and one process
  for all files.

```sh
MUTSU_REPO=path/to/mutsu RAKU=path/to/raku crates/cccc-raku/bench/bench.sh
```

`MUTSU_REPO` is a checkout of [kfly8/mutsu `rakuast-json`](https://github.com/kfly8/mutsu/tree/rakuast-json),
built with `cargo build --release`. `RAKU` is optional.

## Results

Apple M2 Pro, macOS; mutsu `2bdb07ec30`, Rakudo 2026.11.

| | Total | Per file |
|---|---|---|
| mutsu, one process per file | 0.28–0.30 s | 9.5–10.1 ms |
| Rakudo, one process per file | 9.7–10.7 s | 324–357 ms |
| Rakudo, one process for all files | 2.27–2.41 s | 76–80 ms |

The mutsu figure includes writing the JSON; the Rakudo figures print
`.AST.raku` text and do no JSON conversion. Rakudo's `.AST` also loads the
modules a file `use`s, and fails on a file whose modules are missing.
