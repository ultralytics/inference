# AGENTS.md

## Core Principles

**Delete > Replace > Add.** The best change removes code, the next best edits what exists, and new code is the last resort, because every line kept costs review, maintenance and runtime. Duplicated code, and work spent improving code that should not exist, are our most common failures. Apply these to code you write and to code you review:

1. **Question it first.** Reason from first principles, not from the code or request as given: what real problem does this solve, and what breaks without it? Never optimize, extend or fix something that should not exist. When it solves no real problem for anyone, outside users included, delete it if it is in scope, otherwise say so before building on it.
2. **Deduplicate: modify existing code before adding new code.** Most duplication is new code written where existing code should have changed. Before adding a function, component, route, setting, workflow or file, search the whole repository for code that already does the job or nearly does it. Search for what the code does (the calls, constants, messages and strings it would contain), because a copy rarely has the same name. Then change that code to cover the new case: add a parameter or hook, or extract the shared part and call it from both places. Never copy a function, parent method or component to change one step, and never paste the same block into several places. When you add a shared owner, move every existing copy to it and delete the old code in the same PR. When the same change belongs in two copies, merge them first. Before opening a PR, compare every addition with the rest of the diff and with existing code outside it, and merge any copies. Keep two similar pieces only when they must behave differently, cannot share code, or merging them would leave more code, never because merging them is more work.
3. **Fix causes, not symptoms, without growing the code.** Change the code that causes the problem instead of hiding it behind a guard, flag, retry or `try/except`, or keeping two copies of state in sync. A bug fix should add no net lines of code, not counting docs and comments: correct the faulty lines, or delete what made the bug possible. If it cannot, add the fewest lines that solve it, and be able to say what breaks without each one.
4. **Keep it small: every line must earn its place.** Build the simplest complete solution to the problem at hand: no speculative options, compatibility shims, helpers with one caller, handling for states that cannot occur, or unrelated cleanup. There is no fixed line limit, but the more code a PR adds, not counting docs and comments, the stronger its reason must be for why it cannot be smaller. Add a test only for a high-risk path that existing tests miss.
5. **Keep it fast.** Do not add latency, memory, network calls, bundle size or cost that the result does not need. Look for repeated work, extra requests and queries, and sequential calls that could be batched. When you touch a hot path or claim a speedup, measure the complete operation before and after, and drop an optimization that does not earn its code.
6. **Ship it working.** Keep existing behavior unless removing it is the point of the change and the evidence shows nobody needs it. Run the real changed path, but never against production, remove everything the change leaves unused, and say what you did not verify.

**Review gate: duplication comes first, before looking for bugs.** Take each function, method, component, route, script and block of several lines the diff under review adds, one by one but with the searches batched, and search for its twin as principle 2 describes: in the rest of its file and parent class, elsewhere in the diff, and in the rest of the repository. Report every twin as a blocking finding, with the other copy's `file:line` and the change that leaves one owner, unless the code shows that a principle 2 exception applies. Then ask whether each addition should exist at all, whether deleting or modifying existing code would have been enough, and whether it makes anything measurably slower than the result needs. Those are blocking findings too, never suggestions. Judge the code, not the PR's title or description: they may be missing, outdated or wrong, and that is never a finding.

**Follow-up reviews finish a review, they do not start it over.** Check that earlier findings are settled, then review everything that changed since the last review as strictly as the first time, including fixes the reviewer asked for. On code that was already reviewed, raise something new only if it is HIGH or CRITICAL. Accept a maintainer's decision, and any rejection that holds up in the code. In every review, give the smallest fix for each finding, preferably one that deletes or changes lines, and never ask for a guard, option, test or abstraction that the problem does not need.

## PR Workflow

Work on a feature branch in a new git worktree (`git fetch origin main && git worktree add --no-track ../<name> -b <branch> origin/main`), because the primary checkout may hold in-flight work. Read your full diff against the Core Principles and fix what you find, then open a PR. Never push to `main` and never force-push. After opening a PR:

1. **Wait for the `actions` check and the review**, then pull. The check pushes an auto-format commit when needed. `UltralyticsAssistant` posts the opening review, except on PRs opened by bots or by that account. Every push runs the check, so a green check does not mean that a review you requested has arrived: look for the review itself.
2. **Handle every finding**, from `UltralyticsAssistant` and from people, suggestions included. Check each one against the code and the Core Principles first, since reviewers can be wrong:
   - **Accept:** fix it at its owner, everywhere it applies, push all fixes together, and reply with the commit.
   - **Reject:** reply with the evidence. Reject a finding whose fix would add code for a case that does not happen.
   - **Do not let fixes grow the PR.** Look first for the fix that deletes or changes code. When a round of fixes adds more code than it removes, ask whether the code that attracts the findings should exist at all.

   Reply in the finding's own thread and resolve it, or in the PR discussion if it has no thread. When you reject a person's finding, leave it for them to resolve. Silence is not an answer: the next review reads those replies.

3. **Request a new review** (`gh pr edit <number> --add-reviewer UltralyticsAssistant`) once your fixes are pushed, your replies are posted and the `actions` check for that push has finished, because a push does not start one. Then repeat from step 1. Skip it on that account's own PRs, when its last review left nothing blocking open on the live head, or when no commit or reply followed that review. Make **at most 3 requests per PR**, counting everyone's. Never flip code back and forth between findings: keep the version that fits the Core Principles and say why in the thread. Handle the last requested review like the others, then stop requesting. If a serious finding is still open, the approach is usually wrong: reconsider the change from principle 1, and comment on the PR with what is open and what you recommend, for a maintainer to decide.
4. **Read the full diff once more** against the Core Principles, or have a fresh agent do it when the automated review failed or did not run. Call the PR ready, or merge it, only when that read is clean on the live head, checks pass, every finding is answered, and no serious finding or person's objection is open.
5. **Share the branch.** Bots and people push to it too: `git pull --rebase` before pushing, and never reset or revert commits you did not author.
6. **Clean up after the merge:** remove the PR's worktree and branch, and fast-forward local `main` if nobody is working in it.

## Commands

```bash
cargo fmt --all -- --check # CI checks this, but the bot does not format Rust
cargo clippy --all-targets --no-default-features --features annotate,track -- -D warnings
cargo test --no-default-features --features annotate,track
cargo build -p ultralytics-inference --lib --no-default-features --target wasm32-unknown-unknown # core crate for the browser
cargo clippy -p ultralytics-inference-web --target wasm32-unknown-unknown -- -D warnings
cd web && npm ci && npm run build # npm package, needs wasm-pack
```

- Lint warnings fail CI, which lints each feature set in `ci.yml`. Lint a feature-gated change with the feature on and off. `--all-features` needs the CUDA toolkit, but with `CUDARC_CUDA_VERSION=13020` set, `annotate,cuda-preprocess` lints on Linux without it.
- The end-to-end tracking tests need `annotate,video,track` and FFmpeg, so the `cargo test` above leaves them out. End-to-end tests return early and pass when a model download fails, so a green offline run has not tested them. `tests/README.md` covers the `#[ignore]`d tests.
- Rust blocks in `docs/*.md` are compiled as doctests, because `src/lib.rs` includes those files.

## What CI does not prove

- **GPU:** the self-hosted `cuda` job skips PRs from forks and manual runs, so that outside code never reaches the runner. A green fork PR has not run on CUDA or TensorRT: someone with a GPU must test it.
- **Browser:** CI only lints and builds the npm package. Run a change to `crates/web`, `web/` or shared postprocessing in a real browser.
- **Speed:** CI has no benchmarks. Measure a performance change against `main` on CPU and CUDA, with a few objects and with hundreds: the first version of #725 was faster with many masks but slower on CUDA with few. The Rust code runs on one thread in the browser, so less work helps it and more threads do not.

## Conventions

- **Ultralytics Python is the specification.** Defaults, thresholds, rounding, mask and box values, drawing order, labels, `Results` fields and tracker behavior match the current `ultralytics` release, even where another choice looks better. Before you change or "fix" one of them, read the Python code and compare real outputs of both. Fix a bug that Python shares in `ultralytics/ultralytics` first, then port it (#701). Explain an intended difference in a code comment.
- **Refactors and speedups keep outputs identical** on every path they touch: CPU, CUDA and browser. Say in the PR how you compared them.
- **Keep the public API small.** Improve the default path for everyone instead of adding a function for one use case: mask streaming and moments (#721, #722, #723) were closed in favor of smaller masks (#724). Breaking changes are acceptable while the version is 0.0.x, but name them in the PR.
- **Documentation has copies.** A changed option, default or output also changes `README.md`, `web/README.md`, their `README.zh-CN.md` translations, the rustdoc in `src/lib.rs`, the help in `src/cli/args.rs` and the comments in `web/src/index.ts`, wherever they mention it.

## Releases

Merging a version bump to `main` is the release. `publish.yml` tags it, creates the GitHub release and publishes the crate, and `npm-publish.yml` publishes `@ultralytics/yolo`, each when its registry lacks the version in the root `Cargo.toml`. Neither waits for CI, and the npm one runs no tests, so merge a bump only with green checks.

- Bump only in a PR that is meant to release; other PRs leave the version alone and ship with the next bump. Title it `` `ultralytics-inference X.Y.Z` Description ``: the PR title becomes the release title.
- Change the version in `Cargo.toml`, `crates/web/Cargo.toml`, `web/package.json` and both lock files (a stale `Cargo.lock` fails `cargo publish --locked`), then in the examples that `git grep -F <old version>` finds in the READMEs, `docs/` and the bug report template. The automated review skips lock files, so it may wrongly report them as unchanged.
- If a release fails partway, use "Re-run failed jobs" on that run. Once the tag exists, a later commit cannot release the same version, because `publish.yml` requires the tag to point to `HEAD`: a fix in code needs the next version.
