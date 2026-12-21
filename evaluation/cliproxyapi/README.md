# Benchmark Runner and CLIProxyAPI

`evaluation/cliproxyapi/run_benchmark.py` runs NoLiMa on models reached through a subscription
login or, for Claude, an API key. It sends provider-native requests through a local [CLIProxyAPI](https://github.com/router-for-me/CLIProxyAPI)
service, keeping the system and user prompts separate.

Run the commands below from the `evaluation/` folder, where `run_tests.sh` also runs. The
[main README](../../README.md) holds the result tables and their caveats.

## Running the Benchmark

### Quick Start

Install the requirements and data from the
[main README](../../README.md#model-evaluation-instructions), and set up CLIProxyAPI as described in
[the next section](#set-up-cliproxyapi). The runner and packaging tools were tested with Python 3.11 and 3.12 on
Linux or macOS (POSIX `fcntl` locking and process groups); the first `doctor` or `run` on Claude
or Gemini models also downloads their Hugging Face tokenizers to your local cache. Then check the
setup, review the workload, and run it:

```bash
python -m cliproxyapi.run_benchmark list

python -m cliproxyapi.run_benchmark doctor \
  --cliproxy-config ~/.config/cliproxyapi/config.yaml \
  --models gpt_5.6_terra --suites all --lengths base

python -m cliproxyapi.run_benchmark plan \
  --models gpt_5.6_terra --suites all --lengths chart --concurrency 12

python -m cliproxyapi.run_benchmark run \
  --cliproxy-config ~/.config/cliproxyapi/config.yaml \
  --models gpt_5.6_terra --suites all --lengths chart --concurrency 12 --yes
```

`plan` makes no provider requests. `run` needs `--yes`, so a subscription-impacting launch is never
accidental. Use `status`, `validate` and `summarize` with the same selectors.

Select GPT-6.1 Terra and GPT-6.2 Sol explicitly with `--models gpt_6.1_terra gpt_6.2_sol`
or pass either ID alone. Both use the Codex subscription route and are excluded from
`--models all`. If you already have a proxy configuration, copy their Codex aliases and
both reasoning rules from [the example](cliproxy.example.yaml) before running `doctor`.

`--suites` takes `full_regular`, `hard_regular`, `hard_cot` or `all`. `--lengths` takes `base`,
`standard_chart` (through 32K), `chart` (through 256K), or explicit lengths from `250` to `256k`.
`standard_chart` and `chart` stop at each model's context window, and an explicit length a selected
model cannot hold is refused.

### Set Up CLIProxyAPI

Use a release at or above `7.2.84`; the last release verified with full live runs is `v8.0.48`
(the `8.0.56+` refusal path below is verified against CLIProxyAPI's source and offline stub tests,
and `doctor` warns on newer releases until tested end to end). The runner finds
`cliproxyapi` or `cli-proxy-api` on `PATH`, or uses `CLIPROXY_BIN`. It refuses older releases, warns
about newer ones, and records the release and binary SHA-256 in each result. A resumed file keeps
the release, SHA-256 and client version its checkpoint started with. Set
`CLIPROXY_EXPECTED_SHA256` to require an exact binary, which is compared before the binary is run.
These checks read the binary on disk, so restart the proxy service after an upgrade. When it finds no
binary and no pin was requested, it skips these checks and records the release as
`externally_managed_unattested`. A pin requires a local binary.

Keep the binary, login state, service unit and real configuration outside this repository. Copy
`evaluation/cliproxyapi/cliproxy.example.yaml` elsewhere and authenticate one login per provider.
The example uses the v8 layout, and the runner also reads v7 files. It binds to `127.0.0.1`, turns off proxy
retries and fallbacks, and sets the Claude cloak default to off.

`doctor` and `run` read the proxy address and local key from the file given to `--cliproxy-config`,
using `https` when its `tls.enable` is set. Because the HTTP clients disable environment proxy and
CA overrides (`trust_env=False`) and trust only `certifi`'s CA bundle, use plain `http://127.0.0.1`
on loopback unless the proxy presents a publicly trusted certificate. These variables override it:

```bash
export CLIPROXY_BASE_URL=http://127.0.0.1:8317
export CLIPROXY_API_KEY='your-local-proxy-key'
```

`doctor` refuses the example configuration's placeholder key.

Results keep only a fixed list of model settings, so the key, address, login paths and any other
configuration never reach them. Requests ignore `HTTP_PROXY` and similar variables and do not
follow redirects, so the key stays on loopback. `doctor` checks that each selected alias resolves to the expected route, and that it
appears in `/v1/models`.

The example configuration uses request-marker rules to set `reasoning.effort` on the Codex route,
because the translator would otherwise normalize it. `doctor` reads the configuration's
`payload.override` rules for each selected model that needs them: the last rule that applies must
set each `reasoning.effort` the runner uses, and it refuses a rule it cannot judge, such as one with
body conditions, and an `override-raw` or `filter` rule that touches `reasoning`.

`doctor` also refuses settings that rewrite a prompt: `sensitive-words` on the Antigravity login,
and `strict-mode` or `sensitive-words` in the cloak of the API-key group a run uses. It prints a
`WARNING` and goes on when the proxy may repeat or reroute a request on its own (`request-retry` not
0, `max-retry-credentials` not 1, or a `quota-exceeded` switch turned on), or when `host` is empty
or a wildcard, which makes the proxy listen beyond loopback.

### Choose a Route and Cloak

`doctor` and `run` take `--route` and `--cloak`. `run` counts a Claude result as done only under the
cloak it attests, and `plan`, `status` and `validate` take `--cloak` to count the same way:

```bash
python -m cliproxyapi.run_benchmark run \
  --cliproxy-config ~/.config/cliproxyapi/config.yaml \
  --models claude_haiku_4.5 --suites all --lengths standard_chart \
  --route api --cloak off --yes
```

| Route | `--cloak` | Needs |
| --- | --- | --- |
| `subscription`, the default | Optional, and checked against the proxy's Claude cloak default | Your login |
| `api`, Claude models only | Required | One `api-keys.claude` group per choice, with `cloak.mode` set to `always` for on and `never` for off |

- **Give each cloak choice its own API key.** CLIProxyAPI reads a key's cloak setting from the first
  group holding that key, so two groups sharing a key both get the first group's setting. The runner
  refuses that, and `doctor` refuses a request model that any other API-key credential also serves,
  counting a key's own `prefix` and `models`. The example configuration shows the layout.
- **The subscription cloak is shared.** Its default covers every Claude model on the proxy, so the
  runner checks it and never changes it. Change it only with nothing running.
- **Keep subscription aliases to the subscription.** CLIProxy routes API-key groups and OAuth aliases
  together, so `doctor` refuses a subscription alias that an API-key group also serves.
- **Check what was sent.** Each result records its route and cloak, and a checkpoint resumes only on
  the route that started it: `run` refuses one from the other route before its first request, and
  `plan` and `validate` flag one that mixes routes. `validate` warns about placements whose prompt
  size jumps inside a file, which a cloak or proxy change can cause. To see a real request, set
  `request-log: true` in the proxy configuration for the first few calls.

### Results, Checkpoints and Waits

Results default to
`$HOME/evaluation_results/nolima/nolima_unbounded/cliproxy/<regular|cot>/<model>`. Use
`--results-root` or `NOLIMA_RESULTS_ROOT` to redirect them.

Each successful placement is checkpointed to an adjacent `.partial.json`, and a restart requests
only the missing placements, and answers that returned before a failed request are kept. A
checkpoint resumes only with the `max_tokens` and `thinking_budget` it started with. It also holds
answers from one resolved model. Only a reply names that model, so if the provider starts answering
under another name the run stops without adding the answer; delete the checkpoint to run the whole
file under the model now served. The final
result is written once every placement is ordered, nonempty and error-free. If a run stops between
writing a result and deleting its checkpoint, a worker revisiting that file removes an identical
checkpoint. A conflicting checkpoint stops preflight and leaves both files intact.
A completed job needs no worker. If the run stops
after the last answer but before the result is written, the next confirmed `run` writes the result
without sending a request. `run` and each
worker it starts hold a lock per model, so a second run of the same model is refused while other
models share the root, even if `run` itself has died. Ctrl-C stops a run without losing an answer
already received: the worker gets up to 30 seconds to save its checkpoint while the lock is still
held, and a second Ctrl-C stops it at once. The worker runs in a process group of its own, so the
terminal's Ctrl-C reaches `run`, which passes it on once. A confirmed `run` takes the lock before it
reads the existing files, so another runner cannot change them during dispatch.
SIGTERM and SIGHUP on the runner also request a graceful stop. A forced kill can leave a worker
running. Check its PID in the run status and verify the command before sending it SIGINT.
If the terminal uses `stty tostop`, redirect output to a file so background workers can write progress.
`package_results.py --apply` never writes to `--results-root`: on a live run root where a model's
`.nolima-runs/<model>.lock` already exists, it holds a shared lock across planning and publication
so no cooperating run can start while it exports; on a root without a lock file (an immutable or
read-only snapshot), it still refuses if a lock file appears before copying payloads or publishing
metadata and verifies every copied payload's SHA-256. It locks its output directory against a
second export, anchors every directory walk and file write to `O_NOFOLLOW` directory descriptors
so symlinks cannot redirect writes, and stops rather than replace a file that changed after the
export was planned. It never deletes a file: the manifest and checksums a later export replaces
move to `.replaced/<package>/` in the output directory, outside the package, and stay there.

Use a trusted results directory. Keep `.nolima-runs` and its run directories as real directories.
The runner rejects symlinks at lock, status, event and result filenames. It follows directory links.

Each run writes status and event logs under `nolima_unbounded/.nolima-runs/<run-id>/`, without prompts,
responses, credentials or local paths. A failure is logged by its error class and any HTTP status,
since its message can quote a provider's reply; the message goes to the console. `status --run-id ID`
inspects one run.

Provider `429` responses start one bounded wait of up to five hours and five minutes. Each sleep is
the longer of the backoff and an advertised reset, and after the first five minutes each sleep is at
least an hour. The run stops at once if the advertised reset is further away than the time left.
CLIProxy `503` responses use a separate five-hour wait of the same shape, so replies that alternate
between the two can wait about ten hours in all. A wait is shared by every placement in flight: no
request goes out until its sleep ends, and it counts from the first such response after the
connector's last reply, so any later answer or refusal ends it. Timeouts, dropped connections and `408`, `500`, `502`, `504`
and `529` responses are retried up to five times, and the waits do not use up those retries. Saved
checkpoints stay resumable in every case.

A provider refusal is not an answer. It arrives as Anthropic's `stop_reason: "refusal"`, as an HTTP
400 error from CLIProxyAPI 8.0.56 and later whose message is `claude refusal`, with or without a
category and detail, as a Responses refusal or content filter, or as a Gemini safety, recitation or
escalation stop or blocked prompt, and any text that comes with it is cut short. The runner records
the placement in its checkpoint's `skipped_placements`, with the status code, the provider's
category and the route that sent it, and goes on with the other placements and files. A refused
placement is neither scored nor retried, so its file stays a `.partial.json`, which is never
packaged or charted. `plan` and `status` count refused placements as remaining and say how many
there are, a later `run` leaves them out, and a run that ends with any open finishes in the state
`finished_with_refusals`. `status` lists a checkpoint with nothing else left to send as
`refusals only`. `run --retry-policy-refusals` sends them again, and `status` counts the
ones that run has yet to send in its ETA. An answer obtained that way records the refusal it
replaced as `provider_refusal`, and `format_results.py` counts such answers in its notes and in the
`--chart` pull-request text. Any other HTTP 400 error still stops the run.

### Keep a Long Run Going

Stopping with SIGINT and restarting is safe. One template unit covers every model:

```ini
# ~/.config/systemd/user/nolima@.service
[Unit]
Description=NoLiMa benchmark %i

[Service]
Type=exec
WorkingDirectory=%h/NoLiMa/evaluation
EnvironmentFile=%h/.config/nolima/%i.env
ExecStart=%h/NoLiMa/.venv/bin/python -m cliproxyapi.run_benchmark run $NOLIMA_RUN_ARGS --cliproxy-config %h/.config/cliproxyapi/config.yaml --yes
KillSignal=SIGINT
KillMode=mixed
TimeoutStopSec=15min
Restart=no
```

```bash
# ~/.config/nolima/gpt-5.6-sol.env
NOLIMA_RUN_ARGS=--models gpt_5.6_sol --suites all --lengths chart --concurrency 8
```

Then `systemctl --user start nolima@gpt-5.6-sol`. Starting the same unit again resumes the run.
`KillMode=mixed` sends the stop signal to `run` alone, which passes it on to its worker once.
systemd's default also signals the worker, and that second SIGINT can cut its save short.

### Run the Offline Tests

The tests make no provider requests. They need the needle sets and haystacks from
[step 2 of the main README](../../README.md#2-downloading-data):

```bash
PYTHONPATH=.. python -m unittest discover -s tests -t .
```

Set `NOLIMA_DATA_DIR` when the data lives outside the repository's `data/` folder.

## Publishing Results

### Scoring and NoLiMa-Hard

The base score follows the paper: average each question-needle pair over five haystacks at each short
length, take that pair's maximum across 250, 500 and 1K, then average those maxima. Effective length
is the longest chart length reaching 85% of the base score. `gather_results.ipynb` reads upstream's
result files, and `format_results.py` scores runner results.

The 10 `hard_regular` cases are an exact subset of `full_regular`, so that view is computed from the
regular results and never run separately. `summarize --suites hard_regular --lengths standard_chart`
prints it, and `package_results.py` refuses to package if the Hard needle set has drifted from the
full one. The formatter repeats that check before projecting Hard results. Hard summaries use
all three baseline lengths even when only longer columns are selected. If any baseline length
is incomplete, the summary shows available scores and leaves the derived statistics unavailable.
Effective length covers the displayed lengths. A selection missing a step from 1K through its
last displayed length shows `n/a` instead of inferring a result from a gap.

Claimed Length in the tables is the context window on the provider's model card, not what a login
allows or what was tested.

### Package Complete Results

`package_results.py` copies a model's complete results into one verified folder per model and
condition. A model is packaged once `full_regular` and `hard_cot` are complete through 32K, and longer
lengths are added cell by cell. Payloads are copied byte for byte, and partial or invalid files are
never included.

```bash
python -m cliproxyapi.package_results \
  --results-root ~/evaluation_results/nolima \
  --models claude_haiku_4.5 \
  --condition cloak_off \
  --output-dir ~/evaluation_results/nolima_packages \
  --dry-run
```

Repeat with `--apply` to write the package, and check a downloaded one with `sha256sum -c SHA256SUMS`.
Pass `--condition cloak_on` or `cloak_off` for Claude models and `not_applicable` for the others. A
`cloak_on` package's name ends in `_cloak_on`.
Every payload must record the cloak default that condition names, and none for `not_applicable`. Use
repeatable `--note` text to record evidence and its limits. If a hard stop leaves temporary files
in a package, export to a fresh output directory. The exporter refuses unexpected files to protect
other data.

`format_results.py` prints the tables from verified packages, and `--live-root` adds an unscored
in-progress section:

```bash
python -m cliproxyapi.format_results \
  --packages ~/evaluation_results/nolima_packages \
  --live-root ~/evaluation_results/nolima
```

### Add a Model's Results to the Chart

Models marked † go on the chart with that mark.

1. Finish the run, then package it as above.
2. Print the Markdown for that package:

   ```bash
   python -m cliproxyapi.format_results \
     --packages ~/evaluation_results/nolima_packages/results_<model>_nolima_unbounded_cliproxy \
     --chart
   ```

3. Paste the row into the main table and add the Updates line. Paste the group into the NoLiMa-Hard
   table, above **Reasoning Models**.
4. Add the model's row to the table under [Run Conditions](#run-conditions). If it is the provider's
   first model, add a note above that table for the settings its models share.
5. Build a fresh zip without local Unix UID/GID extra fields
   (`zip -Xqr results_<model>_nolima_unbounded_cliproxy.zip results_<model>_nolima_unbounded_cliproxy`),
   verify `sha256sum -c SHA256SUMS` and scan the package for any unintended local paths or personal
   identifiers before attaching it to the pull request. `--chart` also prints the pull-request
   text, with a placeholder for each distinct package name. Use distinct names for separate archives.

## Models and How They Differ

### How Models Are Run

The runner omits the output limit unless the provider requires one. For Claude, it sends the
model card's maximum. The published benchmark limited output to 192
tokens, or 1,536 including reasoning for reasoning models. Those limits were a cost measure, and
modern reasoning often needs far more.

Each provider's login sets what its models share:

| Provider | Login | Output limit sent | Sampling sent |
| --- | --- | --- | --- |
| OpenAI | Codex | None | None |
| Anthropic | Claude | Card maximum | None, except `temperature` 0 and `top_p` 1 on Claude Haiku 4.5 regular suites |
| Google | Antigravity | None | None, apart from the fixed `seed` 43 that upstream's Gemini requests also send |

Each model sets its own reasoning:

| Model | Regular suites | Hard CoT |
| --- | --- | --- |
| GPT-5.6 Sol, Terra, Luna | `reasoning.effort=none` | `reasoning.effort=max` |
| GPT-6 Astra † | `reasoning.effort=low` | `reasoning.effort=max` |
| GPT-6.1 Terra † | `reasoning.effort=low` | `reasoning.effort=max` |
| GPT-6.2 Sol † | `reasoning.effort=low` | `reasoning.effort=max` |
| Claude Fable 5 † | thinking always on (`effort=low`) | thinking always on (`effort=max`) |
| Claude Opus 5 | thinking disabled (`effort=low`) | adaptive thinking (`effort=max`) |
| Claude Haiku 4.5 | thinking disabled | manual thinking, budget 192 tokens below the requested limit |
| Gemini 3.6 Flash † | `thinkingLevel=low` | `thinkingLevel=high` |

† marks a model that cannot run without reasoning enabled.

Anthropic's API requires `max_tokens`, so new Claude requests use the model card's maximum.
Results record the settings requested from the proxy. A blank `max_tokens`, `temperature` or
`top_p` means the runner omitted that field. The proxy can change what reaches the provider.

Regular suites use the published prompt. `hard_cot` pairs the 10 NoLiMa-Hard cases with the published
Chain-of-Thought prompt and the model's highest reasoning setting, a combination no published row
used.

Standard lengths use 26 placements, and 64K, 128K and 256K use 11. A complete selection makes 80,640
calls for a model that holds every length, and fewer for one with a smaller context window. Hard
suites skip 2K, as the published Hard chart does.

Every result uses one format: upstream's result fields without its local paths (`result_dir`,
`log_placements_dir` and `model_config_path`), plus `model_config`, `resolved_model`,
`client_version` and `test_hash`. `model_config` holds only the settings listed in
`benchmark_common.PUBLIC_CONFIG_KEYS`, among them the CLIProxy release and SHA-256 and, for Claude,
`client_cloak_default`. The route is recorded per placement: an answer sent through an API key
carries `transport_provenance` with `authentication: api_key`, and a placement without it came
through the subscription. A checkpoint's open refusals record their route as `subscription` or
`api`, so a checkpoint that has only refusals also resumes only on its own route. An answer given on
a retry after a provider refusal carries `provider_refusal`.

`test_hash` is a result's one identity, a SHA-256 of every field except the name, the answers,
`resolved_model`, `client_version`, `conversion`, a checkpoint's `skipped_placements` and four
`model_config` settings that differ between stored runs of one test: the proxy release and SHA-256,
`max_tokens`, and the `thinking_budget` that follows it. A run skips a complete file or resumes a checkpoint only when the
hash matches the experiment it would run now, from the current needle sets, seeds and cloak. A
complete file stays valid under a higher output cap only if none of its answers stopped at the old
cap; otherwise it conflicts and is not reused. The cloak is part of the hash and the route is not, so a complete file is skipped on
either route, while a checkpoint resumes only on its own route. No run writes a file that holds
answers from both routes, so one that does conflicts.

Runs made before the format was settled were converted without being rerun: responses, scores and
token counts are unchanged, and each file's `conversion` block records its source SHA-256 and the
values it replaced. Those values are recorded against the first converted format, so some belong to
fields results no longer carry, such as `harness_version` and `provenance`. The few placements the
old 192-token limit cut off were rerun, and that block keeps their original results.

### Run Conditions

These settings apply to the runs listed here. The table uses provider token counts, including
reasoning in output counts.

- **Claude Haiku 4.5, Claude subscription login:** Regular runs request disabled thinking with `temperature` 0 and `top_p` 1. They first ran with a 192-token limit, and the 8 placements it cut off were rerun with the model's 64,000-token maximum, so every regular answer finished on its own. The longest was 192 tokens and ended with `end_turn`. CoT runs used manual thinking with a 32,576-token budget inside a 32,768-token limit, and none reached it. Claude Haiku 4.5 rejected the needle as inserted text in 737 placements, 1.1% of its answers. 651 of those still named the character and count as correct; scored as wrong, its base score would be 86.8 instead of 88.6, its 1K to 32K scores 0.4 to 1.0 lower, and its NoLiMa-Hard w/o CoT base 67.7 instead of 71.2.
- **GPT-5.6, Codex subscription login:** regular runs use `reasoning.effort=none` and reported no reasoning tokens, and CoT runs use `reasoning.effort=max`. The runner omits the output limit, `temperature` and `top_p`. The model cards list a 1,050,000-token context window, 922,000 maximum input, and higher prices above 272K input. CLIProxyAPI's catalog lists 372K for this login, and no run here went past 256K. The provider reports a median of 391 prompt tokens above the context length on regular runs, where the benchmark adds about 85, so roughly 300 are unexplained. CoT runs report a median of 430. Placements that first reported prompts more than 1,000 tokens above their context were rerun on CLIProxyAPI v8.0.48 and came back at the normal size. The cause is unknown, and each result file keeps the original.
- **Gemini 3.6 Flash, Antigravity login:** regular runs use `thinkingLevel=low`, the lowest level this login offered. Google's API also lists `minimal` and has no level that turns thinking off. CoT runs use `thinkingLevel=high`. The runner omitted the output limit, `temperature` and `top_p`. All 80,640 responses recorded `stop`. Reasoning makes up nearly all of the total output reported in the table below: the longest non-reasoning answer segments were 298 answer tokens on regular runs and 640 answer tokens on CoT runs. The proxy's alias replaced the model name in every response, so result files name `gemini-3.6-flash`, which proxy logs show Google serving for this route in the runs from September 26 to October 7. Earlier runs have no such log line, so for them the name is inferred. The login no longer offers this model, so these results cannot be extended.

| Model | Longest regular output | Longest CoT output | CoT over 1,536 tokens | Prompt tokens above context |
|---|---|---|---|---|
| Claude Haiku 4.5 | 192 | 20,857 | 2.4% | Public tokenizer undercounts: about +110 at 250, +980 at 32K, about 3% over the column heading |
| GPT-5.6 Terra | 18 | 39,855 | 38.4% | Median +391 regular, +430 CoT; 103 CoT placements rerun |
| GPT-5.6 Sol | 20 | 26,982 | 7.0% | Median +391 regular, +430 CoT; 2 regular placements rerun |
| GPT-5.6 Luna | 30 | 39,929 | 26.8% | Median +391 regular, +430 CoT; 3 CoT placements rerun |
| Gemini 3.6 Flash † | 62,963 | 63,555 | 30.3% | Median +89 regular, +129 CoT |

## Caveats

### The Claude Cloak

The cloak is a CLIProxyAPI option that adds the Claude Code client identity and can rewrite the
benchmark's system instructions. What it sends depends on the release:

- On v7 releases, [the OAuth path](https://github.com/router-for-me/CLIProxyAPI/blob/fbe116071a0e46525edddd6398043eca8fd90a99/internal/runtime/executor/claude_executor.go#L1927-L1971)
  replaces caller system text with a fixed reminder and adds Claude Code's instructions to `system`,
  1,902 tokens on the [newer Claude tokenizer](#token-counts).
- On v8 releases, caller system text arrives as a system message after the question, with the Claude
  Code identity and a date reminder, about 126 tokens on the same tokenizer.

Keep cloak-on and cloak-off runs in separate results roots.

In a v8 configuration, `upstream.claude.disable-claude-cloak-mode` sets the default for every Claude
model on the proxy. CLIProxy also reads the earlier `oauth.providers.claude` spelling and then the v7
top-level field, and the first one present wins, as it does in the runner. A credential's
`cloak_mode` can override the default. The runner does not read credentials, so `doctor` prints
only the default, and results record it as `client_cloak_default`. A run refuses to resume results
saved under a different default.

Haiku 4.5's cloak-off label comes from the historical proxy default. Its outbound requests were not
captured, but prompts of about 360 tokens at length 250 leave no room for the instructions v7 adds.
Cache counters cannot show this, because the proxy adds cache markers with or without the cloak, and
[Anthropic ignores a marked prefix under 4,096 tokens on Haiku 4.5](https://platform.claude.com/docs/en/build-with-claude/prompt-caching#cache-limitations).
On v8, compare prompt tokens inside one file instead: the same prompt is about 126 tokens larger with
the cloak on.

An API key cannot reproduce the subscription cloak. Both add the Claude Code identity and a date
reminder, but on an API key the caller's system text stays in `system`, while a subscription sends it
as a system message after the question. Results from the two routes are not the same prompt.

### Token Counts

Models from Claude Opus 4.7 on use a newer tokenizer, which
[Anthropic says](https://platform.claude.com/docs/en/build-with-claude/token-counting) produces about
30% more tokens for the same text. The public tokenizer the runner uses to cut context does not model
it, so Anthropic counted about 39% more tokens on this benchmark's text.
Claude Haiku 4.5 predates that tokenizer, and the public one is within about 3%.

New runs on those newer models use a token scale of 1.3, which holds about 34K at "32K", about 7% over
the column heading. The runner reports results stored at another scale as conflicts, so a run at a new
scale needs an empty results root.

### What Recorded Runs Showed

These are the cases that changed how results should be read.

- **A login can decide whether a run works at all.** A Claude model can return only `429` responses
  on a subscription without the cloak.
- **A proxy can drop a setting.** The runner sent `effort=low` on a Claude regular suite, but the one
  request inspected, on CLIProxyAPI v8.0.46, reached Anthropic without it.
- **A provider can refuse a call.** Anthropic's safety classifier can block individual Claude calls
  on ordinary book text, under categories such as `cyber`, and an identical request can be refused
  once and answered on a repeat. Since CLIProxyAPI 8.0.56 the proxy reports a refusal as an HTTP 400
  error instead of a reply. Refused placements stay open rather than scoring zero, as
  [described above](#results-checkpoints-and-waits), and retrying them sends the refused text again.
- **A model can reject the needle.** Claude models in particular sometimes say the needle sentence
  was inserted into the text, or is a prompt injection, and decline to use it, mostly at short
  lengths where the sentence stands out. NoLiMa scores an answer as correct when its scored part
  contains the character's name: the whole answer for regular prompts, and only the last line for
  Chain-of-Thought. So such an answer still scores when it names the character there while
  rejecting the sentence, and scores zero when it does not. [Run Conditions](#run-conditions) gives each model's
  count where it was measured, by reading every answer that calls the needle inserted or out of
  place.
- **A login can retire a model.** The Antigravity login no longer offers Gemini 3.6 Flash, so `doctor`
  fails for it, because the proxy no longer lists it, and `--models all` leaves it out.
