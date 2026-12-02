# Progress log of the repository

This file records the steps that change the shared parts of the repository: `packages/`, the workspace files and the layout. Each model keeps its own log, for example `models/sd-turbo/PROGRESS.md`. The rules for entries are in `AGENTS.md`. The device names are in the table at the top of `models/sd-turbo/PROGRESS.md`, plus one new name:

| Name in this log | Device | Runtime |
|---|---|---|
| Mac Chrome | the same Mac as "Mac native" | the user's Google Chrome, WebGPU, the WASM build, driven by the Claude in Chrome extension |

## 2026-11-19: Bun monorepo, step 1 of the restructure

The user asked for five things: an automatic harness for the iPhone, a Bun monorepo with SD-Turbo as the first model, a design system for the demo pages, every script on Bun or uv, and a clean layout. This step does the monorepo, the scripts and the layout. The other parts are later steps.

Moves:

| Old path | New path |
|---|---|
| `engine/`, `compare/`, `benchmark/`, `weights/`, `golden/` | `models/sd-turbo/` (same names) |
| `README.md`, `plan.md`, `PROGRESS.md` | `models/sd-turbo/` |
| `index.html`, `index.ts`, `onnx-pipeline.ts`, `globals.d.ts`, `reference_output.png` | `models/sd-turbo/baseline/` |
| `*.py` | `models/sd-turbo/python/` |
| `quant_plan.json`, `quant_plan_8bit.json`, `quant_sensitivity.txt`, `quant_eval.txt`, `quant_eval_8bit.txt`, `quant_eval/` | `models/sd-turbo/quant/` |
| `dom.ts`, `errors.ts`, `breadcrumbs.ts`, `probe-store.ts` | `packages/browser/src/` |
| `memory/`, `watchdog/`, `capabilities/`, `crumbs.jsonl` | `packages/probes/` |
| `crumb-sink.ts` | `packages/server/src/crumbs.ts` |

Deleted, because a build makes them again: `dist/`, `node_modules/`, `package-lock.json`, `__pycache__/`, and the two webpack chunks at the root, `3f8fcd97177ed35d4f32.mjs` and `ae86c793c46ed060a6f3.wasm`. Deleted, because Bun replaces them: `webpack.config.ts`, `tsconfig.json`, `tsconfig.node.json`.

New files:

- `package.json`: the Bun workspaces `packages/*` and `models/*`, and the root commands `serve`, `serve:lan`, `build`, `typecheck`.
- `tsconfig.base.json`: the compiler options that every workspace extends.
- `.gitignore`: build output, `node_modules/`, and the model data in `models/*/weights/` and `models/*/golden/`.
- `packages/server/src/main.ts`, `files.ts`, `tls.ts`: the web server. It replaces `python3 -m http.server` and the webpack dev server.
- `models/sd-turbo/build.ts`: builds `dist/baseline.js` and `dist/benchmark.js` with `Bun.build`, and copies the onnxruntime-web `.wasm` and `.mjs` files into `dist/`.
- `package.json` and `tsconfig.json` in each workspace.

Changed files:

- `CLAUDE.md`: the new layout, the commands, and the rule to run scripts with Bun or uv.
- `AGENTS.md`: which log gets an entry.
- `models/sd-turbo/README.md`: the new commands and paths.
- `models/sd-turbo/benchmark/index.ts`, `onnx-runner.ts`, `paths.ts`, `models/sd-turbo/baseline/index.ts`, `index.html`, the three probe pages: the new import paths. The baseline page now loads `../dist/baseline.js`.
- `models/sd-turbo/python/quant_plan.py`, `quant_eval.py`: the quant files are in `quant/`.
- `models/sd-turbo/engine/testdata/make_packed_layers.py`: it imports `pack_weights.py` from `python/`.

Design choices:

- `engine/`, `weights/` and `golden/` stay next to each other in `models/sd-turbo/`. So every relative path in the Rust tests and in the engine pages stays the same. No Rust file changed.
- The Python scripts run from `models/sd-turbo/`, for example `uv run python/dump_golden.py`. Their paths `weights/` and `golden/` are relative to that folder, so they did not change.
- The server serves the whole repository folder, as `python3 -m http.server` did. It refuses each path with a part that starts with a dot, so `.git` is not served. It sends `cache-control: no-cache`, so a new build always reaches the page.
- The server has no time limit per request (`idleTimeout: 0`). The default of Bun is 10 s, and a 1 GB weight file takes longer on Wi-Fi.
- The engine stays its own Cargo crate. A root Cargo workspace is not needed with one Rust model.
- The empty `apps/` folder was not kept. The demo site gets it in a later step.

Command: `bun install`, in the repository folder. Device: Mac.

```
+ @types/bun@1.3.10
+ @webgpu/types@0.1.74
+ typescript@7.0.2

46 packages installed [7.57s]
```

Command: `bun run typecheck`, in the repository folder. Device: Mac.

```
@inference/browser typecheck: Exited with code 0
@inference/server typecheck: Exited with code 0
@inference/probes typecheck: Exited with code 0
@inference/sd-turbo typecheck: Exited with code 0
```

Mutation check: a file `packages/browser/src/mutation-check.ts` with `const broken: number = 'text';` made the check fail. The file was deleted.

```
@inference/browser typecheck: src/mutation-check.ts(1,7): error TS2322: Type 'string' is not assignable to type 'number'.
@inference/browser typecheck: Exited with code 1
```

Command: `bun run build:web`, in `models/sd-turbo/`. Device: Mac.

```
built dist/baseline.js, dist/benchmark.js, dist/baseline.js.map, dist/benchmark.js.map
```

Command: `bun run build:wasm`, in `models/sd-turbo/`. Device: Mac.

```
[INFO]: ✨   Done in 3.94s
[INFO]: 📦   Your wasm pkg is ready to publish at /Users/teimurgasanov/Projects/inference/models/sd-turbo/engine/web/pkg.
```

Command: `cargo test --release --test silu --test tokenizer --test noise -- --nocapture`, in `models/sd-turbo/engine/`. Device: Mac native.

```
SiLU: 100003 values, largest error 9.536743e-7
test result: ok. 1 passed; 0 failed; 0 ignored; 0 measured; 0 filtered out; finished in 0.17s
```

Command: `cargo test --release --no-fail-fast`, in `models/sd-turbo/engine/`. Device: Mac native. Three test files failed, each on the 250 ms submit limit. All other files passed, among them `packed_layers`, `pipeline`, `stream_weights`, `taesd`, `text` and `unet_packed`.

```
attention_self: attention_self: timed submit 15 submit with 1 runs took 890.7 ms, the limit is 250.0 ms
linear: linear: timed submit 17 submit with 128 runs took 250.5 ms, the limit is 250.0 ms
up_blocks.2.attentions.2 proj_in: one submit took 392.5 ms, the limit is 250.0 ms
```

Reruns of the three files, one at a time. Device: Mac native.

```
attention_cross: attention_cross: timed submit 28 submit with 32 runs took 803.4 ms, the limit is 250.0 ms
test result: FAILED. 0 passed; 1 failed; 0 ignored; 0 measured; 0 filtered out; finished in 5.08s
linear: linear: timed submit 20 submit with 128 runs took 307.6 ms, the limit is 250.0 ms
test result: FAILED. 0 passed; 1 failed; 0 ignored; 0 measured; 0 filtered out; finished in 2.76s
test result: ok. 1 passed; 0 failed; 0 ignored; 0 measured; 0 filtered out; finished in 14.62s
```

Then `cargo test --release --test attention --test layers`, 3 times:

```
attention_self: attention_self: timed submit 22 submit with 1 runs took 609.4 ms, the limit is 250.0 ms test result: FAILED. 0 passed; 1 failed; 0 ignored; 0 measured; 0 filtered out; finished in 2.57s 
test result: ok. 1 passed; 0 failed; 0 ignored; 0 measured; 0 filtered out; finished in 9.73s test result: ok. 1 passed; 0 failed; 0 ignored; 0 measured; 0 filtered out; finished in 9.84s 
test result: ok. 1 passed; 0 failed; 0 ignored; 0 measured; 0 filtered out; finished in 9.53s test result: ok. 1 passed; 0 failed; 0 ignored; 0 measured; 0 filtered out; finished in 7.05s 
```

The failures are timing failures, not path failures: each test read its files and ran. No Rust file changed. The model log records the same attention failure on the 250 ms limit before this step ("the attention test failed 2 times out of 4 runs"). During these runs, other programs on the Mac used the CPU: two `bun server.ts` processes of the Telegram plugin at 98% each. Their GPU use is not measured.

Command: `uv run engine/testdata/silu/make_data.py`, in `models/sd-turbo/`. Device: Mac, Python through uv. The md5 of the two files was the same before and after:

```
9e8c1af4d36f7d4e427031c203672b72
f88de652352765e204b29371aca8df18
```

Command: `uv run engine/testdata/make_packed_layers.py`, in `models/sd-turbo/`. This checks the new import path of `pack_weights.py`. The md5 of each `*_q4` and `*_q8` folder was the same before and after. Last lines:

```
conv3x3_stride2_q8 (down_blocks.0.downsamplers.0.conv): input (1, 320, 64, 64) -> output (1, 320, 32, 32), levels -127 to 127
packed testdata unchanged
```

Command: `bun run serve`, in the repository folder, then `curl` for each path. Device: Mac.

```
serving /Users/teimurgasanov/Projects/inference at http://127.0.0.1:8765/
200 text/html;charset=utf-8 13461 /models/sd-turbo/engine/web/generate.html
200 application/wasm 1275237 /models/sd-turbo/engine/web/pkg/engine_bg.wasm
200 application/json;charset=utf-8 119668 /models/sd-turbo/weights/unet_q8.json
200 application/octet-stream 65624 /models/sd-turbo/golden/starting_noise.safetensors
200 text/html;charset=utf-8 1639 /models/sd-turbo/benchmark/
200 text/javascript;charset=utf-8 189302 /models/sd-turbo/dist/benchmark.js
200 text/html;charset=utf-8 950 /packages/probes/memory/
404 text/plain;charset=utf-8 9 /.git/config
404 text/plain;charset=utf-8 9 /models/../.git/HEAD
404 text/plain;charset=utf-8 9 /models/sd-turbo/missing
200 866195840 0.426235s unet_q8.bin
866195840
204
```

The last two lines: the size of `unet_q8.bin` on disk is the same as the bytes served, and `POST /crumb` returned 204. The test breadcrumb was then removed from `crumbs.jsonl`.

Page: `http://127.0.0.1:8765/models/sd-turbo/engine/web/index.html`. Device: Mac Chrome.

```
SiLU: 100003 values, largest error 9.536743e-7
```

Page: `http://127.0.0.1:8765/models/sd-turbo/engine/web/generate.html`, golden prompt, seed 42, Generate. Device: Mac Chrome. The weights came from the network, because this browser had no OPFS copy yet.

```
text_encoder: 372 tensors in 372 GPU buffers, 1361551360 bytes, largest buffer 202375168 bytes; from network in 5.47 s
text_encoder: ran in 0.43 s; measured peak 1364710096 bytes (1364.7 MB)
unet_q8: 968 tensors in 968 GPU buffers, 866172176 bytes, largest buffer 29491200 bytes; from network in 3.21 s
unet: ran in 2.04 s; measured peak 979476080 bytes (979.5 MB)
taesd: ran in 0.47 s; measured peak 201474352 bytes (201.5 MB)
image bytes: 1064 of 1048576 differ from golden/unet_q8/taesd_image, by at most 1
```

The image compare line is the same as the Mac Chromium line before the move.

The benchmark page, the baseline page and the three probe pages each loaded their script with HTTP 200, and the console had no errors. Their runs were not started. Device: Mac Chrome.

Not measured on the iPhone. `bun run serve:lan` was not started in this step.

Conclusion: the repository is a Bun monorepo. The engine, the tests and the pages give the same results from the new paths.

Next step: the iPhone harness in `packages/harness/`. It drives Safari on the iPhone over USB with `safaridriver`, opens a page, and saves the result of the page on the Mac.

## 2026-11-19: Client, design system, site and iPhone harness, steps 2 to 5 of the restructure

The user asked to finish all parts of the restructure in one prompt. This entry covers the four parts that were left: the typed client of the engine, the design system, the site with the public demo and the developer pages, and the iPhone harness.

Files added:

- `models/sd-turbo/client/`: the typed TypeScript client of the engine. `engine.ts` (WASM load and GPU), `weights.ts` (stream a weight file into the engine), `cache.ts` and `download.ts` (OPFS cache), `golden.ts`, `image.ts`, `pipeline.ts` (one image in three stages, with events), `schedule.ts`, `noise.ts`, `urls.ts`, `fetch.ts`, `engine-types.ts`.
- `models/sd-turbo/client/tests/`: the test suite of SD-Turbo: `silu`, `layers`, `attention`, `taesd`, `bench`, `weights`, `golden-image`, `make-20` and `profile`.
- `packages/ui/`: the design system. `tokens.css`, `base.css`, `layout.css`, `components.css`, `dom.ts`, `format.ts`, and the components `button`, `badge`, `progress`, `log`, `steps`, `meter` and `topbar`.
- `packages/browser/src/run-event.ts`, `report.ts`, `test-suite.ts`: the events that a test page sends to the Mac, and the shape of a test suite.
- `packages/server/src/runs.ts`, `server.ts`, `cert.ts`: the `POST /report` route, the server as a function, and `bun run cert`.
- `packages/harness/`: `bun run phone`. `device.ts`, `safaridriver.ts`, `webdriver.ts`, `args.ts`, `print.ts`, `run.ts`, `main.ts`.
- `apps/site/`: the site. Pages `/`, `/sd-turbo/`, `/sd-turbo/dev/` and `/sd-turbo/benchmark/`.

Files deleted:

- `models/sd-turbo/engine/web/`: the pages `index.html`, `layers.html`, `attention.html`, `taesd.html`, `bench.html`, `weights.html`, `generate.html`, and the modules `weights.js`, `golden.js`, `stages.js`. Their code is now in `client/` and in the tests page. wasm-pack now writes `engine/pkg/`, with TypeScript types.
- `models/sd-turbo/benchmark/index.ts` and `index.html`: the page is now `apps/site/src/sd-turbo/benchmark/`. The logic files stay in `models/sd-turbo/benchmark/`.
- `toRgba` in `models/sd-turbo/benchmark/image.ts`: it was a copy of the same function in `client/image.ts`.

Changed files: `package.json` (workspace `apps/*`, scripts `phone` and `cert`), `tsconfig.base.json` (lib `es2023`, for `findLastIndex`), `.gitignore` (`runs/`), `packages/server/src/files.ts` (it serves `apps/site/dist/` first), `packages/server/src/tls.ts` (it picks the Mac address that the certificate names), `models/sd-turbo/benchmark/engine-runner.ts`, `inputs.ts`, `paths.ts` (they use the client), `models/sd-turbo/build.ts` (it builds only the baseline), `CLAUDE.md`, `AGENTS.md`, `README.md`, `models/sd-turbo/README.md`.

Design choices:

- The design system follows the Orca app, which the user named. Its CSS in `/Applications/Orca.app` (version 1.4.262) has neutral grays (`#0a0a0a`, `#171717`, `#f0f0f0`, `#e5e5e5`), a radius of 10 px (`--radius: .625rem`), one blue (`#1447e6`), the system font, and SF Mono. The tokens take those values. Only values were taken, no code and no logo.
- No UI framework. The pages build their elements with a 20-line `h()` function. On the iPhone, the JS heap shares the 1920 MB tab budget with the GPU, so a small page leaves more room for the model.
- A test page sends each line, number and result with `navigator.sendBeacon`. A beacon still goes out when iOS kills the tab right after it. The server checks each event with `parseRunEvent` and saves it in `runs/<run>.jsonl`. Separate beacons can arrive out of order, so each event has a `seq` number, and a block of many lines goes as one event.
- The harness starts the server in its own process. So it gets the events of its run at once, with no polling of files.
- The harness uses safaridriver, the WebDriver server of Safari. WebDriver can drive Safari on an iPhone that is connected with a cable. The harness checks the session every 15 s, so a lost window ends the run with a reason.
- A test page that loads a second time with the same run id reports a failure and stops. iOS reloads a tab after it kills it, and without this mark the test would start again in a loop.
- The demo downloads the model to OPFS only after a tap on "Download", because 2.24 GB must never start by itself on a phone. The download writes to storage only, with no GPU memory.
- The demo uses `client/schedule.ts` (sigma 14.614646911621094, timestep 999) and not the golden files, because a public site will not have `golden/`. The golden-image test checks that the two agree.
- A failed write to the cache no longer stops a weight load. The load goes on from the network, and the result names the cache error. Before, a full storage stopped the image.
- In the browser tests, a kernel test passes if the engine does not throw, as on the old pages. SiLU also checks the native bound of 1e-4. The golden image passes with a byte difference of at most 1, the result on the Mac before the restructure.
- `bun run phone` builds the site first. A site bundle that is older than the event format sends events that the server refuses, which happened once in this step (see below).

Command: `bun run typecheck`, in the repository folder. Device: Mac.

```
@inference/browser typecheck: Exited with code 0
@inference/ui typecheck: Exited with code 0
@inference/probes typecheck: Exited with code 0
@inference/server typecheck: Exited with code 0
@inference/sd-turbo typecheck: Exited with code 0
@inference/harness typecheck: Exited with code 0
@inference/site typecheck: Exited with code 0
```

Command: `bun run build`, in the repository folder. Device: Mac.

```
@inference/probes build: Exited with code 0
@inference/sd-turbo build: built dist/baseline.js, dist/baseline.js.map
@inference/sd-turbo build: Exited with code 0
@inference/site build: built 4 pages, 13 files
@inference/site build: Exited with code 0
```

Command: `curl` for each address, with `bun run serve`. Device: Mac. The `/report` line sends a run id with a space and a `!`.

```
200 text/html;charset=utf-8 /
200 text/html;charset=utf-8 /sd-turbo/
200 text/html;charset=utf-8 /sd-turbo/dev/
200 text/html;charset=utf-8 /sd-turbo/benchmark/
200 application/wasm /models/sd-turbo/engine/pkg/engine_bg.wasm
HTTP/1.1 200 OK
content-length: 866195840
run must match [A-Za-z0-9_-]{1,80} 400
```

Page: `http://127.0.0.1:8765/sd-turbo/dev/?test=all&run=chrome-all-1`. Device: Mac Chrome. The result lines from `runs/chrome-all-1.jsonl`:

```
silu: PASSED: largest error 9.536743e-7, bound 0.0001
layers: FAILED: FAILED: conv1x1: timed submit 15 submit with 512 runs took 258.8 ms, the limit is 250.0 ms
attention: PASSED: 2 cases ran
bench: PASSED: benchmarks ran
weights: PASSED: live 0 bytes after free
golden-image: total: 8.24 s
golden-image: image bytes: 1064 of 1048576 differ from golden/unet_q8/taesd_image, by at most 1
golden-image: PASSED: image bytes: 1064 of 1048576 differ from golden/unet_q8/taesd_image, by at most 1
make-20: image 1 of 20: 6.83 s; longest submit 101.4 ms; live 0 bytes; WASM memory 186384384 bytes; 1064 image bytes differ, by at most 1
make-20: image 2 of 20: 5.86 s; longest submit 90.9 ms; live 0 bytes; WASM memory 186384384 bytes; 1064 image bytes differ, by at most 1
make-20: image 3 of 20: 7.46 s; longest submit 93.6 ms; live 0 bytes; WASM memory 186384384 bytes; 1064 image bytes differ, by at most 1
make-20: image 4 of 20: 7.02 s; longest submit 130.1 ms; live 0 bytes; WASM memory 186384384 bytes; 1064 image bytes differ, by at most 1
make-20: image 5 of 20: 5.54 s; longest submit 85.1 ms; live 0 bytes; WASM memory 186384384 bytes; 1064 image bytes differ, by at most 1
make-20: FAILED: FAILED: text_model.encoder.layers.0: one submit took 338.6 ms, the limit is 250.0 ms
profile: FAILED: FAILED: copy: calibration submit with 1 runs took 296.4 ms, the limit is 250.0 ms
done false 6 of 9 tests passed
```

The golden image is byte for byte the same as before the restructure: 1064 of 1048576 bytes differ, by at most 1. The three failures are submits over 250 ms on the Mac. In the same run, the UNet took 3.99 s, against 2.04 s in the run of the entry before this one, so the GPU of the Mac was busy with other work. The cause is not measured. The doubled "FAILED: FAILED:" came from the runner and the test, and the runner now writes it once.

Failed run, and the fix: `?test=profile&run=chrome-profile-1`, on a fresh page. Device: Mac Chrome.

```
profile: FAILED: Cannot read properties of undefined (reading '__wbindgen_malloc')
```

The tokenizer was made before the WASM module had loaded, because `loadTokenizer` did not wait for it. The public demo had the same race. `client/engine.ts` now loads the WASM module once (`loadWasm`), and `loadTokenizer` and `openSession` both wait for it. The same page then got past the tokenizer (`run=chrome-profile-2`):

```
profile: FAILED: text embeddings: one submit took 429.5 ms, the limit is 250.0 ms
```

This is the slow "text embeddings" submit on the Mac that `models/sd-turbo/plan.md` step 7 already lists.

Page: `http://127.0.0.1:8765/sd-turbo/`, the example prompt "a lighthouse on a cliff at sunset, oil painting", seed 42, Generate. Device: Mac Chrome. The model card showed "Ready", because the weights were in OPFS from the tests. The steps of the run card:

```
done Read the prompt | 12 of 77 token slots used. ;; done Text encoder | Turns the ids into 77 vectors of 1024 numbers. | 278 ms ;; done Denoise, one step | The UNet turns random noise into a 4 x 64 x 64 latent image. | 1.84 s ;; done Decode | TAESD turns the latent into 512 x 512 pixels. | 448 ms ##ARIA Done. Change the prompt or the seed for a new image.
```

The image showed a lighthouse on a cliff, and the caption said 4.55 s. The console had no errors. A screenshot also showed a bug: the hidden "Weights" bar was visible, because a `display: flex` class beats the `hidden` attribute. `base.css` now has `[hidden] { display: none !important; }`.

Page: `http://127.0.0.1:8765/sd-turbo/benchmark/?run=chrome-bench-1&runs=1&warm=1&runtimes=engine`. Device: Mac Chrome. The plan started by itself and reloaded the page for each run:

```
engine run 0: cold 4.60 s
engine run 0: warm 1 4.14 s
engine run 1: cold 4.32 s
engine run 1: warm 1 7.43 s
done true 2 of 2 runs succeeded
```

In this run, the table lines arrived in a mixed order, because separate beacons overtook each other. The table now goes as one event. The cold time no longer includes a separate fetch of `engine.js`, because the engine JavaScript is now bundled into the page.

Width check: each of the four site pages in an iframe 390 px wide. Device: Mac Chrome. `scroll` equal to `inner` means no sideways scroll.

```
{"/":{"inner":386,"scroll":386,"wide":[]},"/sd-turbo/":{"inner":386,"scroll":386,"wide":[]},"/sd-turbo/dev/":{"inner":386,"scroll":386,"wide":[]},"/sd-turbo/benchmark/":{"inner":386,"scroll":386,"wide":[]}}
```

Command: `bun run phone sd-turbo:silu`. Device: Mac, with the iPhone on the cable.

```
device: Teimur’s iPhone, iOS 26.7.1, 00008140-0010650421BB001C
FAILED: the certificate names 10.120.1.125, 127.0.0.1, but the Mac has 10.120.1.165, 100.124.252.28, 192.168.64.1, 192.168.139.3, 192.168.158.0, 192.168.156.0, 169.254.134.91: make a new certificate with mkcert
```

The Wi-Fi address of the Mac changed since the certificate was made. Command: `bun run cert`. Device: Mac.

```
The certificate is at "/Users/teimurgasanov/.config/inference-lan/lan-cert.pem" and the key at "/Users/teimurgasanov/.config/inference-lan/lan-key.pem" ✅
DNS:localhost, IP Address:10.120.1.165, IP Address:127.0.0.1
```

The second line is the subject of the new certificate, read with `X509Certificate`. Then `bun run phone sd-turbo:silu --timeout 2`:

```
device: Teimur’s iPhone, iOS 26.7.1, 00008140-0010650421BB001C
FAILED: cannot listen on port 8443: Failed to start server. Is port 8443 in use?. Stop the other server first.
```

Port 8443 belongs to a `python3 -m http.server 8443` that ran for 18 hours. It serves the old layout. It was not stopped, because it is the user's process. A direct `safaridriver` session for the iPhone, before the harness, gave:

```
Could not create a session: Some devices were found, but could not be used:\n- Teimur’s iPhone (00008140-0010650421BB001C): Remote Automation is turned off (turn it on via Settings > Safari > Advanced > Remote Automation)
```

Command: `bun run phone sd-turbo:silu --mac --timeout 1`. Device: Mac.

```
FAILED: Could not create a session: You must enable 'Allow remote automation' in the Developer section of Safari Settings to control Safari via WebDriver.
```

After each failed run, `pgrep -fl safaridriver` printed nothing, and nothing listened on port 8765. So the harness stops what it started.

The event path of the harness without WebDriver: a script started the server with `startServer` and printed each event with `eventText`, as `run.ts` does. Chrome opened `/sd-turbo/dev/?test=silu&run=harness-listen-2`. The first try printed nothing, because the site bundle was older than the `seq` field, and the server refused each event with 400. Nothing on the page showed it. The server now prints each refused event, and `bun run phone` builds the site first. After a new build:

```
   0.1 s  page loaded
   0.1 s  silu: started
   0.1 s  silu: SiLU: 100003 values, largest error 9.536743e-7
   0.1 s  metric silu: silu largest error = 9.5367431640625e-7
   0.1 s  silu: PASSED: largest error 9.536743e-7, bound 0.0001
   0.1 s  PASSED: largest error 9.536743e-7, bound 0.0001
```

Not measured on the iPhone. The harness reached the phone, but no page ran there yet.

Conclusion: the four parts are built, and each one ran on the Mac. The demo makes images with live steps, the tests page records every run in `runs/`, and the harness finds the iPhone and stops with a clear reason at each missing setting.

Next step: the user does three things. Stop the old Python server on port 8443. Turn on Remote Automation on the iPhone. Then run `bun run phone sd-turbo:golden-image`.

## 2026-11-19: The first harness run on the iPhone

The user turned on Remote Automation and stopped the old server on port 8443. Their first `bun run phone` printed the lines below. The reason after the colon was not in the message that the user sent.

```
device: Teimur’s iPhone, iOS 26.7.1, 00008140-0010650421BB001C
FAILED: Could not create a session: Some devices were found, but could not be used:
```

A direct `safaridriver` session a minute later opened (`"safari:deviceName":"Teimur’s iPhone","safari:platformVersion":"26.7.1","browserVersion":"26.6.2"`). The cause of the first failure is not known.

Command: `bun run phone sd-turbo:golden-image --timeout 15`, in the repository folder. Device: iPhone, driven by the harness over the cable. Events: `runs/20261119072352-sd-turbo-dev-test-golden-image-hi29.jsonl`.

```
   1.7 s  golden-image: prompt "a photo of a cat sitting on a wooden table": the same as the golden ids
   1.7 s  golden-image: seed 42 noise: largest difference from golden/starting_noise 2.384185791015625e-7
   1.7 s  golden-image: schedule: sigma 14.614646911621094, timestep 999; the same as client/schedule.ts
 323.7 s  golden-image: text_encoder: 372 tensors in 372 GPU buffers, 1361551360 bytes, largest buffer 202375168 bytes; from network in 321.98 s
text_encoder: ran in 0.37 s; measured peak 1364710096 bytes (1364.7 MB)
 551.0 s  golden-image: unet_q8: 968 tensors in 968 GPU buffers, 866172176 bytes, largest buffer 29491200 bytes; from network in 226.74 s
unet: ran in 2.54 s; measured peak 979476080 bytes (979.5 MB)
taesd: ran in 0.73 s; measured peak 201474352 bytes (201.5 MB)
 556.1 s  golden-image: total: 554.42 s
 556.1 s  golden-image: image bytes: 1073 of 1048576 differ from golden/unet_q8/taesd_image, by at most 1
PASSED: image bytes: 1073 of 1048576 differ from golden/unet_q8/taesd_image, by at most 1
```

Calculations:

- Download rate of the text encoder: 1361551360 / 1e6 / 321.98 = 4.23 MB/s. Of the UNet: 866172176 / 1e6 / 226.74 = 3.82 MB/s.
- Time in the three stages: 0.37 + 2.54 + 0.73 = 3.64 s. The downloads took 321.98 + 226.74 = 548.72 s of the 554.42 s total.

The weights came from the network, not from the OPFS cache that the user's own Safari tabs filled. So the automated Safari session has its own storage. Whether that storage keeps the weights for the next harness run is not measured.

The iPhone image differs from the PyTorch image in 1073 bytes, and the Mac image in 1064 bytes. Both are at most 1 apart, which passes.

After the run, `pgrep -fl safaridriver` printed nothing, and nothing listened on port 8443.

Conclusion: the harness ran a test on the iPhone with no tap on the phone, and the golden image passed there.

Next step: run `bun run phone sd-turbo:weights`. Its first line says "from cache" or "from network", which shows whether the harness keeps the weights between runs.

## 2026-11-19: infer, the dictionary redesign, and the rename

The user asked for an alternative, experimental design of the design system and the site, with no logo and the word "infer" set in type. They named typesafe.ai, pauladealvaro.com and glossaryoftime.com as designs they like, and asked for a landing with every available inference. Then they asked to rename the folder to `infer`, to fix `.gitignore`, to write a short README with facts only, and to push the repository to a new GitHub repo named `infer`.

Product facts, from three questions to the user: the landing lists only models that run today, the audience is engineers, and the site is named "infer" everywhere. They are in `apps/site/PRODUCT.md`.

Direction: the impeccable skill rolled a direction and showed five sketches on a decision page. The user chose "The Dictionary of Inferences". "infer" is a headword, each model is an entry that you can run, and each phone limit is a usage note. The contract is in `apps/site/.impeccable/surfaces/pages-index-html.md`, and the system is in `apps/site/DESIGN.md`.

Files added:

- `apps/site/PRODUCT.md`, `apps/site/DESIGN.md`, `apps/site/.impeccable/` (the decision sketches, the surface brief, `design.json`).
- `packages/ui/src/fonts.css`, `paper.css`, `components/running-head.ts`, `thumb-index.ts`, `show-through.ts`, `cite.ts`. The fonts Archivo and Source Serif 4 come from `@fontsource-variable` packages, and the site serves them from `/fonts/`.
- `packages/browser/src/entry.ts`: the shape of a dictionary entry. `models/sd-turbo/client/entry.ts`: the entry of SD-Turbo, with the measured times and their source run.
- `apps/site/src/shell/entries.ts`, `notes.ts`: the list of entries and the usage notes.

Files changed: the tokens, base and components of `packages/ui`, every page of `apps/site`, the benchmark view, and `CLAUDE.md`. `packages/ui/src/layout.css`, `components/topbar.ts` and `components/stat.ts` were deleted.

Design choices:

- Ultramarine `#1d2bd9` marks only what starts a run: the run buttons and the thumb tab of each entry. Everything at rest is black ink on `#fafaf7` paper. A failure is red.
- The landing prompt goes to the entry page after `#`, so the browser does not send it to the server.
- The entry page shows its parts at once. The GPU check only turns the run button on or off.
- Each number on a page has a mark that points to its source run.
- The reverse page is the real usage text, mirrored, at 0.028 opacity, in two grid columns on a phone and three on a wide screen.

Rename: the folder is now `/Users/teimurgasanov/Projects/infer`, the workspace scope is `@infer/`, and the root package is `infer`. Paths in older entries name the old folder.

`.gitignore` now also leaves out the test tensors (`models/*/engine/testdata/**/*.bin` and `*.safetensors`), `models/*/quant/quant_eval/`, `.env` files, `*.pem` and `*.key`. Before this change, the files that git would add were 213576 KB. After it, they were 8036 KB. The largest file was then `models/sd-turbo/benchmark/results/2026-11-18-girl-watermelon-grid.png`, at 1336 KB. A search for key and token patterns in those files found nothing.

Commands after the rename, in `/Users/teimurgasanov/Projects/infer`. Device: Mac.

```
50 packages installed [3.16s]
```

`bun run typecheck` printed "Exited with code 0" 7 times. `bun run build`:

```
@infer/sd-turbo build: built dist/baseline.js, dist/baseline.js.map
@infer/site build: built 4 pages, 13 files, 5 fonts
```

`cargo test --release --test silu --test tokenizer --test pipeline`, in `models/sd-turbo/engine/`. Device: Mac native.

```
test result: ok. 2 passed; 0 failed; 0 ignored; 0 measured; 0 filtered out; finished in 8.30s
test result: ok. 1 passed; 0 failed; 0 ignored; 0 measured; 0 filtered out; finished in 0.09s
test result: ok. 1 passed; 0 failed; 0 ignored; 0 measured; 0 filtered out; finished in 0.01s
```

The landing prompt in Mac Chrome, before the rename: "a red fox in fresh snow, wildlife photo" went to `/sd-turbo/#prompt=…`, and the run started by itself. Device: Mac Chrome.

```
{"steps":["done ","done 301 ms","done 1.88 s","done 475 ms"],"caption":"fig. 1 “a red fox in fresh snow, wildlife photo”, seed 42. 4.99 s on this device.","hint":"Done. Change the prompt or the seed for a new image.","scroll":2320,"inner":2320}
```

Review: a separate reviewer agent checked screenshots at 1440 px and 390 px against the contract. Round 1 found 8 material fixes, with the disposition "fix". Round 2 scored 6 of them resolved and 2 partial. It also found 2 regressions: the store button was blue, and the reverse page showed inside the empty figure. Round 3 left one partial item, the reverse page at 390 px. The layer was then rebuilt as grid columns. Measured in Mac Chrome in a 390 × 844 frame, the two columns were at x 46 to 195 and 219 to 368, each 750 px high. No reviewer saw this last change.

Failed captures: headless Chrome cannot be narrower than about 500 px, so the 390 px captures used a 390 px iframe. Headless Chrome also stopped the entry page at the OPFS or WebGPU check, so the entry page at 1440 px came from Mac Chrome. The headless captures misplaced the reverse-page columns. The measurement above replaced them.

Not measured on the iPhone.

Conclusion: the site and the design system are the dictionary world, the folder and the packages are named infer, and the repository is ready to push.

Push: `gh repo create infer --private --source . --remote origin --push` created https://github.com/teimurjan/infer (private) and pushed commit d2eae64 to `main`.

Next step: the user opens the site on the iPhone with `bun run serve:lan` and looks at the landing, the entry page and the tests page.

## 2026-11-19: The site can read the SD-Turbo weights from Hugging Face

Files: `apps/site/build.ts` (changed), `models/sd-turbo/client/urls.ts` (changed). The model log has a short entry with the same name.

Design choices:

- The weights of the demo are in the public Hugging Face repository `teimurjan/infer-sd-turbo`, at commit `ad104bd1d8a5dea36cdec628db65e0deb6cf13b0`. Vercel cannot hold them. The upload is in `models/sd-turbo/PROGRESS.md`.
- The base URL is a build setting, not a check of the page address. `SD_TURBO_WEIGHTS_URL=<url> bun run build` writes the URL into the bundle with the `define` option of `Bun.build`. Without the variable, the pages read `/models/sd-turbo/weights/` from the dev server, as before. The Mac and the iPhone harness do not change.
- `urls.ts` reads the name with `typeof`, because `typeof` does not throw for a name that does not exist.
- The deploy URL names the commit, not `main`. A later upload to the repository cannot change the files of a deployed site, so the engine and its weights stay a matching pair.
- Only `urls.weight` changes. `golden` and `testdata` stay on the dev server, because only the developer pages read them.

Checks of the repository. Command: `curl -s https://huggingface.co/api/models/teimurjan/infer-sd-turbo/tree/main`. Device: Mac native.

```
.gitattributes 1519
taesd.bin 9780736
taesd.json 13627
text_encoder.bin 1361551360
text_encoder.json 45302
tokenizer_merges.txt 524619
tokenizer_vocab.json 1059962
unet_q8.bin 866195840
unet_q8.json 119668
```

The sizes of the three `.bin` files are the same as in `models/sd-turbo/weights/` (`ls -l`): 9780736, 1361551360 and 866195840 bytes.

CORS and the redirect. Command: `curl -sIL -H "Origin: https://example.vercel.app" https://huggingface.co/teimurjan/infer-sd-turbo/resolve/main/taesd.bin`. The lines that matter:

```
HTTP/2 302 
access-control-allow-origin: https://example.vercel.app
HTTP/2 200 
access-control-expose-headers: *
content-length: 9780736
access-control-allow-origin: *
```

Both steps allow a page on another site, so the `fetch` and the `HEAD` of `weightSize` can read the file and its size. `cmp -n 16` of the first 16 bytes from a `Range: bytes=0-15` request and of the local `taesd.bin` printed `first-16-bytes-match`.

Builds. Command: `bun run typecheck` printed `Exited with code 0` for the four workspaces. In `apps/site/`, `bun build.ts` printed:

```
weights: from the dev server
built 4 pages, 13 files, 5 fonts
```

With `SD_TURBO_WEIGHTS_URL=https://huggingface.co/teimurjan/infer-sd-turbo/resolve/ad104bd1d8a5dea36cdec628db65e0deb6cf13b0 bun build.ts`:

```
weights: https://huggingface.co/teimurjan/infer-sd-turbo/resolve/ad104bd1d8a5dea36cdec628db65e0deb6cf13b0
built 4 pages, 13 files, 5 fonts
```

In that build, four `.js` files hold the URL, and no `.js` file holds `sd-turbo/weights`. One bundle has this code: `weight:(a)=>`https://huggingface.co/teimurjan/infer-sd-turbo/resolve/ad104bd1d8a5dea36cdec628db65e0deb6cf13b0/${a}``. I built `dist/` again without the variable after the check.

No page has loaded the weights from Hugging Face yet. Next step: the user opens the demo with the Hugging Face build in a browser. Then the deploy folder and the Vercel deploy.

Not measured on the iPhone.

## 2026-11-19: The site on Vercel, and the domain infer.teimurjan.dev

Files: `apps/site/deploy.ts` (new), `package.json` (the `deploy` script), `.gitignore` (`apps/site/deploy/` and `.vercel/`).

Design choices:

- `bun run deploy` does the whole deploy. It builds the WASM engine (`build:wasm`), builds the pages with `SD_TURBO_WEIGHTS_URL` set to the Hugging Face commit, and copies `dist/` and `engine_bg.wasm` into `apps/site/deploy/`. Then it builds `dist/` again without the variable and uploads the folder with `bunx vercel deploy --prod`.
- The folder has the same paths as the dev server, so `/models/sd-turbo/engine/pkg/engine_bg.wasm` does not change.
- The Vercel CLI uploads files that were built on the Mac, because the Vercel build machine has no Rust WASM toolchain and git does not have `engine/pkg/`.
- `--project infer --create-if-missing` keeps one project, because the folder and its `.vercel/` link are made again on each run.
- `--scope teimurjan`: the account has two teams, and `teimurjan.dev` is in `teimurjan`.

The first run, without `--scope`, failed. The CLI listed the teams `speechifyinc` and `teimurjan`, and the script printed:

```
failed with exit code 1: bunx vercel deploy /Users/teimurgasanov/Projects/infer/apps/site/deploy --prod --yes --project infer --create-if-missing
```

The second run, with `--scope teimurjan`. Command: `bun run deploy`. Device: Mac native.

```
  "message": "Deployment infer-baswh2n2j-teimurjan.vercel.app ready. Production URL: https://infer-five.vercel.app",
```

The domain. Command: `bunx vercel domains add infer.teimurjan.dev infer --scope teimurjan`.

```
  "message": "Domain infer.teimurjan.dev added to project infer.",
```

Command: `bunx vercel domains verify infer.teimurjan.dev --scope teimurjan`. The record that the DNS of `teimurjan.dev` needs. The DNS is at Namecheap (`dns1.registrar-servers.com.`).

```
        "type": "CNAME",
        "name": "infer",
        "value": "496d93b6a5b1e346.vercel-dns-016.com."
```

Checks of the production URL, with `curl -s -o /dev/null -w "$p %{http_code} %{content_type} %{size_download}\n"`:

```
/ 200 text/html; charset=utf-8 523
/sd-turbo/ 200 text/html; charset=utf-8 545
/models/sd-turbo/engine/pkg/engine_bg.wasm 200 application/wasm 1275237
```

The WASM file has the same size as the local `engine_bg.wasm` (1275237 bytes). The scripts of `/sd-turbo/` hold `infer-sd-turbo/resolve/ad104bd1d8a5dea36cdec628db65e0deb6cf13b0`. The deployment URL `infer-baswh2n2j-teimurjan.vercel.app` answers 302, because Vercel Authentication protects it. The production URL answers 200.

The developer pages `/sd-turbo/dev/` and `/sd-turbo/benchmark/` do not work on Vercel, because `golden/` and `engine/testdata/` are not deployed.

The CNAME record is not set yet, and no browser has made an image on the deployed site yet. Next step: the user adds the CNAME at Namecheap and opens the demo.

Not measured on the iPhone.

## 2026-11-19: The HTTPS certificate of infer.teimurjan.dev

No files changed. The user added the CNAME at Namecheap and ran `bunx vercel domains verify`, but the browser on the Mac still did not open https://infer.teimurjan.dev/.

The DNS answer was right on every server. Command: `dig +short infer.teimurjan.dev CNAME @<server>` for `dns1.registrar-servers.com`, `1.1.1.1`, `8.8.8.8`, `100.100.100.100` and `192.168.31.1`. Each one printed:

```
496d93b6a5b1e346.vercel-dns-016.com.
```

Two problems were left.

First, Vercel had no certificate for the name yet, so HTTPS failed and HTTP worked. Commands: `curl --resolve infer.teimurjan.dev:443:216.150.1.65 https://infer.teimurjan.dev/` and the same for port 80:

```
curl: (35) LibreSSL SSL_connect: SSL_ERROR_SYSCALL in connection to infer.teimurjan.dev:443
http: 200 ->
```

The fix: `bunx vercel certs issue infer.teimurjan.dev --scope teimurjan`.

```
> Success! Certificate entry for infer.teimurjan.dev created [8s]
https: 200 verify=0
```

`verify=0` means that curl accepted the certificate.

Second, the system resolver of the Mac still answers that the name does not exist, while `dig` finds it. `curl https://infer.teimurjan.dev/sd-turbo/` printed `Could not resolve host: infer.teimurjan.dev`. The likely reason is a cached "no such name" answer from a visit before the CNAME existed. The SOA of `teimurjan.dev` keeps such an answer for up to 3601 s (`... 604800 3601`). The fix is to flush the DNS cache of the Mac, or to wait one hour.

No browser has made an image on the deployed site yet. Not measured on the iPhone.

## 2026-11-20: The deploy reads the weights of the 8-bit text encoder

The full entry is "2026-11-20: Step 2 of the plan, part 2: the 8-bit text encoder in the engine, on the iPhone, and on Hugging Face" in `models/sd-turbo/PROGRESS.md`.

Files changed:

- `apps/site/deploy.ts`: `WEIGHTS_URL` reads the Hugging Face commit `eb09c74f3b310cc507a645857a8ebf7317bbdf21`, which has `text_encoder_q8`. The old commit `ad104bd1d8a5dea36cdec628db65e0deb6cf13b0` stays readable, so a site that was deployed before this change still works.

The deploy has not run. Not measured on the iPhone through the deployed site.

## 2026-11-24: The shared engine base, packages/engine-core

The user chose LFM3-Omni-2B as the next model (`models/lfm3-omni/PROGRESS.md`). Its engine needs the same GPU base as SD-Turbo. The user chose to move that base into a shared crate first, with no change in behavior.

Files moved with `git mv`, from `models/sd-turbo/engine/src/` to `packages/engine-core/src/`: `bytes.rs`, `checks.rs`, `error.rs`, `gpu.rs`, `dispatch.rs`, `submit.rs`, `max_error.rs`, and the folders `memory/`, `profile/`, `bench/`, `plan/` and `weights/`, with their shaders.

Files added:

- `packages/engine-core/Cargo.toml` and `src/lib.rs`: the crate `engine-core`, with the dependencies that the moved code needs.
- `packages/engine-core/src/weights/bits.rs`: `WeightBits`, moved out of `models/sd-turbo/engine/src/layers/packed/mod.rs`, because `weights/buffers.rs` reads it.
- `models/sd-turbo/engine/tests/weight_files.rs`: the test `stored_lengths_match_the_real_files`, moved out of `weights/index.rs`, because it reads the weight files of SD-Turbo. It now also checks `unet_q8` and `text_encoder_q8`.

Files changed:

- `models/sd-turbo/engine/Cargo.toml`: the dependency `engine-core`.
- `models/sd-turbo/engine/src/lib.rs`: `use engine_core::{bench, bytes, checks, dispatch, error, gpu, max_error, memory, plan, profile, submit, weights};` in place of the 12 `mod` lines. The modules keep their old names, so every `crate::gpu::Gpu` path of SD-Turbo stays the same.
- `models/sd-turbo/engine/src/layers/packed/mod.rs`: `pub use engine_core::weights::WeightBits;`.
- In the moved files, `pub(crate)` became `pub`, because another crate now uses them.
- `packages/engine-core/src/plan/graph.rs`: `tensors_of_op` is no longer test-only, because the plan test of SD-Turbo is in another crate now.
- `CLAUDE.md`: the layout names `packages/engine-core/`.

Design choices:

- Only code that has no SD-Turbo shape in it moved. The kernels, the stages and the plans stay in the model.
- The error type moved whole. Its variants are about GPU, sizes and weight files, and LFM3 needs them too.
- No Cargo workspace: each engine keeps its own folder and `target/`, and names the shared crate by path.

Commands and outputs. Device: Mac native.

`cargo build --release --all-targets` in `models/sd-turbo/engine`: no warnings. The first build failed with `no method named tensors_of_op found for struct Graph`, fixed as above.

`cargo test --release` in `packages/engine-core`: `test result: ok. 26 passed; 0 failed`. The first run failed in `stored_lengths_match_the_real_files` with `No such file or directory`, because the test looked for the weights next to the shared crate. It moved to SD-Turbo, as above.

`cargo test --release` in `models/sd-turbo/engine` (one line per test binary):

```
unittests result: ok. 21 passed;
tests/attention.rs ok. 1 passed; 0
tests/layers.rs ok. 1 passed; 0
tests/noise.rs ok. 1 passed; 0
tests/packed_layers.rs ok. 1 passed; 0
tests/pipeline.rs ok. 3 passed; 0
tests/silu.rs ok. 1 passed; 0
tests/stream_weights.rs ok. 2 passed; 0
tests/taesd.rs ok. 1 passed; 0
tests/text.rs ok. 1 passed; 0
tests/tokenizer.rs ok. 1 passed; 0
tests/unet.rs ok. 1 passed; 0
tests/unet_packed.rs ok. 1 passed; 0
tests/weight_files.rs ok. 1 passed; 0
```

Calculation: before the move, the unit tests of the engine were 48. Now 21 + 26 = 47 are unit tests, and 1 is in `tests/weight_files.rs`. 47 + 1 = 48.

`bun run build` and `bun run typecheck`: every workspace exited with code 0.

Device: Mac Chromium, the dev pages in Playwright Chromium:

```
golden-image: PASSED: image bytes: 1178 of 1048576 differ from golden/text_encoder_q8_unet_q8/taesd_image, by at most 1
make-20: image 2 of 20: 2.46 s; longest submit 116.3 ms; live 0 bytes; WASM memory 25886720 bytes; 1178 image bytes differ, by at most 1
make-20: image 20 of 20: 2.21 s; longest submit 30.1 ms; live 0 bytes; WASM memory 25886720 bytes; 1178 image bytes differ, by at most 1
[done] 20 images in 45.01 s true
```

The 1178 differing bytes are the same count as in Mac Chromium before the move ("2026-11-20: Step 2 of the plan, part 2" in `models/sd-turbo/PROGRESS.md`).

Failed: `bun run phone sd-turbo:golden-image --timeout 12` stopped with `FAILED: no iPhone is connected: plug it in with a cable, unlock it, and tap Trust`. Not measured on the iPhone.

Next step: the LFM3 engine in `models/lfm3-omni/engine/`, on top of `engine-core`.

## 2026-11-25: The layers and the golden reader move to packages

The LFM3 engine needs the linear kernel and the golden file reader of SD-Turbo. As in "The shared engine base, packages/engine-core", they moved with no change in behavior. The LFM3 part of this step is in `models/lfm3-omni/PROGRESS.md`, "2026-11-25: Layer 0 of the language model in the engine".

Files moved with `git mv`:

- `models/sd-turbo/engine/src/layers/` to `packages/engine-core/src/layers/`: the linear, 1x1 and 3x3 convolution layers, float and packed, with their shaders. They depend only on code that is in engine-core already.
- `models/sd-turbo/compare/` to `packages/compare/`.

Files changed:

- `packages/engine-core/src/lib.rs`: `pub mod layers;`. In the moved files, `pub(crate)` became `pub`, and `layers/packed/mod.rs` takes `WeightBits` from `crate::weights`.
- `models/sd-turbo/engine/src/lib.rs`: `layers` joins the `use engine_core::{...}` line, in place of `mod layers;`.
- `models/sd-turbo/engine/Cargo.toml`: `compare` comes from `../../../packages/compare`.
- `CLAUDE.md`: the layout names the layers in engine-core, and `packages/compare/`.

Commands and outputs. Device: Mac native. `cargo build --release --all-targets` in `models/sd-turbo/engine`: no errors and no warnings. Then `cargo test --release` in three crates:

```
sd-turbo passed 36 failed 0 binaries 15
test result: ok. 27 passed; 0 failed; 0 ignored; 0 measured; 0 filtered out; finished in 0.00s
test result: ok. 6 passed; 0 failed; 0 ignored; 0 measured; 0 filtered out; finished in 0.00s
```

The first line sums the `test result` lines of `models/sd-turbo/engine`. The second is `packages/engine-core`. The third is `packages/compare`.

Calculation: before this move, SD-Turbo had 37 tests and engine-core 26, 63 in total. Now 36 + 27 = 63. One unit test of `layers/` moved with it.

Not measured on the iPhone, and not run in a browser. This move changes no kernel and no page code.

## 2026-11-25: The golden reader reads int64 tensors

Files changed: `packages/compare/src/safetensors.rs`. `I64` tensors are read as f32 values. Token ids are below 2^24, so f32 holds them exactly. LFM3 saves its token ids as int64, and the test of its language model reads them. The full entry is "2026-11-25: The whole language model over the prompt" in `models/lfm3-omni/PROGRESS.md`. `cargo test --release` in `packages/compare`: 6 passed, 0 failed. SD-Turbo does not read int64 tensors, so it does not change.

## 2026-11-26: A writable uniform buffer in engine-core

Files changed: `packages/engine-core/src/gpu.rs`. `writable_uniform_buffer` makes a uniform buffer with `COPY_DST`, and `write_u32` writes u32 values into a buffer. The LFM3 engine writes the position of each new word into one such buffer before each run. The full entry is "2026-11-26: The word-by-word loop with the memory of earlier tokens" in `models/lfm3-omni/PROGRESS.md`. SD-Turbo does not use them, so it does not change. Not measured on the iPhone.

## 2026-11-26: Packed linear weights with one scale per group of values

Files changed: `packages/engine-core/src/layers/packed/linear.wgsl`, `layers/packed/mod.rs`, `layers/mod.rs`, `weights/buffers.rs`, `error.rs`, and `models/sd-turbo/engine/src/text/mod.rs`. The packed linear kernel reads one float16 scale per group of neighbor values of a row. The loader takes the group count from the shape of the `_scale` tensor, so the SD-Turbo files (one scale per row) load as before. The full entry, with the test outputs, is "2026-11-26: A packed linear kernel with one scale per 32 values" in `models/lfm3-omni/PROGRESS.md`. All SD-Turbo tests pass on the Mac, but their errors moved by rounding, for example `unet_output` from 9.775e-6 to 1.052e-5. Not measured on the iPhone: SD-Turbo runs this kernel, so `bun run phone sd-turbo:make-20` must run again.

## 2026-11-30: The harness opens the connection to a paired iPhone

Files changed: `packages/harness/src/device.ts`. After the update to iOS 27.2.1, `xcrun devicectl list devices` showed the iPhone as wired and paired, with the tunnel state "disconnected", and the harness stopped with `no iPhone is connected`. No Trust popup came, because the phone was already paired. `xcrun devicectl device info details --device <udid>` opened the connection, and the tunnel state became "connected". The connection closed again while the phone was idle. Now, when no iPhone has an open connection, the harness runs that command for a paired iPhone and lists the devices again.

`bun run typecheck`: exit code 0 for every workspace. Then `bun run phone sd-turbo:make-20 --timeout 25`, with the tunnel state "disconnected" before the run: the harness printed `device: Teimur’s iPhone, iOS 27.2.1, 00008140-0010650421BB001C`, so it found the phone. That run stopped at `Remote Automation is turned off`, a setting on the phone. After the user turned it on, the run passed (`models/sd-turbo/PROGRESS.md`, 2026-11-30).

## 2026-11-30: The packed linear kernel with scale groups is slower for SD-Turbo

On the same iPhone with iOS 27.2.1, "Make 20" took 250.42 s with the kernel of commit 3230a0b and 227.02 s with the kernel before it, after a rest. The hot images took 6.95 to 7.38 s against 5.46 to 6.18 s. The full entry is "2026-11-30: \"Make 20\" with the packed linear kernel before scale groups" in `models/sd-turbo/PROGRESS.md`. Next step: a separate kernel for scale groups, and the old kernel back for one scale per row.

## 2026-12-01: A separate packed linear kernel for scale groups

Files changed: `packages/engine-core/src/layers/packed/linear.wgsl` (back to commit 63ce127), `linear_grouped.wgsl` (new), `mod.rs`. One scale per row takes the old kernel, more scales per row take the new one. The SD-Turbo test numbers on the Mac are those before 3230a0b again. The full entry is "2026-12-01: The kernel with scale groups gets its own file" in `models/lfm3-omni/PROGRESS.md`. Not measured on the iPhone.

## 2026-12-01: The phone run makes the certificate by itself

The user asked for a check of the certificate when `bun run phone` starts. The run had stopped with `the certificate names 10.120.1.239, 127.0.0.1, but the Mac has 172.20.10.3, 192.168.64.1, 100.124.252.28: make a new certificate with: bun run cert`, the fourth such stop since 2026-11-24. The old check ran inside the server start, after the phone and the Safari capabilities, and only said what to run.

Files added:

- `packages/server/src/make-cert.ts`: `makeCert`, the mkcert call of `cert.ts`, as a function that returns an error instead of ending the process.
- `packages/harness/src/cert.ts`: `ensureCert`. It loads the certificate with `loadTls`. If the file is missing or names another address, it prints the reason, makes a new certificate with `makeCert`, and loads it again.

Files changed:

- `packages/server/src/cert.ts`: `bun run cert` calls `makeCert`.
- `packages/harness/src/main.ts`: `ensureCert` runs first for a phone run, before the phone and Safari. A run with `--mac` uses plain HTTP and skips it.

Design choice: make the certificate, not only report it. mkcert makes it on the Mac, and the phone trusts every certificate of the mkcert root, so nothing changes on the phone.

`bun run typecheck`: exit code 0 for every workspace.

`ensureCert` twice in a row, with `bun -e` in `packages/harness`, while the certificate named 10.120.1.239. Device: Mac.

```
certificate: the certificate names 10.120.1.239, 127.0.0.1, but the Mac has 172.20.10.3, 192.168.64.1, 100.124.252.28, 169.254.21.136. Making a new one.
certificate: made for 172.20.10.3
first check: ok
second check: ok
```

`bun run cert` still makes the certificate (exit code 0). Not run yet: a full `bun run phone` with a stale certificate.

## 2026-12-01: Shared weight loading in packages/browser

Files moved and added:

- `packages/browser/src/fetch.ts`: moved from `models/sd-turbo/client/fetch.ts`, unchanged.
- `packages/browser/src/weight-cache.ts`: the OPFS cache of `models/sd-turbo/client/cache.ts`, with the folder name as a parameter. SD-Turbo keeps the folder `weights`, so the files of earlier visits stay valid. LFM3 uses `lfm3-omni`.
- `packages/browser/src/weight-stream.ts`: `streamWeights`, the loader of `models/sd-turbo/client/weights.ts`, with the weight URL as a parameter and the type `WeightSink` for the weight calls of any engine.
- `packages/browser/src/safetensors.ts`: `readTensor`, the reader of `models/sd-turbo/client/golden.ts`, now also for I64 tensors (token ids), as float32 values that must be exact, as `packages/compare` reads them.
- `models/sd-turbo/client/cache.ts`, `weights.ts`, `golden.ts`: thin bindings of the shared code to the SD-Turbo folder and URLs. The other SD-Turbo modules import `@infer/browser/fetch`.

`bun run typecheck`: exit code 0 for every workspace. `bun run phone sd-turbo:golden-image --timeout 10` on the iPhone: `PASSED: image bytes: 1153 of 1048576 differ from golden/text_encoder_q8_unet_q8/taesd_image, by at most 1`, the same as before (`runs/20261201082250-sd-turbo-dev-test-golden-image-j0gm.jsonl`). Its weights came from the network. Correction, after the run of 2026-12-01 08:59 (`models/lfm3-omni/PROGRESS.md`): the first load came from the network in every harness run in `runs/` (7 of SD-Turbo, 2 of LFM3), also at an address that did not change. So the cause is not only the address. The likely cause is that each WebDriver session of Safari starts with empty storage. Not proved yet.

The certificate check of the harness ran in a full phone run for the first time: `certificate: the certificate names 172.20.10.3, 127.0.0.1, but the Mac has 192.168.31.188, ... Making a new one.`, then `certificate: made for 192.168.31.188`, and the run passed.

Found: the harness stops at the "done" event, so events that the page sent just before it can be lost. In `runs/20261201082141-lfm3-omni-dev-test-answer-w72g.jsonl`, events 11 to 13 of 17 are missing. Not fixed yet.

## 2026-12-01: The harness waits for late events

The user asked for the next step: the fix of the lost events (entry "Shared weight loading in packages/browser"). The page sends each event with `sendBeacon`, and beacons can arrive out of order. The harness stopped the server at the "done" event, so events that the page sent before "done" but that arrived after it were lost: events 11 to 13 of 17 in `runs/20261201082141-lfm3-omni-dev-test-answer-w72g.jsonl`.

Files added: `packages/harness/src/event-gaps.ts`, with `missingBefore`, the event numbers below a number that did not arrive.

Files changed: `packages/harness/src/run.ts`. `waitForDone` keeps the numbers (`seq`) of the events of the current page load, and clears them on a new "start". At "done", it finishes as soon as every earlier event arrived. After 5 s (`LATE_EVENTS_MS`), it finishes anyway and prints `events that did not arrive: ...`. `waitForDone` is exported, so a script can check it with the real server.

`bun run typecheck`: exit code 0. `missingBefore` with the event numbers of the lost run (0 to 10 and 14 to 16, "done" at 17): `[11,12,13]`.

A script (in the scratchpad, not in the repository) started the real server with `startServer({ lan: false })`, called `waitForDone`, and posted events to `/report`: "start" (0), a line (1), "done" (3), and line 2 one second later, or never. Device: Mac.

```
   0.0 s  page loaded
   0.0 s  first line
   0.0 s  PASSED: done before event 2
   0.0 s  late line
late-check-arrives: finished after 1.0 s, passed true
   0.0 s  page loaded
   0.0 s  first line
   0.0 s  PASSED: done before event 2
events that did not arrive: 2
late-check-never: finished after 5.0 s, passed true
```

Deliberate-bug check: `finish(done.outcome)` right at "done", as before the fix. Output: `late-check-arrives: finished after 0.0 s` without the line "late line". The bug was then removed.

The phone run after the fix: `bun run phone lfm3-omni:answer --timeout 20`, run by the user. Device: iPhone 16 Pro Max, iOS 27.2.1. Events: `runs/20261201091659-lfm3-omni-dev-test-answer-p0m9.jsonl`. `PASSED: same answer, largest score difference 3.91e-5, 205.3 ms per word`, prompt 3.09 s, longest submit 52.0 ms, all 18 events (0 to 17) in the file. "Done" arrived last in this run, so the phone run did not need the wait. The first try of this run stopped with `Could not create a session: Some devices were found, but could not be used:`, because the phone was locked.

## 2026-12-01: A packed matrix-vector kernel in engine-core

Files added: `packages/engine-core/src/layers/packed/matvec_grouped.wgsl` and `matvec.rs`. Files changed: `packages/engine-core/src/layers/packed/mod.rs`. A linear layer with 1 input row, 4-bit weights and one scale per 32 values runs on the new kernel. On the iPhone, an LFM3 word went from 205.2 ms to 50.3 ms. The full entry is "2026-12-01: A packed matrix-vector kernel for one row" in `models/lfm3-omni/PROGRESS.md`. SD-Turbo does not use the kernel, and its test numbers did not change.

## 2026-12-01: The bytes of the weights under a name prefix

Files changed: `packages/engine-core/src/weights/gpu_weights.rs`. `GpuWeights::bytes_of_prefix` adds the buffer sizes of the tensors whose name starts with a prefix. LFM3 uses it to put layers into submits by the bytes of weights they read. The full entry is "2026-12-01: The spoken question through the whole model" in `models/lfm3-omni/PROGRESS.md`.

## 2026-12-01: Tests can show an element

Files changed: `packages/browser/src/test-suite.ts`, `apps/site/src/dev/runner.ts` and `apps/site/src/shell/site.css`. `TestContext.show(element)` puts an element under the test on the developer page, for example an audio player. The next run of the test removes it. The Mac gets no copy. The SD-Turbo tests do not call it. The full entry is "2026-12-01: Random codebook orders and a player" in `models/lfm3-omni/PROGRESS.md`.

## 2026-12-01: A failed OPFS open turns the cache off

Files changed: `packages/browser/src/weight-cache.ts`. `openCache(name, onError)` catches a failed `navigator.storage.getDirectory()` or folder open, gives null, and passes the error to `onError`. In a Safari tab on the iPhone, OPFS failed with `UnknownError: The operation failed for an unknown transient reason (e.g. out of memory).`, and every LFM3 test failed before its first weight. Now the weights come from the network. SD-Turbo calls it without `onError`, so its pages also go on without the cache. The full entry is "2026-12-01: Random codebook orders and a player" in `models/lfm3-omni/PROGRESS.md`.

## 2026-12-01: The byte alphabet in engine-core

Files added: `packages/engine-core/src/byte_level.rs`. Files changed: `packages/engine-core/src/lib.rs` and `models/sd-turbo/engine/src/tokenizer/bpe.rs`. `byte_symbols()`, the byte alphabet of byte-level byte pair encoding, moved from the SD-Turbo tokenizer to engine-core, because the LFM3 tokenizer uses it too. Its test moved with it, and also checks the newline (266, "Ċ"). `cargo test --release --lib` in `models/sd-turbo/engine`: `19 passed`; in `packages/engine-core`: `28 passed`. Clippy of SD-Turbo shows no warning in the tokenizer. The full entry is "2026-12-01: The tokenizer and the chat template" in `models/lfm3-omni/PROGRESS.md`.

## 2026-12-02: The LFM3-Omni entry on the site

Step: LFM3-Omni gets a dictionary entry on the home page and an entry page, like SD-Turbo. The page speaks the text you type and plays the sound while it is made.

Files added:

- `models/lfm3-omni/client/entry.ts`: the entry, "n. text → speech", with 4 parts (tokenizer, language model 4-bit, token table 4-bit, speech out 8-bit). The measured times are from the iPhone harness run `runs/20261201162538-lfm3-omni-dev-test-random-speech-yxyw.jsonl`: prompt 1.12 s, speech frames for 2.56 s of sound 2.38 s, codec 0.13 s. The phone runs that the user opened by hand saved no event file, so they are not a source.
- `models/lfm3-omni/client/speak.ts`: `speak(engine, prompt, onChunk)`, one spoken answer with random orders and the codec in chunks of 4 frames. The tests and the page share it.
- `apps/site/pages/lfm3-omni/index.html` and `apps/site/src/lfm3-omni/demo/`: `main.ts`, `speak-panel.ts` (the text, 4 example sentences, the speak button), `run-panel.ts` (4 lines: tokenizer, weights, prompt, speech, the load band and the GPU meter), `sound-panel.ts` (fig. 1: the waveform on a wide plate, drawn as the chunks arrive, then "play again" and "save sound") and `explain.ts` (usage: sound in chunks, one tab, short GPU jobs). The weights stay on the GPU after the first answer. A text from the home page fills the box and waits for a tap, because Safari plays sound only after one.
- `packages/browser/src/weight-download.ts`: moved from `models/sd-turbo/client/download.ts`, with the weight address as an argument.

Files changed:

- `packages/browser/src/entry.ts`: an entry now names its OPFS folder (`cache`), its weight address (`weightUrl`) and whether it has a benchmark page. `packages/browser/src/fetch.ts`: `fetchSize(url)`.
- `apps/site/src/shell/model-panel.ts`: moved from `src/sd-turbo/demo/`, with the folder and address of its entry, so both entry pages use it. `apps/site/src/home/main.ts`: the sizes and the stored band of each entry come from its own folder and address; before, every entry used the SD-Turbo ones. `apps/site/src/shell/page.ts` and the home page link "bench" only for an entry that has one.
- `apps/site/src/shell/entries.ts`: `[lfm3Omni, sdTurbo]`, in alphabetical order. `apps/site/src/shell/site.css`: `.site-plate-wide`, a plate of 1024 x 200 for a waveform.
- `models/sd-turbo/client/`: `entry.ts` names its folder and address, `cache.ts` exports its folder name, and `weights.ts` lost `weightSize`, which nothing used after the move.
- `apps/site/PRODUCT.md`: LFM3-Omni is listed as available.

`bun run typecheck` and the site build: no errors (`built 6 pages`).

Device: Mac Chrome 158, on `bun run serve`. Checked by screenshots and the page text:

- Home page: two entries with their thumb tabs L and S. The LFM3 contents map: tokenizer 5.7 MB, language model 826 MB, token table 147 MB, speech out 181 MB, "stored on this device · runs at once", "on iPhone 16 Pro Max: 1.12 + 2.38 + 0.13 s" with its source mark.
- LFM3 page, first answer "The capital of France is Paris.": tokenizer 35 token ids; weights 3.06 s; prompt 1.05 s; speech 2.71 s, "2.72 s of sound, 72 ms per frame of 80, first sound after 1.51 s"; GPU 1.34 GB now, 1.41 GB peak. The waveform was drawn, and the caption read "2.72 s of sound, made in 3.79 s on this device".
- Second answer "Hello! This voice runs on the phone, in Safari.": "4.16 s of sound, made in 4.36 s", without a second load of the weights. The running head showed "entry" and "tests" only.
- SD-Turbo page: the contents map from its own folder (text encoder 342 MB not stored in this browser, UNet 866 MB and TAESD 10 MB stored), the rest as before.

The window did not shrink to 390 px, so the phone layout was not checked in Chrome. Not run on the iPhone.

## 2026-12-02: `serve:lan` checks the certificate first

Files changed: `packages/harness/src/cert.ts` moved to `packages/server/src/ensure-cert.ts`, and `packages/server/src/main.ts` calls it before the LAN server starts. `packages/harness/src/main.ts` imports it from the server package. Before, `bun run serve:lan` stopped with "make a new certificate with: bun run cert" when the Wi-Fi address had changed; `bun run phone` already made a new one.

`bun run serve:lan`, in the repository folder, after the Mac moved to another network:

```
certificate: the certificate names 192.168.31.188, 127.0.0.1, but the Mac has 10.120.1.81, 192.168.64.1, 100.124.252.28, 169.254.60.219. Making a new one.
certificate: made for 10.120.1.81
serving /Users/teimurgasanov/Projects/infer at https://10.120.1.81:8443/
```

`curl -sk https://10.120.1.81:8443/lfm3-omni/`: HTTP 200. `bun run typecheck`: no errors.

## 2026-12-02: LFM3-Omni on the live site

Step: the production site, https://infer.teimurjan.dev, gets the LFM3-Omni entry page. Vercel holds at most 100 MB per deployment, so the LFM3 weights and tokenizer files go to Hugging Face, as the SD-Turbo weights did.

Files changed:

- `models/lfm3-omni/python/upload_weights.py` (new): uploads the 9 files of the entry page in one commit to a public Hugging Face model repository, with `LICENSE` from the checkpoint and a `README.md` that lists the changed files. The LFM Open License v1.0 allows the copies under these two conditions (section 4 (a) and (b)).
- `models/lfm3-omni/client/urls.ts`: `LFM3_WEIGHTS_URL`, the address of the weight and tokenizer files in the deployed build, as `SD_TURBO_WEIGHTS_URL` for SD-Turbo.
- `apps/site/build.ts`: both address variables, and one log line per variable.
- `apps/site/deploy.ts`: builds both engines, copies both WASM files, and pins both Hugging Face commits.

`uv run python/upload_weights.py teimurjan/infer-lfm3-omni --dry-run`, in `models/lfm3-omni/`: `LICENSE and README.md, then 1160.3 MB in 9 files`. The user approved the public repository, then:

```
uploaded. base URL: https://huggingface.co/teimurjan/infer-lfm3-omni/resolve/7c90289f79b5c32f40707f4f4ef3325b59bef3c5
```

`curl -sIL` with an `Origin` header on each file of that commit: HTTP 200, the local sizes (for example `layers_q4.bin` 826319872 bytes, `tokenizer_merges.txt` 3478679 bytes) and an `Access-Control-Allow-Origin` header.

`bun run deploy`: `Deployment infer-8b8jp27tf-teimurjan.vercel.app ready. Production URL: https://infer.teimurjan.dev`.

`curl` on the live site: `/`, `/lfm3-omni/`, `/sd-turbo/` and `/lfm3-omni/dev/` HTTP 200; `/models/lfm3-omni/engine/pkg/lfm3_engine_bg.wasm` HTTP 200, 1596928 bytes, the size of the local build; the script of `/lfm3-omni/` holds `infer-lfm3-omni/resolve/7c90289f79b5c32f40707f4f4ef3325b59bef3c5`. Not opened on the iPhone yet.

