# Usage

For detailed command-line arguments, run:

```bash
./bin/sd-cli -h
```

Logging defaults to `info`. Use `--log-level <level>` to select `debug`, `verbose`,
`info`, `warn`, or `error` (from most to least detailed). Each level includes
messages at that level and all less detailed levels. `-v` and `--verbose` are
equivalent to `--log-level verbose`. If repeated, the last logging option wins.

`--flash-attn on|off|auto` defaults to `auto`, selecting flash attention for each
compute backend during context creation. See [Backend selection](../../docs/backend.md#flash-attention---flash-attn-onoffauto)
for probing behavior.
Use module assignments such as `--flash-attn auto,te=off,vae=on` to override
individual modules.

`--conv-direct on|off|auto` also defaults to `auto`, enabling direct convolution
on backends with implicit GEMM implementations. Use `--conv-direct auto,vae=off`
for module overrides; supported modules are `diffusion`, `vae`, and `controlnet`.
See [Direct convolution](../../docs/backend.md#direct-convolution---conv-direct-onoffauto).

For direct image repair or automatic post-generation YOLOv8 detection followed by cropped inpainting, see
[ADetailer](../../docs/adetailer.md).

Use repeatable `--image-preprocess` rules to select resizing, cropping, padding,
and resampling separately for each image input. Add `canny=true` to any input
rule for edge detection. See
[Image preprocessing](../../docs/image_preprocessing.md) for input selectors,
input defaults, downstream model processing, mask alignment, and examples.

Metadata mode inspects PNG, JPEG, WebP (including animated WebP), AVI, WebM, and Matroska
container metadata without loading any model. Use `--image` for both images and videos:

```bash
./bin/sd-cli -M metadata --image ./output.png
./bin/sd-cli -M metadata --image ./output.jpg --metadata-format json
./bin/sd-cli -M metadata --image ./output.webm
./bin/sd-cli -M metadata --image ./output.avi --metadata-format json
./bin/sd-cli -M metadata --image ./output.png --metadata-raw
./bin/sd-cli -M metadata --image ./output.png --metadata-all
```

For completely black or white images or videos, NaNs, and the `--linear-scale` /
`--attn-scale` workaround, see [Troubleshooting](../../docs/troubleshooting.md).

Generation outputs embed the core [generation record](../../docs/generation_metadata.md).
Images retain the native JSON and an additional WebUI-compatible infotext.
`--disable-image-metadata` omits both from files.

## Automatic DGL model downloads

Pass `--autodl on` to fetch missing files declared with a SHA-256 digest in
[`# model-source:` comments](../../docs/dgl.md#model-sources) before execution.
Existing regular files are reused, and `--check` stays offline. HTTPS downloads
require [OpenSSL support](../../docs/build.md#openssl-support).

Run the SD 1.5 example from the repository root. It downloads to
`models/checkpoints/` and saves the result under `output/`.

```powershell
New-Item -ItemType Directory -Force output | Out-Null
.\build\bin\Release\sd-cli.exe -M dgl --script .\dgl-templates\sd\sd1-5-txt2img.dgl --autodl on
```

```sh
mkdir -p output
./build/bin/sd-cli -M dgl --script dgl-templates/sd/sd1-5-txt2img.dgl --autodl on
```

Downloads can write under the working directory by default. Repeat
`--allow-download-dir` to authorize additional directories, including the
target of a linked model directory outside the working directory. Hugging Face
download hosts are allowed by default. Repeat `--allow-download-host` to
authorize exact hostnames for trusted mirrors and their redirects.

For private or gated Hugging Face models, set `HF_TOKEN` in the CLI process
environment to a [Hugging Face access token](https://huggingface.co/docs/hub/en/security-tokens)
with read access to the repository. Use a `https://huggingface.co/` download URL.
The token is sent to that HTTPS origin only.

Files download one at a time, and `--download-threads N` sets the number of
connections for each file. A dropped connection resumes
from the saved bytes. After two consecutive retries that save no new data, the
download fails. Rerun the command to resume an interrupted download when the
remote server supports byte ranges. Partial
downloads are kept in a `.dgl-download-cache` directory next to the target,
which is removed once it no longer holds any partial download. Set
`HTTPS_PROXY` to an HTTP proxy URL such as `http://localhost:8080`, and use
`NO_PROXY` for direct connections. Both variables accept lowercase spellings.
Use `SSL_CERT_FILE` to specify a custom CA bundle.
