# /// script
# requires-python = ">=3.10,<3.14"
# dependencies = ["huggingface_hub>=2.4,<3"]
# ///
# The block above tells `uv run` which Python and which packages this script needs.
# Uploads the files of the LFM3-Omni entry page to a Hugging Face model repository, so the deployed site can fetch them.
# Vercel cannot serve them: one deployment holds at most 100 MB on Hobby, and the weights are about 1.15 GB.
# The LFM Open License v1.0 lets anyone share the weights and changed copies of them if the copy carries the license and
# says which files were changed, so the repository also gets LICENSE (from the checkpoint) and a README.md that says so.
# Usage: uv run python/upload_weights.py <user>/<repo> [--dry-run]
# Log in once before the first upload with `hf auth login`, or set HF_TOKEN.

# argparse reads the command line. os sets the upload settings. Path builds the file paths.
import argparse
import os
from pathlib import Path

# The upload settings of hf_xet that SD-Turbo needed on a slow connection (models/sd-turbo/python/upload_weights.py):
# a long timeout per piece, and one piece at a time. hf_xet reads them when it starts, so they come before the import.
os.environ.setdefault("HF_XET_CLIENT_READ_TIMEOUT", "1800s")
os.environ.setdefault("HF_XET_FIXED_UPLOAD_CONCURRENCY", "1")

# HfApi creates the repository and makes the commit. hf_hub_download finds the license of the checkpoint in the cache.
from huggingface_hub import CommitOperationAdd, HfApi, hf_hub_download

# The checkpoint and its commit, the same as in dump_text_golden.py.
MODEL_ID = "LiquidAI/LFM3-Omni-2B"
REVISION = "c01718a568e53ae936e6b5e1ff5ab2de7d7f388b"
# The folder of the weight files, next to the python/ folder.
WEIGHTS = Path(__file__).parent.parent / "weights"

# The files that the entry page fetches, from client/weights.ts and client/engine.ts. Each weight is a .bin file with
# the tensors and a .json file that is its index.
PAGE_FILES = [
    "layers_q4.bin",
    "layers_q4.json",
    "embed_q4.bin",
    "embed_q4.json",
    "speech_out_q8.bin",
    "speech_out_q8.json",
    "tokenizer_vocab.json",
    "tokenizer_merges.txt",
    "tokenizer_added.json",
]

# The notice of the changes, which the license asks for.
README = f"""---
license: other
license_name: lfm1.0
license_link: LICENSE
base_model: {MODEL_ID}
---

# infer-lfm3-omni

The files of the lfm3-omni entry of infer, which runs {MODEL_ID} in Safari on the iPhone with WebGPU.

They are changed copies of {MODEL_ID} at commit {REVISION}, under the LFM Open License v1.0 (LICENSE). What changed:

- `layers_q4`: the 24 layers of the language model, every 2-D weight rounded to 4 bits with one float16 scale per 32 values, in the flat file format of infer.
- `embed_q4`: the token table, rounded the same way.
- `speech_out_q8`: the depth decoder, the codebook embedding and the decoder half of the codec, the matrices and tables rounded to 8 bits with one float16 scale per 32 values; `decoder.lin` gets 2 rows of zeros.
- `tokenizer_*`: the vocabulary, the merges and the added tokens of tokenizer.json, in three files.
"""


def read_arguments() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Upload the files of the LFM3-Omni entry page to a Hugging Face model repository.")
    # The repository, for example "teimurjan/infer-lfm3-omni". The script creates it if it does not exist.
    parser.add_argument("repo", help="the repository id, <user>/<repo>")
    # --dry-run lists the files and their sizes, and uploads nothing.
    parser.add_argument("--dry-run", action="store_true", help="list the files and upload nothing")
    return parser.parse_args()


def main() -> None:
    arguments = read_arguments()
    # A missing file stops the script before the upload, so the repository never holds half a model.
    missing = [name for name in PAGE_FILES if not (WEIGHTS / name).is_file()]
    if missing:
        raise SystemExit(f"missing in {WEIGHTS}: {', '.join(missing)}")
    license_file = Path(hf_hub_download(MODEL_ID, "LICENSE", revision=REVISION))
    for name in PAGE_FILES:
        print(f"{name}: {(WEIGHTS / name).stat().st_size / 1e6:.1f} MB")
    total = sum((WEIGHTS / name).stat().st_size for name in PAGE_FILES)
    print(f"LICENSE and README.md, then {total / 1e6:.1f} MB in {len(PAGE_FILES)} files")
    if arguments.dry_run:
        return
    api = HfApi()
    # The repository is public, because a browser fetches the files without a token. exist_ok: a second run reuses it.
    api.create_repo(arguments.repo, repo_type="model", private=False, exist_ok=True)
    # One commit with every file, so the repository never holds half a model, and the deploy pins one commit.
    operations = [CommitOperationAdd(path_in_repo=name, path_or_fileobj=str(WEIGHTS / name)) for name in PAGE_FILES]
    operations += [CommitOperationAdd(path_in_repo="LICENSE", path_or_fileobj=str(license_file)), CommitOperationAdd(path_in_repo="README.md", path_or_fileobj=README.encode())]
    commit = api.create_commit(repo_id=arguments.repo, repo_type="model", operations=operations, commit_message="Upload the LFM3-Omni entry files")
    # The base URL that apps/site/deploy.ts pins, with the commit, not "main".
    print(f"uploaded. base URL: https://huggingface.co/{arguments.repo}/resolve/{commit.oid}")


if __name__ == "__main__":
    main()
