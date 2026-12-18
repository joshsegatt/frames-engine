"""Bring a ComfyUI release into Frames Engine.

    python tools/frames/sync.py v0.49.0

1. Fetches the tag from upstream ComfyUI (the `comfy` remote, added if missing).
2. Moves the `upstream` branch to that tag (fast-forward only: `upstream` never has our changes).
3. Merges it into `main`. A merge, not a rebase, so nobody who cloned the public repository has to rewrite history.
   On a conflict it stops and lists the files: fix them, keeping PATCHES.md true, and commit the merge.

Then: update the base release in PATCHES.md, NOTICE.md and README.md, run the equality test against that upstream release
(tools/frames/equality.py) and push; the CI runs the upstream tests and the launch check. Nothing is pushed by this script.
"""

import subprocess
import sys

UPSTREAM_URL = "https://github.com/Comfy-Org/ComfyUI.git"
# Packages Frames Engine leaves out of requirements.txt (see PATCHES.md). Upstream changes their versions in almost every release,
# so that conflict is solved here: upstream's file, without these lines. Any other conflict stops for a person to look at.
DROPPED_PACKAGES = ("comfyui-frontend-package", "comfyui-embedded-docs")


def requirements_without_dropped():
    git("checkout", "--theirs", "requirements.txt")
    with open("requirements.txt", encoding="utf-8", newline="") as f:
        lines = f.readlines()
    kept = [line for line in lines if not line.strip().lower().startswith(DROPPED_PACKAGES)]
    with open("requirements.txt", "w", encoding="utf-8", newline="") as f:
        f.writelines(kept)
    git("add", "requirements.txt")
    return len(lines) - len(kept)


def git(*args, check=True):
    result = subprocess.run(["git", *args], capture_output=True, text=True)
    if check and result.returncode != 0:
        sys.exit(f"git {' '.join(args)} failed:\n{result.stderr.strip()}")
    return result.stdout.strip()


def main():
    if len(sys.argv) != 2 or not sys.argv[1].startswith("v"):
        sys.exit(__doc__.split("\n\n")[1])
    tag = sys.argv[1]
    if git("status", "--porcelain"):
        sys.exit("There are uncommitted changes. Commit or stash them first.")
    if "comfy" not in git("remote").split():
        git("remote", "add", "comfy", UPSTREAM_URL)
    git("fetch", "--quiet", "comfy", "tag", tag, "--no-tags")
    base = git("rev-parse", "upstream")
    target = git("rev-parse", f"{tag}^{{commit}}")
    if subprocess.run(["git", "merge-base", "--is-ancestor", base, target]).returncode != 0:
        sys.exit(f"{tag} does not come after the current base: refusing to move `upstream` backwards or sideways.")
    git("branch", "-f", "upstream", target)
    print(f"upstream -> {tag} ({target[:9]})")
    git("checkout", "--quiet", "main")
    merge = subprocess.run(["git", "merge", "--no-ff", "--no-edit", "-m", f"Bring in ComfyUI {tag}", "upstream"], capture_output=True, text=True)
    if merge.returncode != 0:
        conflicts = git("diff", "--name-only", "--diff-filter=U").splitlines()
        if "requirements.txt" in conflicts:
            print(f"requirements.txt: upstream's file without {', '.join(DROPPED_PACKAGES)} ({requirements_without_dropped()} lines left out)")
            conflicts.remove("requirements.txt")
        if not conflicts:
            git("commit", "--no-edit")
            print(f"main now has ComfyUI {tag}. Next: update the base in PATCHES.md, NOTICE.md and README.md, run the equality test, push.")
            return
        print(f"Merge conflicts in {len(conflicts)} files (see PATCHES.md for why each change exists):")
        for path in conflicts:
            print(f"  {path}")
        sys.exit(1)
    print(f"main now has ComfyUI {tag}. Next: update the base in PATCHES.md, NOTICE.md and README.md, run the equality test, push.")


if __name__ == "__main__":
    main()
