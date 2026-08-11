# Running Branch A in Docker

Branch A now ships as **one self-contained image**. The code is baked in, so the
second PC does not need this folder — it needs the image, a `.env`, and two
small scripts.

Artifacts are the exception and are deliberately *not* in the image. They are
written to a bind-mounted host folder, so everything a run produces appears in a
normal folder you can open in File Explorer, and survives the container exiting.

---

**Windows / PowerShell** uses `run_docker.ps1`; **WSL, Linux and Git Bash** use
`run_docker.sh`. Same stages, same results — only the flag style differs
(`-Table AXISBANK` versus `--table AXISBANK`).

---

## The one command that matters

```powershell
.\run_docker.ps1 preflight -Table AXISBANK -Timeframe 15m
```

```bash
./run_docker.sh preflight --table AXISBANK --timeframe 15m
```

This is the wiring test. It checks, and reports on, every boundary that breaks
when Branch A moves machines:

| It checks | Because the failure is otherwise silent |
|---|---|
| App modules import | A path problem looks like a missing feature, not a missing mount |
| GPU visible **and a kernel actually runs** | TF registers 0 GPUs and trains on CPU for hours, looking merely slow |
| MySQL DNS → TCP → login → tables | "Connection failed" is useless; it prints what it *tried* |
| Artifacts folder is a **host** mount, not the container's own layer | `--rm` deletes container-internal output; the run looks successful and leaves nothing |
| Write, then read back, a real file | A buffered write passes a naive check |
| Small-write throughput | Decides whether a build takes 2 hours or 6 |
| MySQL → bars → the builder's own feature functions | Proves the exact training code path works here |

Nothing aborts on the first failure — you get the whole picture in one run.
Exit code is 0 only if there are no failures.

Afterwards, open this on the host to confirm output escaped the container:

```
artifacts/preflight/WROTE_FROM_CONTAINER.txt
artifacts/preflight/preflight-report.json
```

---

## First time, on this PC

**Windows / PowerShell:**

```powershell
cd "D:\Coding\Stock Predictor\Stock_Prediction_v1.2.0\branch-a"

Copy-Item .env.example .env
notepad .env               # set BRANCH_A_MYSQL_HOST / _DATABASE / _USER / _PASSWORD

# A plain Windows path. Do NOT point this at branch-a\artifacts if that is a
# symlink made from WSL -- see Troubleshooting.
mkdir D:\branch-a-artifacts
$env:ARTIFACTS_DIR = "D:\branch-a-artifacts"

.\run_docker.ps1 preflight -Table AXISBANK -Timeframe 15m
```

The image builds automatically on the first run — roughly 10 minutes, mostly the
TensorFlow base and the CUDA wheels.

**WSL / Linux:**

```bash
cd branch-a
cp .env.example .env
chmod +x run_docker.sh ship_image.sh
./run_docker.sh preflight --table AXISBANK --timeframe 15m
```

If MySQL is on this same PC:

- **Docker Desktop (Windows/Mac):** `BRANCH_A_MYSQL_HOST=host.docker.internal`
- **Native Linux Docker:** `BRANCH_A_MYSQL_HOST=127.0.0.1` — `run_docker.sh`
  adds `--network host` automatically on real Linux

Preflight prints the exact alternative if it cannot connect.

---

## Moving to the second PC

**On this PC:**

```bash
./ship_image.sh save
# -> branch-a-latest.tar.gz  (several GB)
```

Copy to the other machine, by USB or `scp`:

- `branch-a-latest.tar.gz`
- `run_docker.sh`
- `ship_image.sh`
- `.env.example`
- `DOCKER.md`

**On the second PC** (needs Docker + the NVIDIA Container Toolkit):

```bash
./ship_image.sh load branch-a-latest.tar.gz
./ship_image.sh verify                     # is the image itself sound?

cp .env.example .env
# edit .env for THIS machine's MySQL address

./run_docker.sh preflight --table AXISBANK --timeframe 15m
```

`verify` and `preflight` answer two different questions on purpose. `verify`
asks *is the image intact* — no GPU, no database needed. `preflight` asks *is
this machine wired up*. When something is wrong, knowing which of the two failed
is most of the diagnosis.

### If you'd rather use a registry

```bash
./ship_image.sh push gauri/branch-a:1.0     # here
./ship_image.sh pull gauri/branch-a:1.0     # there
```

Faster for repeat updates, but needs a Docker Hub account.

---

## Everyday commands

```bash
./run_docker.sh preflight                                  # check wiring
./run_docker.sh build --tables AXISBANK --timeframes 15m --experiment phase1
./run_docker.sh diag  --timeframes 15m --experiment phase1
./run_docker.sh train --timeframe 15m --experiment phase1 --epochs 20
./run_docker.sh test                                       # unit tests
./run_docker.sh shell                                      # poke around inside
```

Two flags, both placed *before* the command:

```bash
./run_docker.sh --dev train ...    # bind-mount ./app so host edits apply
                                   # without rebuilding. Local only.
./run_docker.sh --cpu preflight    # skip --gpus all, for a machine with no
                                   # NVIDIA GPU. Never for a real training run.
```

---

## Where output goes

Everything lands in `branch-a/artifacts/` on the host:

```
artifacts/
  preflight/
    WROTE_FROM_CONTAINER.txt        proof the mount works
    preflight-report.json           full machine-readable report
    sample-AXISBANK-15m.npz         one real feature window
  <experiment>/
    tfrecords/                      built datasets
    models/                         trained models and *-report.json
```

To put artifacts somewhere else — strongly worth it under WSL, where a Windows
folder is slow for the many small writes a build makes:

```bash
ARTIFACTS_DIR=/home/you/branch-a-artifacts ./run_docker.sh build ...
```

or set `ARTIFACTS_DIR` in `.env`. Preflight measures the write speed and warns
you if the folder you chose is slow.

---

## Troubleshooting

**`docker: could not select device driver "" with capabilities: [[gpu]]`**
The NVIDIA Container Toolkit is not installed on the host. Confirm with:

```bash
docker run --rm --gpus all nvidia/cuda:12.4.0-base-ubuntu22.04 nvidia-smi
```

On Windows this needs Docker Desktop on the WSL2 backend and a current NVIDIA
driver installed **on Windows**, not inside WSL.

**`CreateFile ...\artifacts: The file cannot be accessed by the system`**
`branch-a\artifacts` is a symlink created from WSL. Windows stores those as a
reparse point it cannot interpret — `Get-Item` shows an empty `LinkType` and
`Target` — and Docker Desktop, which runs on the Windows side, cannot follow it.
`run_phase1.sh` suggests making that symlink for build speed, so this is a trap
the project sets for itself. Point `ARTIFACTS_DIR` at a real folder instead:

```powershell
mkdir D:\branch-a-artifacts
$env:ARTIFACTS_DIR = "D:\branch-a-artifacts"
```

Whatever the symlink pointed at still exists inside WSL. Find it with
`wsl readlink "/mnt/d/.../branch-a/artifacts"` — and remember that folder lives
in your WSL home, so copying the project folder to another PC will not bring it.

**TensorFlow sees 0 GPUs even though `nvidia-smi` works in the container**
A cuDNN major-version mismatch — the symptom is
`CUDNN_STATUS_INTERNAL_ERROR` then `Cannot dlopen some GPU libraries`, after
which everything runs on CPU without erroring. The Dockerfile now installs the
CUDA pip wheels and puts them ahead of the system copy on the loader path, and
asserts the cuDNN version at build time so a bad image cannot reach a training
run. If this reappears after a base-image bump, that assertion is where it will
surface.

**Preflight says the artifacts mount is `overlay`**
The `-v` mount is missing, so output is going into the container's own
filesystem and will be destroyed on exit. Use `run_docker.sh` rather than a bare
`docker run`, or add `-v /host/path:/branch-a/artifacts` yourself.

**MySQL times out but the host can reach it**
`localhost` inside a container means the container. Preflight prints the
container's gateway address and the right value for your platform.

**Trained models are missing on the second PC**
Correct — models are artifacts, not image contents. Either copy the
`artifacts/<experiment>/models/` folder across, or retrain there. Baking a model
into the image would make the image change every time you train, which is the
wrong unit of versioning.
