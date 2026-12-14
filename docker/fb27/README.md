# Aramina FB27 | local H5 replay

One image runs both frozen research models, SD7DB and W5N. Choose **one**
Linux image for the Docker host. Use AMD64 on Intel/AMD and ARM64 on Apple
Silicon or Linux ARM. Both use the same separate, restricted runtime ZIP.

## Start from a delivery folder

1. Extract `fb27-runtime-private.zip` in a private folder. Keep the
   `runtime/` subdirectory next to `compose.yaml`. Copy the matching image
   tar into this folder. Verify the SHA-256 checksums against the sender's
   list before loading the files. Do not mix in the December 3 Compose file.
2. Run one of the following from the folder containing `compose.yaml`:

**Intel / AMD (Linux or macOS shell)**

```sh
docker load -i aramina-fb27-h5-linux-amd64.tar
FB27_ARCH=amd64 docker compose up -d
```

**Apple Silicon / ARM64 (Linux or macOS shell)**

```sh
docker load -i aramina-fb27-h5-linux-arm64.tar
FB27_ARCH=arm64 docker compose up -d
```

**Windows PowerShell (Intel / AMD, Docker Desktop in Linux container mode)**

```powershell
docker load -i aramina-fb27-h5-linux-amd64.tar
$env:FB27_ARCH = "amd64"
docker compose up -d
```

3. Open http://127.0.0.1:8087/health after startup. Expect `ready`, both
   model names and `research_only: true`. The form is at
   http://127.0.0.1:8087/docs. Optional smoke test: `python smoke.py`
   (Python 3, standard library only). If port 8087 is busy, stop the other
   instance first. To stop this service: `FB27_ARCH=amd64 docker compose down`
   (substitute arm64 as needed; in PowerShell keep the variable set and use
   `docker compose down`).

## One reviewed exam

Use only trusted H5 files on an authorized workstation. No authentication is
provided; keep the API on loopback. Do not upload H5 files to a web service.
Do not publish the runtime. It contains the two trained estimators, numeric
NORMAL reference vectors and W5N center. These are mounted read-only and
checked by SHA-256 at startup. No H5, patient roster or training data is
required in the image. A missing or mismatched runtime prevents startup.

POST multipart fields `input_h5` (v0.3 H5, at most 512 MiB) and
`request_json` (a JSON string). Example `exam.json` with placeholders:

```json
{
  "patient_id": "recorded-patient-id",
  "biopsy_side": "LEFT",
  "scan_ids": ["reviewed-set-1", "reviewed-set-2", "reviewed-set-3", "reviewed-set-4"]
}
```

```sh
curl -fsS http://127.0.0.1:8087/predict -F input_h5=@exam.h5 -F 'request_json=<exam.json'
```

Supply 4 to 24 unique Sample Main set UIDs in order, at least two per
breast, with recorded thicknesses, GFRM frames, PONI and linked AgBH
calibration sessions. The biopsy side must be verified. No automatic
eligibility selection, SNR screening, side inference, thickness override,
label assignment or retraining occurs.

The response contains the scan counts, 12 features, and per-model
`positive_score`, `threshold` and `decision` (score >= cutoff).
The BPM104 training endpoint was cancer, precancer or atypical versus
biopsy-benign. The scores are not calibrated cancer probabilities.
This is retrospective research only, not for autonomous diagnosis.
Clinical interpretation requires radiologist review.

## Build from Git instead of loading the tar

Run from the root of the FB-Aramina checkout. The Dockerfile copies the
checked-out XRD source directly and uses the prior H5 replay environment
(Python 3.12.12, pyFAI 2026.2.1, scikit-learn 1.8.0). It does not install
the Python 3.13 development package or change its requirements. Use a clean
checkout. Runtime files belong outside the repository.

```sh
arch=amd64
docker build --platform linux/$arch --build-arg REVISION="$(git rev-parse HEAD)" \
  -t aramina-fb27-h5:research-20261214-$arch -f docker/fb27/Dockerfile .
```

Use `arch=arm64` for ARM. Run the resulting image with the same private
runtime and Compose file as above. The feature definitions and frozen
replay contract are in the [FB27 guide](https://github.com/Eos-Dx/XRD-preprocessing/blob/FB-Aramina/src/xrd_preprocessing/docs/12_fb27_handoff.md).
