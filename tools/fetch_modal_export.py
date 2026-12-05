"""Fetch only the OpenVINO export of a Studio training job from its Modal volume (when Studio's own download fails).

Studio downloads the whole artifact.zip (torch + OpenVINO + checkpoint, ~24 GiB for Pi0.5) into /tmp, which is a
RAM disk here and runs out. This unzips just exports/openvino on Modal (a small CPU job), then you download that:

    M="uvx --python 3.13 --from modal>=1.6.3,<2 modal"
    $M run --env main tools/fetch_modal_export.py --job 4dbd8e28-e570-4911-b4ee-462b6a988948 --mode list
    $M run --env main tools/fetch_modal_export.py --job 4dbd8e28-e570-4911-b4ee-462b6a988948 --mode extract
    $M volume get --env main physicalai-training-66a43b1d5e3b44448f1531334241768d \
        jobs/4dbd8e28-e570-4911-b4ee-462b6a988948/extracted ~/hackathon/models/pi05_pnp3_lora_bs32_e3/
"""

import modal

VOL = "physicalai-training-66a43b1d5e3b44448f1531334241768d"
vol = modal.Volume.from_name(VOL, environment_name="main")
app = modal.App("fetch-openvino-export")


@app.function(volumes={"/vol": vol}, timeout=3600)
def run(job: str, mode: str = "list", pattern: str = "exports/openvino"):
    import collections
    import zipfile

    z = zipfile.ZipFile(f"/vol/jobs/{job}/artifact.zip")
    if mode == "list":
        agg = collections.Counter()
        for i in z.infolist():
            agg["/".join(i.filename.split("/")[:3])] += i.file_size
        for k, v in sorted(agg.items(), key=lambda x: -x[1]):
            print(f"{v / 2**30:8.3f} GiB  {k}")
        return
    sel = [n for n in z.namelist() if any(p in n for p in pattern.split(","))]
    for n in sel:
        z.extract(n, f"/vol/jobs/{job}/extracted")
    vol.commit()
    print(f"extracted {len(sel)} files to jobs/{job}/extracted:")
    for n in sel:
        print("  ", n)


@app.local_entrypoint()
def main(job: str, mode: str = "list", pattern: str = "exports/openvino"):
    run.remote(job, mode, pattern)
