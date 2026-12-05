"""STAGE 32 (second-round review, comment 3): instance-id collision check of the PanNuke conversion over ALL
images of the three folds. For each image: raw ids occurring in more than one of the five class channels,
pixels labelled in more than one channel, and the maximum raw id (must be < 100000 for the offset
id' = id + (c + 1) * 100000, c = 0..4, to be collision-free). Writes results_v2/stage31/N_pannuke/collision_check.json."""
import gc, json, os, shutil, zipfile
import numpy as np
ROOT = os.path.join(os.path.dirname(__file__), ".."); D = os.path.join(ROOT, "data", "PanNuke")
res = {}
for k in (1, 2, 3):
    tmp = os.path.join(D, f"tmp_check_{k}"); os.makedirs(tmp, exist_ok=True)
    z = zipfile.ZipFile(os.path.join(D, f"fold_{k}.zip"))
    p = z.extract([n for n in z.namelist() if n.endswith("masks.npy")][0], tmp)
    m = np.load(p, mmap_mode="r")
    n_img = m.shape[0]; shared_ids = 0; imgs_shared = 0; over_px = 0; fg_px = 0; max_id = 0; n_inst = 0
    for i in range(n_img):
        a = np.asarray(m[i][..., :5]).astype(np.int64)
        c = (a > 0).sum(-1); over_px += int((c > 1).sum()); fg_px += int((c > 0).sum())
        ids = [set(np.unique(a[..., ch]).tolist()) - {0} for ch in range(5)]
        s = sum(len(ids[x] & ids[y]) for x in range(5) for y in range(x + 1, 5)); shared_ids += s; imgs_shared += s > 0
        max_id = max(max_id, int(a.max())); n_inst += sum(len(x) for x in ids)
    res[f"fold_{k}"] = {"n_images": int(n_img), "n_instances": n_inst, "raw_ids_shared_across_channels": shared_ids,
                        "images_with_shared_ids": int(imgs_shared), "pixels_in_two_or_more_channels": over_px,
                        "foreground_pixels": fg_px, "max_raw_id": max_id}
    print(k, res[f"fold_{k}"]); del m; gc.collect(); shutil.rmtree(tmp, ignore_errors=True)
json.dump(res, open(os.path.join(ROOT, "results_v2", "stage31", "N_pannuke", "collision_check.json"), "w"), indent=2)
