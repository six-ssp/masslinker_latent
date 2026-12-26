import numpy as np
import pytest
import torch

from masslinker_latent.schema import fingerprint, save_json


@pytest.fixture(autouse=True)
def small_cpu_threads():
    torch.set_num_threads(2)


def tiny_schema():
    groups = [{"window":[str(i),str(i+.1)], "rows":[i], "compounds":[f"C{i:05}"]} for i in range(8)]
    rows = [{"pathway":f"p{i//2}", "compound":f"C{i:05}", "group":i} for i in range(8)]
    # Repeated signal appears in a second pathway, matching production semantics.
    rows.append({"pathway":"p1", "compound":"C00000", "group":0})
    groups[0]["rows"].append(8)
    s = {"version":1, "n_components":20, "feature_layout":"weights[20],centers[20],sigmas[20]",
         "rows":rows, "groups":groups, "pathways":[f"p{i}" for i in range(4)],
         "pathway_groups":[[0,1],[0,2,3],[4,5],[6,7]]}
    s["schema_id"] = fingerprint(s)
    return s


@pytest.fixture
def schema():
    return tiny_schema()


def synthetic_data(root, schema, n=24):
    (root/"cache").mkdir(parents=True)
    rng = np.random.default_rng(4)
    records = []
    for i in range(n):
        label = i % 2
        x = np.empty((len(schema["groups"]), 60), dtype=np.float32)
        x[:,:20] = rng.normal(2+label*3,.1,(len(x),20))
        x[:,20:40] = np.linspace(10,1700,20)
        x[:,40:] = 20
        np.savez(root/f"cache/{i}.npz", x=x, valid=np.ones(len(x),bool))
        records.append({"sample_id":f"r{i}","study_id":"synthetic", "subject_id":f"s{i}",
                        "polarity":"positive", "encoded_path":f"synthetic/{i}.xlsx", "label":str(label),
                        "split":"train" if i < n-8 else "val" if i < n-4 else "test", "cache":f"cache/{i}.npz"})
    info={"version":1,"schema":schema,"records":records}
    info["dataset_id"]=fingerprint(info)
    save_json(root/"dataset.json",info)
    return info

