"""Chi doc: kiem tra F5 (TCVA_full) co du trong so va du doan. Khong sua file nao."""
import hashlib, json, sys
from pathlib import Path
import torch

OUT = Path(sys.argv[1] if len(sys.argv) > 1 else "output/VN_SCL_TCVA_balanced")
SEEDS = sys.argv[2:] or ["0", "1", "2"]
ASPECTS = ["Location", "Food", "Room", "Facilities", "Service", "Public_area"]
LABELS = {"None": 0, "Negative": 1, "Neutral": 2, "Positive": 3}
read = lambda p: json.loads(p.read_text(encoding="utf-8"))

def sha(p):
    h = hashlib.sha256()
    with p.open("rb") as f:
        for b in iter(lambda: f.read(1 << 22), b""):
            h.update(b)
    return h.hexdigest()

def gold(split):
    rows = []
    for r in read(Path(f"{split}.json")):
        y = dict.fromkeys(ASPECTS, 0)
        for e in r["text_img_label"]:
            a, s = e.split("#")
            y[a] = LABELS[s]
        rows.append(y)
    return rows

def check_predictions(rows, split, f1):
    y = gold(split)
    if len(rows) != len(y):
        return f"co {len(rows)} dong, can {len(y)}"
    if [r["sample_index"] for r in rows] != list(range(len(y))) or [r["truth"] for r in rows] != y:
        return "sai thu tu hoac sai nhan"
    scores = []
    for a in ASPECTS:
        for c in range(4):
            t = [r["truth"][a] == c for r in rows]
            p = [r["predictions"][a] == c for r in rows]
            n = sum(t) + sum(p)
            scores.append(2 * sum(i and j for i, j in zip(t, p)) / n if n else 0.0)
    f = sum(scores) / len(scores)
    return None if abs(f - f1) < 1e-6 else f"F1 tinh lai {f:.6f} khac bao cao {f1:.6f}"

def attempt(errors, name, fn):
    try:
        message = fn()
    except Exception as e:
        message = "THIEU FILE" if isinstance(e, FileNotFoundError) else f"HONG ({type(e).__name__}: {str(e)[:80]})"
    print(f"  {'LOI' if message else 'OK '}  {name}" + (f": {message}" if message else ""))
    if message:
        errors.append(name)

bad = False
for seed in SEEDS:
    root = OUT / f"seed-{seed}"
    run = root / "TCVA_full"
    print(f"\n=== F5 seed {seed}: {run}")
    if not run.is_dir():
        print("  => CHUA CO F5: can chay Noi dung 2 cho seed nay")
        bad = True
        continue
    weights, tests, others = [], [], []
    epoch = {}

    def config():
        c = read(run / "run_config.json")
        want = dict(seed=int(seed), variant="F5", epochs=8, sentiment_loss="weighted_ce",
                    label_field="text_img_label", aspect_attention=True, cross_label_transfer=True)
        wrong = [k for k, v in want.items() if c.get(k) != v]
        return f"sai cau hinh {wrong}" if wrong else None

    def best():
        ck = torch.load(run / "best_model.pth", map_location="cpu", weights_only=True)
        epoch["best"] = ck["epoch"]
        if ck["contract"].get("cnn_sha256") != read(run / "text_metadata.json")["cnn_sha256"]:
            return "khong khop cnn_states"
        if not ck["model_state_dict"] or not all(torch.isfinite(v).all() for v in ck["model_state_dict"].values() if v.is_floating_point()):
            return "trong so rong hoac co NaN"

    def cnn():
        if sha(run / "cnn_states.pth") != read(run / "text_metadata.json")["cnn_sha256"]:
            return "sai ma bam (tai ve do dang?)"

    def finished():
        done = {json.loads(l)["epoch"] for l in (run / "dev_results.jsonl").open(encoding="utf-8") if l.strip()}
        return None if done == set(range(8)) else f"moi co epoch {sorted(done)}"

    def report():
        r = read(run / "evaluation-full-none.json")
        if r["split"] != "test" or r["source_sha256"] != sha(Path("test.json")):
            return "khong phai test.json hien tai"
        if "best" in epoch and r["epoch"] != epoch["best"]:
            return f"epoch {r['epoch']} khac model (epoch {epoch['best']})"

    def test_predictions():
        return check_predictions(read(run / "evaluation-full-none-predictions.json"), "test",
                                 read(run / "evaluation-full-none.json")["f_score"])

    def dev_predictions():
        rows = [json.loads(l) for l in (run / "dev_results.jsonl").open(encoding="utf-8") if l.strip()]
        return check_predictions(read(run / "dev_predictions.json"), "dev", max(r["f_score"] for r in rows))

    def source():
        item = read(root / "vnscl" / "locked.json")["lock"]["models"]["C4"][0]
        path = root / "vnscl" / "runs" / item["run"].replace("\\", "/").split("/runs/")[1] / f"seed_{seed}_text_only_model.pth"
        if read(run / "text_transfer.json")["sha256"] != item["checkpoint"]:
            return "F5 khong lay tu C4 da khoa"
        if sha(path) != item["checkpoint"]:
            return "model C4 bi thay doi"

    attempt(weights, "run_config.json", config)
    attempt(weights, "best_model.pth (trong so F5)", best)
    attempt(weights, "cnn_states.pth (trong so ResNet152)", cnn)
    attempt(weights, "du 8 epoch", finished)
    attempt(tests, "evaluation-full-none.json (diem test)", report)
    attempt(tests, "evaluation-full-none-predictions.json (du doan test)", test_predictions)
    attempt(others, "dev_predictions.json (du doan dev)", dev_predictions)
    attempt(others, "C4 nguon cua F5", source)
    if weights:
        print("  => THIEU/HONG TRONG SO: tim lai ban goc, neu mat han thi train lai F5 (Cach 3)")
    elif tests:
        print("  => TRONG SO DU, THIEU DU DOAN: cham lai test, khong can train (Cach 2)")
    elif others:
        print("  => TRONG SO VA DU DOAN TEST DU, nhung con loi phu o tren")
    else:
        print("  => DAY DU")
    bad = bad or bool(weights or tests or others)
sys.exit(1 if bad else 0)
