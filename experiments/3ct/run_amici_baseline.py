"""
AMICI sweep + training + downstream tasks on one two-slice dataset, without Snakemake.

Runs the repo's OWN scripts (train_amici_model.py, the ground-truth scripts, the AMICI scoring
scripts and the PR scripts) in order, handing each the inputs/outputs Snakemake would have given it.
Steps whose outputs already exist are skipped, so you can rerun after a crash and it resumes.

Run from the repository root. Train AMICIBaseline on the induced data, with the same fixed
hyperparameters as the best original-AMICI run and the ground truth from the clean AMICI run
(made by experiments/3ct/run_amici_pipeline.py):

    python experiments/3ct/run_amici_baseline.py data/3ct/generated/3ct_twoslice_40_induced.h5ad \
        --name 3ct_twoslice_induced_baseline --seed 40 --model baseline \
        --gt-from results/3ct/3ct_twoslice_40

    # try the whole pipeline in a few minutes first (1 run, 3 epochs, results in results/3ct_smoke/)
    python experiments/3ct/run_amici_baseline.py data/3ct/generated/3ct_twoslice_40_induced.h5ad \
        --name smoke_baseline --model baseline --smoke

--seed is only used in folder names, so always pass the dataset's seed.

--model baseline swaps AMICI for AMICIBaseline inside every repo script (training, scoring), by
replacing amici.AMICI before each script is loaded and the AMICI name in its globals afterwards.
setup_anndata gets batch_key="batch" (the slide column) by default, so the repo's calls work unchanged.
summary.csv records model_class, read from the saved weights (bt_profiles present = baseline).

Steps (outputs in <results-dir>/<name>_<seed>/):
  1. ground truth: genes, neighbor interactions, receiver subtypes   (or copied with --gt-from)
  2. sweep + train: the repo's train_amici_model.py on the grid below; keeps the best model by test
     reconstruction loss (saved_models/amici_<name>_<seed>_best_model/model.pt)
  3. AMICI scores for the gene, neighbor-interaction and receiver-subtype tasks
  4. precision-recall + average precision (AUPRC) for each task
  5. summary.csv with the three AUPRCs and the chosen hyperparameters

Differences from the repo's Snakefile:
  * AMICI only (no GITIII / NCEM / NicheDE / CGCom).
  * The neighbor-interaction PR is computed over all AMICI neighbor pairs. The repo restricts it to the
    pairs GITIII also scores, so this AUPRC is not directly comparable to the paper's number (it is
    comparable across your conditions, which is what matters here).
  * Smaller sweep grid by default (CPU): see SWEEP below, or --grid repo for the repo's 63-run grid.

Why --gt-from for the induced data: the gene-task ground truth is a sub1-vs-sub0 DE test on the data
itself, so computing it on shifted data would build the batch effect into the "truth". The other two
ground truths depend only on labels and positions (identical in both datasets).
"""

import argparse
import os
import sys
from pathlib import Path


def _set_threads(n):
    for var in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
        os.environ[var] = str(n)


# Thread limits must be set before numpy/torch are imported (they are inherited by the 4 sweep workers)
_pre = argparse.ArgumentParser(add_help=False)
_pre.add_argument("--threads-per-run", type=int, default=None)
_known, _ = _pre.parse_known_args()
_set_threads(_known.threads_per_run or max(1, (os.cpu_count() or 4) // 4))

import json  # noqa: E402
import multiprocessing as mp  # noqa: E402
import runpy  # noqa: E402
import shutil  # noqa: E402
import subprocess  # noqa: E402
import time  # noqa: E402
from types import SimpleNamespace  # noqa: E402

import pandas as pd  # noqa: E402

HERE = Path(__file__).resolve().parent
BATCH_KEY = "batch"   # slide column in the two-slice benchmark files
REPO = HERE.parents[1]                             # repository root (this file is in experiments/3ct/)
BENCH = REPO / "amici_benchmark"                   # the AMICI benchmark scripts this runner calls
MODEL_DIR = REPO / "models" / "baseline"           # amici_batch_baseline.py
sys.path.insert(0, str(BENCH))

# One fixed setting: the best hyperparameters and training seed from the original-AMICI sweep
# (run_amici_pipeline.py), so AMICI and AMICIBaseline are compared at the same settings
SWEEP = {
    "end_attention_penalty": [1e-3],
    "value_l1_penalty_coef": [1e-5],
    "seed": [22],
    "attention_penalty_schedule": [[10, 40]],
    "penalty_flavor_params": ["linear"],
    "batch_size": [128],
    "n_heads": [8],
    "lr": [1e-3],
    "n_neighbors": [50],
}
SMOKE_SWEEP = {**SWEEP, "end_attention_penalty": [1e-3], "value_l1_penalty_coef": [1e-6], "seed": [22]}

DEFAULT_GT = {
    "interaction_1": {"sender": "0", "receiver": "2", "interaction_subtype": "2_sub1",
                      "neutral_subtype": "2_sub0", "length_scale": 10},
    "interaction_2": {"sender": "3", "receiver": "0", "interaction_subtype": "0_sub1",
                      "neutral_subtype": "0_sub0", "length_scale": 20},
}


def ns(**kw):
    return SimpleNamespace(**kw)


MODEL_CLS = None   # set by use_baseline(); None = the repo's AMICI, untouched


def use_baseline(code_dir):
    """Make every later `from amici import AMICI` return AMICIBaseline (with batch_key defaulting to
    the slide column), so the repo's training and scoring scripts use it without being edited."""
    global MODEL_CLS
    sys.path.insert(0, str(Path(code_dir).expanduser().resolve()))
    import amici
    from amici_batch_baseline import AMICIBaseline

    class AMICIBaselineBench(AMICIBaseline):
        @classmethod
        def setup_anndata(cls, adata, batch_key=BATCH_KEY, **kwargs):
            if batch_key not in adata.obs:
                raise KeyError(f"--model baseline needs obs['{batch_key}'] (slide column); obs has {list(adata.obs.columns)}")
            return super().setup_anndata(adata, batch_key=batch_key, **kwargs)

    AMICIBaselineBench.__name__ = AMICIBaselineBench.__qualname__ = "AMICIBaseline"
    amici.AMICI = AMICIBaselineBench   # AMICIBaseline already holds the real AMICI as its parent
    MODEL_CLS = AMICIBaselineBench
    print(f"[model] AMICIBaseline from {Path(code_dir).expanduser()}/amici_batch_baseline.py")


class Pipeline:
    def __init__(self, args):
        self.args = args
        self.adata_path = str(Path(args.dataset).resolve())
        self.name, self.seed = args.name, str(args.seed)
        self.results = Path(args.results_dir).resolve()
        self.run_dir = self.results / f"{self.name}_{self.seed}"
        self.run_dir.mkdir(parents=True, exist_ok=True)
        (self.run_dir / "saved_models").mkdir(exist_ok=True)

        meta = Path(self.adata_path).with_name(Path(self.adata_path).stem + "_meta.json")
        gt = json.loads(meta.read_text())["gt_interactions"] if meta.exists() else DEFAULT_GT
        if args.grid == "repo":
            sweep = None  # train_amici_model.py falls back to its own 63-run synthetic grid
        else:
            sweep = SMOKE_SWEEP if args.smoke else SWEEP
        self.dataset_cfg = {"labels_key": "leiden", "subtype_labels_key": "subtype", "gt_interactions": gt}
        if sweep is not None:
            self.dataset_cfg["sweep_params"] = sweep
        self.config = {"results_path": str(self.results), "dir_path": str(Path(self.adata_path).parent),
                       "datasets": {self.name: self.dataset_cfg}}
        (self.run_dir / "pipeline_config.json").write_text(json.dumps(
            {"dataset": self.adata_path, "name": self.name, "seed": self.seed, "config": self.config,
             "max_epochs": args.max_epochs, "threads_per_run": os.environ["OMP_NUM_THREADS"],
             "model": args.model}, indent=2))

    # paths
    def p(self, rel):
        return str(self.run_dir / rel)

    @property
    def model_pt(self):
        return self.p(f"saved_models/amici_{self.name}_{self.seed}_best_model/model.pt")

    @property
    def best_seed(self):
        return self.p(f"saved_models/amici_{self.name}_{self.seed}_best_seed.txt")

    def smk(self, inputs, outputs):
        return ns(input=ns(**inputs), output=list(outputs), config=self.config,
                  wildcards=ns(dataset=self.name, seed=self.seed), params=ns(), resources=ns())

    def run_script(self, label, script, inputs, outputs, patch=None):
        if all(Path(o).exists() for o in outputs):
            print(f"[skip] {label} (outputs exist)")
            return
        for o in outputs:
            Path(o).parent.mkdir(parents=True, exist_ok=True)
        print(f"\n[run ] {label}  ({script})")
        t0 = time.time()
        script_path = BENCH / script
        sys.path.insert(0, str(script_path.parent))
        try:
            g = runpy.run_path(str(script_path), init_globals={"snakemake": self.smk(inputs, outputs)},
                               run_name="__amici_pipeline__")
            live = g["main"].__globals__  # run_path returns a copy; patch the dict main() actually uses
            if MODEL_CLS is not None and "AMICI" in live:
                live["AMICI"] = MODEL_CLS
            if patch:
                patch(live)
            live["main"]()
        finally:
            sys.path.remove(str(script_path.parent))
        print(f"[done] {label} in {(time.time() - t0) / 60:.1f} min")

    # steps
    def ground_truth(self):
        gts = {"ground_truth_genes.csv": "gene_task/generate_gt_gene_scores.py",
               "ground_truth_neighbor_interactions.csv": "neighbor_interaction_task/generate_gt_neighbor_interaction_scores.py",
               "ground_truth_receiver_subtypes.csv": "receiver_subtype_task/generate_gt_receiver_subtype_scores.py"}
        if self.args.gt_from:
            src = Path(self.args.gt_from).resolve()
            for f in gts:
                if not (src / f).exists():
                    sys.exit(f"--gt-from: {src / f} not found. Run the clean condition first.")
                if not Path(self.p(f)).exists():
                    shutil.copy(src / f, self.p(f))
            print(f"[copy] ground truth from {src}")
            return
        for f, script in gts.items():
            self.run_script(f"ground truth: {f}", script, {"adata_path": self.adata_path}, [self.p(f)])

    def train(self):
        def patch(g):
            if self.args.max_epochs is None:
                return
            build = g["_build_run_configs"]

            def build_with_epochs(cfg):
                runs = build(cfg)
                for r in runs:
                    r["exp_params"]["epochs"] = self.args.max_epochs
                return runs

            g["_build_run_configs"] = build_with_epochs

        n_runs = 63 if self.args.grid == "repo" else (1 if self.args.smoke else 8)
        print(f"\nSweep: {n_runs} runs, 4 at a time, {os.environ['OMP_NUM_THREADS']} threads each"
              + (f", max {self.args.max_epochs} epochs" if self.args.max_epochs else ", up to 400 epochs (early stopping)"))
        self.run_script("sweep + train", "train_amici_model.py", {"adata_path": self.adata_path},
                        [self.model_pt, self.best_seed, self.p(f"amici_{self.name}_{self.seed}_mse_loss.txt")], patch)

    def score(self):
        model_in = {"adata_path": self.adata_path, "model_path": self.model_pt, "best_seed_path": self.best_seed}
        self.run_script("gene task scores", "gene_task/generate_amici_scores.py", model_in,
                        [self.p("amici_gene_task_scores.csv")])
        self.run_script("neighbor interaction scores", "neighbor_interaction_task/generate_amici_scores.py", model_in,
                        [self.p("amici_neighbor_interaction_scores.csv")])
        self.run_script("receiver subtype scores", "receiver_subtype_task/generate_amici_scores.py", model_in,
                        [self.p("amici_receiver_subtype_scores.csv")])

    def pr(self):
        self.run_script("gene task PR", "gene_task/generate_amici_pr.py",
                        {"gt_gene_scores_path": self.p("ground_truth_genes.csv"),
                         "amici_scores_path": self.p("amici_gene_task_scores.csv")},
                        [self.p("amici_gene_task_pr.csv")])
        self.run_script("receiver subtype PR", "receiver_subtype_task/generate_amici_pr.py",
                        {"gt_receiver_subtypes_path": self.p("ground_truth_receiver_subtypes.csv"),
                         "amici_scores_path": self.p("amici_receiver_subtype_scores.csv")},
                        [self.p("amici_receiver_subtype_task_pr.csv")])
        out = self.p("amici_neighbor_interaction_task_pr.csv")
        if Path(out).exists():
            print("[skip] neighbor interaction PR (outputs exist)")
            return
        print("\n[run ] neighbor interaction PR (all AMICI neighbor pairs; no GITIII restriction)")
        from benchmark_utils import get_model_precision_recall_auc

        scores = pd.read_csv(self.p("amici_neighbor_interaction_scores.csv")).fillna(0)
        gt = pd.read_csv(self.p("ground_truth_neighbor_interactions.csv")).fillna(0)
        prec, rec, ap = get_model_precision_recall_auc(scores, gt, ["cell_idx", "neighbor_idx"], "amici_scores", "class")
        pd.DataFrame({"precision": prec, "recall": rec, "avg_precision_score": ap}).to_csv(out, index=False)

    def summary(self):
        row = {"name": self.name, "dataset": self.adata_path}
        for task in ("gene_task", "neighbor_interaction_task", "receiver_subtype_task"):
            f = Path(self.p(f"amici_{task}_pr.csv"))
            row[f"AUPRC_{task}"] = float(pd.read_csv(f)["avg_precision_score"].iloc[0]) if f.exists() else None
        loss = Path(self.p(f"amici_{self.name}_{self.seed}_mse_loss.txt"))
        row["test_recon_loss"] = float(loss.read_text()) if loss.exists() else None
        params = Path(self.p("model_params.json"))
        if params.exists():
            row.update({f"best_{k}": v for k, v in json.loads(params.read_text()).items()})
        if Path(self.best_seed).exists():
            row["best_seed"] = int(Path(self.best_seed).read_text())
        if Path(self.model_pt).exists():   # which model was actually trained, read from the weights
            import torch
            sd = torch.load(self.model_pt, map_location="cpu", weights_only=False).get("model_state_dict", {})
            row["model_class"] = "AMICIBaseline" if any(k.endswith("bt_profiles") for k in sd) else "AMICI"
            if self.args.model == "baseline" and row["model_class"] != "AMICIBaseline":
                print("\nWARNING: --model baseline was requested but the saved model has no bt_profiles "
                      "(plain AMICI was trained). Check how train_amici_model.py builds the model.")
        pd.DataFrame([row]).to_csv(self.p("summary.csv"), index=False)
        print("\n=== Summary ===")
        for k, v in row.items():
            print(f"  {k}: {v}")
        print(f"\nAll outputs in {self.run_dir}")


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("dataset", help="two-slice .h5ad (clean or induced)")
    p.add_argument("--name", required=True, help="condition name, e.g. 3ct_twoslice or 3ct_twoslice_induced")
    p.add_argument("--seed", type=int, default=40, help="dataset seed (only used in folder names)")
    p.add_argument("--results-dir", default=str(REPO / "results" / "3ct"))
    p.add_argument("--gt-from", default=None, help="copy ground truth from this (clean) run folder")
    p.add_argument("--grid", choices=["cpu", "repo"], default="cpu", help="cpu = 8 runs (default), repo = 63 runs")
    p.add_argument("--max-epochs", type=int, default=None, help="cap epochs per run (default: repo's 400 + early stopping)")
    p.add_argument("--threads-per-run", type=int, default=None, help="CPU threads per sweep worker (default nproc/4)")
    p.add_argument("--smoke", action="store_true", help="1 run x 3 epochs into results/3ct_smoke/, to test the pipeline")
    p.add_argument("--model", choices=["amici", "baseline"], default="amici",
                   help="amici = the repo's AMICI; baseline = AMICIBaseline (per-batch baseline)")
    p.add_argument("--model-code-dir", default=str(MODEL_DIR),
                   help="folder containing amici_batch_baseline.py (for --model baseline)")
    p.add_argument("--steps", nargs="+", default=["gt", "train", "score", "pr"],
                   choices=["gt", "train", "score", "pr"], help="run only some steps")
    args = p.parse_args()

    if args.smoke:
        args.max_epochs = args.max_epochs or 3
        if args.results_dir == str(REPO / "results" / "3ct"):
            args.results_dir = str(REPO / "results" / "3ct_smoke")

    mp.set_start_method("fork", force=True)  # the repo's sweep workers rely on fork
    if args.model == "baseline":
        use_baseline(args.model_code_dir)   # in every step process (each child re-runs main)
    pipe = Pipeline(args)

    if os.environ.get("AMICI_STEP_CHILD") is None:
        # Run each step in its own fresh Python process. Forking the sweep workers from a process
        # that already ran the ground-truth scripts (torch/OpenMP threads alive) deadlocks them.
        print(f"Dataset: {pipe.adata_path}\nResults: {pipe.run_dir}")
        for step in args.steps:
            sys.stdout.flush()
            rc = subprocess.run([sys.executable, str(Path(__file__).resolve()), *sys.argv[1:], "--steps", step],
                                env={**os.environ, "AMICI_STEP_CHILD": "1"}).returncode
            if rc != 0:
                sys.exit(f"step '{step}' failed (exit code {rc})")
        pipe.summary()
        return

    # child process: run just the one step it was given
    if "gt" in args.steps:
        pipe.ground_truth()
    if "train" in args.steps:
        pipe.train()
    if "score" in args.steps:
        pipe.score()
    if "pr" in args.steps:
        pipe.pr()

if __name__ == "__main__":
    main()