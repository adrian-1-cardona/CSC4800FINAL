"""GUI entry point for the CSC 4800 EuroSAT Few-Label Classification project.

Run with:
    python run.py
"""

import json
import os
import threading
import time
import tkinter as tk
from tkinter import messagebox, ttk

import matplotlib.pyplot as plt
import numpy as np

from src.baseline_cnn import run_cnn_experiment
from src.baseline_logreg import run_logreg_experiment
from src.data_utils import load_splits
from src.model_dinov2 import run_dinov2_experiment
from src.stress_test import run_week4_evaluation


class EuroSATApp(tk.Tk):
    """Main desktop GUI for running experiments and inspecting results."""

    def __init__(self) -> None:
        super().__init__()
        self.title("CSC 4800 — EuroSAT Few-Label Classification")
        self.geometry("920x580")
        self.results: list[dict] = []
        self.failure_gallery: list[dict] = []
        self._task_start_time: float | None = None
        self._current_pct: float = 0.0
        self._running_task: bool = False

        self._build_ui()
        self._load_split_summary()
        self._load_results()

    def _build_ui(self) -> None:
        header = ttk.Label(
            self,
            text="EuroSAT Land-Cover Classification (Week 1–4)",
            font=("Helvetica", 16, "bold"),
        )
        header.pack(pady=(12, 4))

        self.split_label = ttk.Label(self, text="Loading split info...")
        self.split_label.pack(pady=(0, 10))

        btn_frame = ttk.Frame(self)
        btn_frame.pack(pady=6)

        self.logreg_btn = ttk.Button(
            btn_frame,
            text="Run Logistic Regression (RGB)",
            command=lambda: self._run_async(run_logreg_experiment),
        )
        self.logreg_btn.grid(row=0, column=0, padx=6)

        self.cnn_btn = ttk.Button(
            btn_frame,
            text="Run Small CNN (Scratch)",
            command=lambda: self._run_async(run_cnn_experiment),
        )
        self.cnn_btn.grid(row=0, column=1, padx=6)

        self.dino_btn = ttk.Button(
            btn_frame,
            text="Run DINOv2 (Linear Probe)",
            command=lambda: self._run_async(run_dinov2_experiment),
        )
        self.dino_btn.grid(row=0, column=2, padx=6)

        self.cm_btn = ttk.Button(
            btn_frame,
            text="Show Selected Confusion Matrix",
            command=self._show_selected_cm,
        )
        self.cm_btn.grid(row=0, column=3, padx=6)

        self.week4_btn = ttk.Button(
            btn_frame,
            text="Run Week 4 (Locked Test & Stress Test)",
            command=self._run_week4_async,
        )
        self.week4_btn.grid(row=1, column=0, columnspan=2, pady=(6, 0), padx=6)

        self.gallery_btn = ttk.Button(
            btn_frame,
            text="Show 12-Image Failure Gallery",
            command=self._show_failure_gallery,
        )
        self.gallery_btn.grid(row=1, column=2, columnspan=2, pady=(6, 0), padx=6)

        columns = ("model", "budget", "n_train", "macro_f1")
        self.tree = ttk.Treeview(self, columns=columns, show="headings", height=12)
        self.tree.heading("model", text="Model")
        self.tree.heading("budget", text="Label Budget")
        self.tree.heading("n_train", text="Train Images")
        self.tree.heading("macro_f1", text="Val Macro-F1")

        self.tree.column("model", width=220)
        self.tree.column("budget", width=140, anchor="center")
        self.tree.column("n_train", width=120, anchor="center")
        self.tree.column("macro_f1", width=140, anchor="center")
        self.tree.pack(fill="both", expand=True, padx=16, pady=10)

        progress_frame = ttk.Frame(self)
        progress_frame.pack(fill="x", padx=16, pady=(0, 6))

        self.progress_bar = ttk.Progressbar(
            progress_frame, orient="horizontal", mode="determinate", maximum=100
        )
        self.progress_bar.pack(side="left", fill="x", expand=True, padx=(0, 10))

        self.eta_var = tk.StringVar(value="")
        eta_label = ttk.Label(progress_frame, textvariable=self.eta_var, width=28, anchor="e")
        eta_label.pack(side="right")

        self.status_var = tk.StringVar(value="Ready.")
        status_bar = ttk.Label(
            self, textvariable=self.status_var, relief="sunken", anchor="w"
        )
        status_bar.pack(fill="x", side="bottom", ipady=4)

    def _load_split_summary(self) -> None:
        try:
            splits = load_splits()
            self.split_label.config(
                text=(
                    f"Dataset: {splits['total_images']} images | "
                    f"Train: {len(splits['train_indices'])} | "
                    f"Val: {len(splits['val_indices'])} | "
                    f"Test (LOCKED): {len(splits['test_indices'])}"
                )
            )
        except FileNotFoundError:
            self.split_label.config(
                text="splits/splits.json not found. Run: python src/split_data.py"
            )

    def _set_buttons_state(self, state: str) -> None:
        self.logreg_btn.config(state=state)
        self.cnn_btn.config(state=state)
        self.dino_btn.config(state=state)
        self.week4_btn.config(state=state)

    @staticmethod
    def _format_duration(seconds: float) -> str:
        secs = max(0, int(round(seconds)))
        mins, secs = divmod(secs, 60)
        hours, mins = divmod(mins, 60)
        if hours:
            return f"{hours}:{mins:02d}:{secs:02d}"
        return f"{mins}:{secs:02d}"

    def _start_progress(self) -> None:
        self._task_start_time = time.monotonic()
        self._current_pct = 0.0
        self._running_task = True
        self.progress_bar["value"] = 0
        self.eta_var.set("Elapsed: 0:00 | ETA: estimating...")
        self.after(500, self._tick_timer)

    def _update_progress(self, pct: float) -> None:
        self._current_pct = max(0.0, min(1.0, float(pct)))
        self.progress_bar["value"] = self._current_pct * 100.0
        self._refresh_eta()

    def _refresh_eta(self) -> None:
        if not self._running_task or self._task_start_time is None:
            return
        elapsed = time.monotonic() - self._task_start_time
        elapsed_str = self._format_duration(elapsed)
        if self._current_pct > 0.02:
            eta = elapsed * (1.0 - self._current_pct) / self._current_pct
            self.eta_var.set(f"Elapsed: {elapsed_str} | ETA: ~{self._format_duration(eta)}")
        else:
            self.eta_var.set(f"Elapsed: {elapsed_str} | ETA: estimating...")

    def _tick_timer(self) -> None:
        if self._running_task:
            self._refresh_eta()
            self.after(500, self._tick_timer)

    def _finish_progress(self, success: bool) -> None:
        self._running_task = False
        if success and self._task_start_time is not None:
            elapsed_str = self._format_duration(time.monotonic() - self._task_start_time)
            self.progress_bar["value"] = 100.0
            self.eta_var.set(f"Completed in {elapsed_str}")
        else:
            self.progress_bar["value"] = 0.0
            self.eta_var.set("")

    def _run_async(self, experiment_fn) -> None:
        self._set_buttons_state("disabled")
        self._start_progress()

        def worker() -> None:
            success = False
            try:
                new_results = experiment_fn(
                    progress_cb=lambda msg: self.after(0, self.status_var.set, msg),
                    pct_cb=lambda p: self.after(0, self._update_progress, p),
                )
                self.after(0, self._append_results, new_results)
                self.after(0, self.status_var.set, "Done.")
                success = True
            except Exception as exc:
                self.after(0, messagebox.showerror, "Error", str(exc))
                self.after(0, self.status_var.set, "Error.")
            finally:
                self.after(0, self._finish_progress, success)
                self.after(0, self._set_buttons_state, "normal")

        threading.Thread(target=worker, daemon=True).start()

    def _run_week4_async(self) -> None:
        self._set_buttons_state("disabled")
        self._start_progress()

        def worker() -> None:
            success = False
            try:
                new_results, gallery = run_week4_evaluation(
                    progress_cb=lambda msg: self.after(0, self.status_var.set, msg),
                    pct_cb=lambda p: self.after(0, self._update_progress, p),
                )
                self.failure_gallery = gallery
                self.after(0, self._append_results, new_results)
                self.after(0, self.status_var.set, "Week 4 complete.")
                success = True
            except Exception as exc:
                self.after(0, messagebox.showerror, "Error", str(exc))
                self.after(0, self.status_var.set, "Error.")
            finally:
                self.after(0, self._finish_progress, success)
                self.after(0, self._set_buttons_state, "normal")

        threading.Thread(target=worker, daemon=True).start()

    def _show_failure_gallery(self) -> None:
        if not self.failure_gallery:
            messagebox.showinfo(
                "No Gallery Yet",
                "Run Week 4 (Locked Test & Stress Test) first to collect 12 misclassified patches.",
            )
            return

        fig, axes = plt.subplots(3, 4, figsize=(11, 8))
        for ax, item in zip(axes.flat, self.failure_gallery):
            ax.imshow(item["image"])
            ax.set_title(
                f"True: {item['true']}\nPred: {item['pred']} ({item['condition']})",
                fontsize=8,
            )
            ax.axis("off")
        for ax in axes.flat[len(self.failure_gallery) :]:
            ax.axis("off")
        fig.suptitle("Week 4: 12-Image Failure Gallery (Locked Test Set)", fontsize=12)
        plt.tight_layout()
        plt.show()

    RESULTS_PATH = os.path.join("results", "past_runs.json")

    def _save_results(self) -> None:
        os.makedirs(os.path.dirname(self.RESULTS_PATH), exist_ok=True)
        with open(self.RESULTS_PATH, "w", encoding="utf-8") as f:
            json.dump(self.results, f, indent=2)

    def _load_results(self) -> None:
        if not os.path.exists(self.RESULTS_PATH):
            return
        try:
            with open(self.RESULTS_PATH, "r", encoding="utf-8") as f:
                saved = json.load(f)
            if isinstance(saved, list):
                self._append_results(saved, save=False)
        except Exception:
            pass

    def _append_results(self, new_results: list[dict], save: bool = True) -> None:
        for res in new_results:
            idx = len(self.results)
            self.results.append(res)
            self.tree.insert(
                "",
                "end",
                iid=str(idx),
                values=(
                    res["model"],
                    res["budget"],
                    res["n_train"],
                    f"{res['macro_f1']:.4f}",
                ),
            )
        if save and new_results:
            self._save_results()

    def _show_selected_cm(self) -> None:
        selected = self.tree.selection()
        if not selected:
            messagebox.showinfo(
                "Select a Row", "Click a result row in the table first."
            )
            return

        res = self.results[int(selected[0])]
        cm = np.array(res["confusion_matrix"])
        classes = res["classes"]

        fig, ax = plt.subplots(figsize=(8, 7))
        im = ax.imshow(cm, cmap="Blues")
        fig.colorbar(im, ax=ax)
        ax.set_xticks(range(len(classes)))
        ax.set_yticks(range(len(classes)))
        ax.set_xticklabels(classes, rotation=45, ha="right", fontsize=8)
        ax.set_yticklabels(classes, fontsize=8)
        ax.set_xlabel("Predicted")
        ax.set_ylabel("True")
        ax.set_title(
            f"{res['model']} ({res['budget']}) — Val Macro-F1: {res['macro_f1']:.4f}"
        )
        plt.tight_layout()
        plt.show()


if __name__ == "__main__":
    app = EuroSATApp()
    app.mainloop()
