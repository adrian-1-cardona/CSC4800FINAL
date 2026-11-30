"""GUI entry point for the CSC 4800 EuroSAT Few-Label Classification project.

Run with:
    python run.py
"""

import threading
import tkinter as tk
from tkinter import messagebox, ttk

import matplotlib.pyplot as plt
import numpy as np

from src.baseline_cnn import run_cnn_experiment
from src.baseline_logreg import run_logreg_experiment
from src.data_utils import load_splits
from src.model_dinov2 import run_dinov2_experiment


class EuroSATApp(tk.Tk):
    """Main desktop GUI for running experiments and inspecting results."""

    def __init__(self) -> None:
        super().__init__()
        self.title("CSC 4800 — EuroSAT Few-Label Classification")
        self.geometry("820x560")
        self.results: list[dict] = []

        self._build_ui()
        self._load_split_summary()

    def _build_ui(self) -> None:
        header = ttk.Label(
            self,
            text="EuroSAT Land-Cover Classification (Week 1–3)",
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

    def _run_async(self, experiment_fn) -> None:
        self._set_buttons_state("disabled")

        def worker() -> None:
            try:
                new_results = experiment_fn(
                    progress_cb=lambda msg: self.after(0, self.status_var.set, msg)
                )
                self.after(0, self._append_results, new_results)
                self.after(0, self.status_var.set, "Done.")
            except Exception as exc:
                self.after(0, messagebox.showerror, "Error", str(exc))
                self.after(0, self.status_var.set, "Error.")
            finally:
                self.after(0, self._set_buttons_state, "normal")

        threading.Thread(target=worker, daemon=True).start()

    def _append_results(self, new_results: list[dict]) -> None:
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
