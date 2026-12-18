"""Session state for the active dataset: original copy, working copy, undo stack and chat history.

Works on any dict-like object, so it can wrap st.session_state in the app and a plain dict in tests.
"""
from __future__ import annotations

from typing import MutableMapping

import pandas as pd

MAX_UNDO = 10


class SessionManager:
    def __init__(self, state: MutableMapping):
        self.state = state
        state.setdefault("original_df", None)
        state.setdefault("working_df", None)
        state.setdefault("dataset_name", None)
        state.setdefault("undo_stack", [])
        state.setdefault("change_log", [])
        state.setdefault("messages", [])

    # ---- dataset
    @property
    def has_data(self) -> bool:
        return self.state["working_df"] is not None

    @property
    def original_df(self) -> pd.DataFrame | None:
        return self.state["original_df"]

    @property
    def working_df(self) -> pd.DataFrame | None:
        return self.state["working_df"]

    @property
    def dataset_name(self) -> str | None:
        return self.state["dataset_name"]

    @property
    def change_log(self) -> list[str]:
        return self.state["change_log"]

    @property
    def can_undo(self) -> bool:
        return bool(self.state["undo_stack"])

    @property
    def is_modified(self) -> bool:
        return bool(self.state["change_log"])

    def load_dataset(self, df: pd.DataFrame, name: str) -> None:
        """Start a new session with a freshly uploaded dataset."""
        self.state["original_df"] = df.copy()
        self.state["working_df"] = df.copy()
        self.state["dataset_name"] = name
        self.state["undo_stack"] = []
        self.state["change_log"] = []
        self.state["messages"] = []

    # ---- cleaning
    def apply_changes(self, new_df: pd.DataFrame, description: str) -> None:
        if not self.has_data:
            raise ValueError("No dataset loaded.")
        stack = self.state["undo_stack"]
        stack.append((self.state["working_df"], self.state["change_log"][:]))
        del stack[:-MAX_UNDO]
        self.state["working_df"] = new_df
        self.state["change_log"] = self.state["change_log"] + [description]

    def undo(self) -> bool:
        if not self.can_undo:
            return False
        df, log = self.state["undo_stack"].pop()
        self.state["working_df"], self.state["change_log"] = df, log
        return True

    def reset_to_original(self) -> None:
        if self.original_df is not None:
            self.state["working_df"] = self.original_df.copy()
            self.state["undo_stack"] = []
            self.state["change_log"] = []

    # ---- chat
    @property
    def messages(self) -> list[dict]:
        return self.state["messages"]

    def add_message(self, role: str, content: str, **extra) -> None:
        self.state["messages"].append({"role": role, "content": content, **extra})

    def clear_chat(self) -> None:
        self.state["messages"] = []
