"""Crash-proof, versioned held-state memory store for LFM3 Chat (no chat transcripts saved).

Implements the lessons from Studies 002 & 006A-R and Step 5 (held_state.py):
  - Questions NEVER write to memory (read-only during conversation turns).
  - Writes happen ONLY as explicit, all-or-nothing atomic commits at session end (or button press).
  - Memory tokens (M = 16) are injected right before the latest user turn (`place=question`,
    which beat `place=start` by +23 pts and beat same-budget text notes by +15 pts in Step 5).
  - Every commit writes to a temp file, fsyncs, and atomically replaces the version pointer,
    keeping rolling snapshots for instant rollback and survival across sudden power loss.
"""
from __future__ import annotations

import json
import os
import time
from pathlib import Path

import torch

from held_state import M, READ_ID, WRITE_ID, Door, HeldState

HERE = Path(__file__).resolve().parent
PARTS = HERE / "parts"
STORE_DIR = HERE / "memory_state"
MAX_KEEP = 20


def _atomic_write_json(path: Path, data: dict):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    with open(tmp, "w", encoding="utf-8") as f:
        f.write(json.dumps(data, indent=2) + "\n")
        f.flush()
        os.fsync(f.fileno())
    os.replace(tmp, path)


def _atomic_save_tensor(path: Path, tensor: torch.Tensor):
    from safetensors.torch import save_file
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    save_file({"state": tensor.detach().float().cpu().contiguous()}, str(tmp))
    os.replace(tmp, path)


class PersistentHeldMemory:
    """Manages the frozen-base HeldState reader/writer and versioned on-disk user state S."""

    def __init__(self, lm, weights_path: Path | None = None, store_dir: Path = STORE_DIR):
        self.lm = lm
        self.store_dir = Path(store_dir)
        if weights_path:
            self.weights_path = Path(weights_path)
        else:
            v2 = PARTS / "held_state_v2.safetensors"
            self.weights_path = v2 if v2.exists() else (PARTS / "held_state_question.safetensors")
        if not self.weights_path.exists():
            raise FileNotFoundError(f"Trained held-state weights not found: {self.weights_path}")

        from safetensors.torch import load_file
        self.mem = HeldState().to(lm.device).eval()
        self.mem.load_state_dict(load_file(str(self.weights_path)))
        self.door = Door(lm.model)
        self.version = 0
        self.state: torch.Tensor = self.mem.s0.detach().clone().to(lm.device)
        self._load_latest()

    @property
    def ptr_path(self) -> Path:
        return self.store_dir / "latest.json"

    def _load_latest(self):
        if not self.ptr_path.exists():
            return
        from safetensors.torch import load_file
        meta = json.loads(self.ptr_path.read_text(encoding="utf-8"))
        sf = self.store_dir / meta["file"]
        if sf.exists():
            self.state = load_file(str(sf))["state"].to(self.lm.device)
            self.version = int(meta.get("version", 0))

    def _prune_old(self):
        files = sorted(self.store_dir.glob("state_v*.safetensors"))
        for old in files[:-MAX_KEEP]:
            try:
                old.unlink()
            except OSError:
                pass

    @torch.no_grad()
    def generate_with_memory(self, conv: list[dict], mode: str = "text", max_new_tokens: int = 512):
        """Read-only memory injection (`place=question`): questions NEVER modify self.state."""
        tok = self.lm.processor.tokenizer
        # Inject [[MEM]] marker immediately before the last user text turn (or system fallback)
        injected = False
        patched = []
        for idx, m in enumerate(conv):
            if idx == len(conv) - 1 and m.get("role") == "user" and isinstance(m.get("content"), str):
                patched.append({"role": "user", "content": "[[MEM]] " + m["content"]})
                injected = True
            else:
                patched.append(m)
        if not injected:
            return self.lm.generate(conv, mode=mode, max_new_tokens=max_new_tokens)

        text = self.lm.processor.apply_chat_template(patched, tokenize=False, add_generation_prompt=True)
        a, b = text.split("[[MEM]]", 1)
        ids = tok.encode(a, add_special_tokens=False) + [READ_ID] * M + tok.encode(b, add_special_tokens=False)
        x = torch.tensor([ids], device=self.lm.device)
        self.door.read = self.mem.read(self.state)[None]

        from lfm3_core import SPEECH_SETTINGS, Reply
        kw = dict(max_new_tokens=max_new_tokens, generation_mode=mode)
        if mode != "text":
            kw.update(SPEECH_SETTINGS)
        t0 = time.perf_counter()
        g = self.lm.model.generate(input_ids=x, attention_mask=torch.ones_like(x), **kw)
        start, end = len(ids), int(g.sequence_lengths[0])
        reply_text = self.lm.processor.decode(g.sequences[0, start:end], skip_special_tokens=True).strip()
        audio = None
        n_frames = 0 if g.audio_lengths is None else int(g.audio_lengths[0])
        if n_frames > 0:
            wave = self.lm.codec.decode(g.audio_codes[:1, :, :n_frames]).audio_values[0]
            audio = wave.squeeze(0).float().cpu().numpy()
        return Reply(text=reply_text, audio=audio, seconds=time.perf_counter() - t0, new_tokens=end - start)

    @torch.no_grad()
    def commit_session(self, text_messages: list[dict]) -> dict:
        """All-or-nothing atomic memory write at session end (zero transcripts stored on disk)."""
        plain = [
            {"role": m["role"], "content": m["content"]}
            for m in text_messages
            if m.get("role") in ("user", "assistant") and isinstance(m.get("content"), str) and m["content"].strip()
        ]
        if not plain:
            return dict(committed=False, reason="no text turns", version=self.version)

        tok = self.lm.processor.tokenizer
        txt = self.lm.processor.apply_chat_template(
            [{"role": "system", "content": "You are a helpful assistant. Answer briefly."}] + plain,
            tokenize=False, add_generation_prompt=False,
        )
        ids = tok.encode(txt, add_special_tokens=False) + [WRITE_ID] * M
        self.door.write = self.mem.write_emb[None]
        x = torch.tensor([ids], device=self.lm.device)
        self.lm.model(input_ids=x, attention_mask=torch.ones_like(x), logits_to_keep=1)
        h_write = self.door.final[0, -M:].float()
        new_state, gate = self.mem.update(self.state, h_write)

        new_ver = self.version + 1
        fname = f"state_v{new_ver:04d}.safetensors"
        _atomic_save_tensor(self.store_dir / fname, new_state)
        _atomic_write_json(self.ptr_path, dict(
            version=new_ver,
            file=fname,
            updated_at=time.strftime("%Y-%m-%d %H:%M:%S"),
            mean_gate=round(float(gate.mean().item()), 4),
            turns_committed=len(plain),
        ))
        self.state = new_state
        self.version = new_ver
        self._prune_old()
        return dict(committed=True, version=new_ver, mean_gate=round(float(gate.mean().item()), 4))

    def reset_memory(self):
        new_ver = self.version + 1
        fname = f"state_v{new_ver:04d}.safetensors"
        fresh = self.mem.s0.detach().clone().to(self.lm.device)
        _atomic_save_tensor(self.store_dir / fname, fresh)
        _atomic_write_json(self.ptr_path, dict(
            version=new_ver, file=fname, updated_at=time.strftime("%Y-%m-%d %H:%M:%S"), reset=True,
        ))
        self.state = fresh
        self.version = new_ver
        return new_ver

    def close(self):
        self.door.h1.remove()
        self.door.h2.remove()
