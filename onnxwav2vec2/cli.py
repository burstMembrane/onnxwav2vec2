#!/usr/bin/env python3

import argparse
import json
import pickle
import time
from pathlib import Path
from typing import Tuple, Callable, List, Optional

import numpy as np
import onnxruntime as ort
from halo import Halo

HF_REPO = "darjusul/wav2vec2-ONNX-collection"
SUBFOLDER = "wav2vec2_onnx_models/en_wav2vec2-asr-base-960h"
TARGET_SR = 16000


class WrappedInferenceSession:
    """Pickleable wrapper for ONNX InferenceSession"""

    def __init__(self, model_path_or_bytes, providers=None, sess_options=None):
        if isinstance(model_path_or_bytes, (str, Path)):
            with open(model_path_or_bytes, 'rb') as f:
                self.onnx_bytes = f.read()
        else:
            self.onnx_bytes = model_path_or_bytes

        self.providers = providers or ['CPUExecutionProvider']
        self.sess_options = sess_options
        self.sess = ort.InferenceSession(
            self.onnx_bytes, providers=self.providers, sess_options=self.sess_options
        )
        self._input_name = None

    def run(self, *args, **kwargs):
        return self.sess.run(*args, **kwargs)

    def get_inputs(self):
        return self.sess.get_inputs()

    @property
    def input_name(self):
        if self._input_name is None:
            self._input_name = self.get_inputs()[0].name
        return self._input_name

    def __getstate__(self):
        return {'onnx_bytes': self.onnx_bytes, 'providers': self.providers}

    def __setstate__(self, values):
        self.onnx_bytes = values['onnx_bytes']
        self.providers = values.get('providers', ['CPUExecutionProvider'])
        self.sess_options = None
        self.sess = ort.InferenceSession(self.onnx_bytes, providers=self.providers)
        self._input_name = None


def parse_arguments():
    """Parse command line arguments"""
    ap = argparse.ArgumentParser(description="Wav2Vec2 ASR (ONNX Runtime)")
    ap.add_argument("audio", type=Path, help="Path to an audio file")
    ap.add_argument(
        "--device",
        choices=["cpu", "cuda", "coreml"],
        default="cpu",
        help="ONNX Runtime Execution Provider",
    )
    ap.add_argument(
        "--batch-secs",
        type=float,
        default=3,
        help="Optional chunk size in seconds",
    )
    ap.add_argument(
        "--batch-size",
        type=int,
        default=16,
        help="Batch size for chunked inference",
    )
    ap.add_argument(
        "--cache-dir",
        type=Path,
        default=Path("./models"),
        help="Cache directory for model files",
    )
    ap.add_argument(
        "--threads",
        type=int,
        default=0,
        help="Number of threads (CPU only, 0 = default)",
    )
    ap.add_argument(
        "--verbose", action="store_true", help="Enable verbose logging"
    )
    return ap.parse_args()


def get_providers(device: str) -> List[str]:
    """Get ONNX Runtime providers based on device"""
    if device == "cuda":
        return ["CUDAExecutionProvider"]
    elif device == "coreml":
        return ["CoreMLExecutionProvider"]
    else:
        return ["CPUExecutionProvider"]


def create_session_options(args) -> Tuple[ort.SessionOptions, Optional[Path]]:
    """Create ONNX Runtime session options"""
    so = ort.SessionOptions()
    so.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
    
    optimized_model_filepath = None
    if args.device == "cpu" and args.threads >= 0:
        if args.threads > 0:
            so.intra_op_num_threads = args.threads
        so.inter_op_num_threads = 1
        
        # Set optimized model path for CPU
        optimized_model_filepath = (
            Path(args.cache_dir) / "wav2vec2_onnx_models" 
            / "en_wav2vec2-asr-base-960h" / "model_optimized.onnx"
        )
        so.optimized_model_filepath = str(optimized_model_filepath)
    
    if args.verbose:
        so.log_severity_level = 0
    
    return so, optimized_model_filepath


def download_processor_files(cache_dir: Path) -> Path:
    """Download processor files if needed"""
    proc_dir = cache_dir / "proc" / SUBFOLDER
    if not proc_dir.parent.exists():
        from huggingface_hub import snapshot_download
        
        with Halo(text="Downloading processor files", spinner="dots", text_color="green"):
            snapshot_dir = snapshot_download(
                repo_id=HF_REPO,
                allow_patterns=[f"{SUBFOLDER}/*"],
                local_dir=str(cache_dir / "proc"),
            )
            proc_dir = Path(snapshot_dir) / SUBFOLDER
    return proc_dir


def build_decoder_cache(proc_dir: Path) -> Tuple[np.ndarray, int, int]:
    """Build decoder cache from tokenizer files"""
    cache_path = proc_dir / "decoder_cache.npz"
    
    if cache_path.exists():
        z = np.load(cache_path, allow_pickle=True)
        return z["id2tok"], int(z["blank_id"]), int(z["word_delim_id"])
    
    # Load vocabulary
    tok_json = proc_dir / "tokenizer.json"
    if tok_json.exists():
        with tok_json.open("r") as f:
            tj = json.load(f)
        vocab = tj["model"]["vocab"]
    else:
        with (proc_dir / "vocab.json").open("r") as f:
            vocab = json.load(f)
    
    # Build id to token mapping
    id2tok_list = [None] * (max(vocab.values()) + 1)
    for tok, idx in vocab.items():
        id2tok_list[idx] = tok
    id2tok = np.array(id2tok_list, dtype=object)
    
    # Get special token IDs
    blank_id = 0
    cfg = proc_dir / "tokenizer_config.json"
    if cfg.exists():
        with cfg.open("r") as f:
            c = json.load(f)
        blank_id = int(c.get("pad_token_id", blank_id))
    
    word_delim_id = int(vocab.get("|", -1))
    
    # Cache for next time
    np.savez(
        cache_path,
        id2tok=id2tok,
        blank_id=np.array(blank_id),
        word_delim_id=np.array(word_delim_id),
    )
    
    return id2tok, blank_id, word_delim_id


def make_ctc_greedy_decoder(
    id2tok: np.ndarray, blank_id: int, word_delim_id: int
) -> Callable:
    """Create CTC greedy decoder function"""
    def decode_batch(ids2d: np.ndarray) -> List[str]:
        texts = []
        for row in ids2d:
            prev = -1
            out = []
            for i in row.tolist():
                if i == blank_id or i == prev:
                    prev = i
                    continue
                if i == word_delim_id:
                    out.append(" ")
                else:
                    tok = id2tok[i]
                    if tok is not None:
                        out.append(tok)
                prev = i
            s = "".join(out).strip()
            texts.append(" ".join(s.split()))
        return texts
    return decode_batch


def load_or_download_model(cache_dir: Path) -> Path:
    """Load model from cache or download if needed"""
    model_path = (
        cache_dir / "wav2vec2_onnx_models" 
        / "en_wav2vec2-asr-base-960h" / "model.onnx"
    )
    
    if not model_path.exists():
        from huggingface_hub import hf_hub_download
        
        with Halo(text="Downloading ONNX model", spinner="dots", text_color="green"):
            model_path = hf_hub_download(
                repo_id=HF_REPO,
                filename=f"{SUBFOLDER}/model.onnx",
                cache_dir=str(cache_dir),
            )
    
    return Path(model_path)


def load_onnx_session(
    model_path: Path, 
    optimized_path: Optional[Path],
    providers: List[str],
    sess_options: ort.SessionOptions
) -> WrappedInferenceSession:
    """Load ONNX session with caching"""
    # Use optimized model if available
    if optimized_path and optimized_path.exists():
        final_path = optimized_path
        print(f"Using optimized model: {optimized_path}")
    else:
        final_path = model_path
        print(f"Using model: {model_path}")
    
    # Check for pickled cache
    cache_path = final_path.with_suffix('.pkl')
    
    if cache_path.exists():
        try:
            with open(cache_path, 'rb') as f:
                session = pickle.load(f)
            if session.providers == providers:
                print(f"Loaded cached session from {cache_path}")
                return session
        except Exception:
            pass  # Cache invalid, recreate
    
    # Create new session and cache it
    with Halo(text="Creating ONNX session", spinner="dots", text_color="green"):
        session = WrapInferenceSession(final_path, providers=providers, sess_options=sess_options)
        with open(cache_path, 'wb') as f:
            pickle.dump(session, f, protocol=pickle.HIGHEST_PROTOCOL)
    
    return session


def load_audio_fast(audio_path: Path, target_sr: int = TARGET_SR) -> np.ndarray:
    """Load and resample audio efficiently"""
    import soundfile as sf
    
    try:
        # Try soundfile first (faster)
        data, sr = sf.read(str(audio_path), always_2d=False, dtype="float32")
        if data.ndim == 2:
            data = data.mean(axis=1)
        
        if sr != target_sr:
            try:
                from scipy.signal import resample_poly
                g = np.gcd(sr, target_sr)
                up, down = target_sr // g, sr // g
                wav = resample_poly(data, up, down).astype(np.float32, copy=False)
            except Exception:
                import librosa
                wav = librosa.resample(data, orig_sr=sr, target_sr=target_sr).astype(np.float32, copy=False)
        else:
            wav = data
    except Exception:
        # Fall back to librosa for formats soundfile can't handle
        import librosa
        wav, _ = librosa.load(str(audio_path), sr=target_sr, mono=True)
    
    return wav


def encode_batch_np(chunks: List[np.ndarray]) -> np.ndarray:
    """Encode audio chunks into padded batch"""
    if len(chunks) == 1:
        return chunks[0].astype(np.float32, copy=False)[None, :]
    
    max_len = max(c.shape[0] for c in chunks)
    out = np.zeros((len(chunks), max_len), dtype=np.float32)
    for i, c in enumerate(chunks):
        out[i, : c.shape[0]] = c.astype(np.float32, copy=False)
    return out


def run_inference(
    audio: np.ndarray,
    session: WrapInferenceSession,
    decode_batch: Callable,
    batch_secs: Optional[float] = None,
    batch_size: int = 16,
) -> Tuple[str, float]:
    """Run inference on audio"""
    def infer_batch(chunks: List[np.ndarray]) -> List[str]:
        input_vals = encode_batch_np(chunks)
        ort_outs = session.run(None, {session.input_name: input_vals})
        predicted_ids = np.argmax(ort_outs[0], axis=-1)
        texts = decode_batch(predicted_ids)
        return [t.strip() for t in texts]
    
    t_start = time.time()
    
    if batch_secs and batch_secs > 0:
        # Chunked inference
        hop = int(batch_secs * TARGET_SR)
        chunks = [audio[s:s + hop] for s in range(0, len(audio), hop)]
        chunks = [c for c in chunks if c.size > 0]
        
        # Process in batches
        texts = []
        for i in range(0, len(chunks), batch_size):
            texts.extend(infer_batch(chunks[i:i + batch_size]))
        transcript = " ".join(t for t in texts if t)
    else:
        # Single-shot inference
        transcript = infer_batch([audio])[0]
    
    t_infer = time.time() - t_start
    return transcript, t_infer


def print_results(transcript: str, t_load: float, t_infer: float, args):
    """Print ASR results and statistics"""
    print("\n=== ASR RESULT ===")
    print(transcript)
    print("\n--- Stats ---")
    print(f"Load:      {t_load * 1000:.1f} ms")
    print(f"Inference: {t_infer * 1000:.1f} ms")
    print(f"Repo:      {HF_REPO}/{SUBFOLDER}")
    
    if args.device == "cuda":
        try:
            import torch
            if torch.cuda.is_available():
                print(f"GPU: {torch.cuda.get_device_name(0)}")
        except Exception:
            pass


def main():
    # Parse arguments
    args = parse_arguments()
    
    # Setup providers and session options
    providers = get_providers(args.device)
    sess_options, optimized_path = create_session_options(args)
    
    # Load model components
    t0 = time.time()
    
    # Download processor files
    proc_dir = download_processor_files(args.cache_dir)
    
    # Build decoder
    with Halo(text="Building decoder", spinner="dots", text_color="green"):
        id2tok, blank_id, word_delim_id = build_decoder_cache(proc_dir)
        decode_batch = make_ctc_greedy_decoder(id2tok, blank_id, word_delim_id)
    
    # Load model
    model_path = load_or_download_model(args.cache_dir)
    session = load_onnx_session(model_path, optimized_path, providers, sess_options)
    
    t_load = time.time() - t0
    
    # Load audio
    t0 = time.time()
    with Halo(text="Loading audio", spinner="dots", text_color="green"):
        audio = load_audio_fast(args.audio, TARGET_SR)
    print(f"Audio loaded in {(time.time() - t0) * 1000:.1f} ms "
          f"(len={len(audio) / TARGET_SR:.2f}s, sr={TARGET_SR})")
    
    # Run inference
    transcript, t_infer = run_inference(
        audio, session, decode_batch, args.batch_secs, args.batch_size
    )
    
    # Print results
    print_results(transcript, t_load, t_infer, args)


if __name__ == "__main__":
    main()