"""Faster, streaming speech generation on top of the qwen_tts package.

Every 80 ms frame of audio takes one step of the main 1.7B "talker" model plus 15 steps of a
small "code predictor" that fills in the rest of the frame's codebooks. Stock qwen_tts runs
both through Hugging Face's generic generate() loop, where Python and kernel-launch overhead
dominates: ~24 ms per talker step and ~73 ms per frame for the code predictor.

- FastCodePredictor records the code predictor's 15 steps as one CUDA graph.
- FastTalker runs single-sentence generation in its own loop with a static KV cache, so a
  whole frame (talker step, sampling, code predictor) is one CUDA graph replay.
- stream() hands out audio in small chunks while generation is still running.

Both reproduce stock sampling (temperature, top-k, repetition penalty, suppressed tokens,
minimum length); anything they don't cover falls back to the stock code.
"""
import functools
import queue
import threading
from types import SimpleNamespace

import numpy as np
import torch

SR = 24000
SAMPLES_PER_FRAME = 1920  # 24 kHz / 12.5 frames per second
# Frames of left context when decoding a chunk. The codec decoder's attention looks back 72 frames;
# with less, chunks drift from a one-shot decode (25 frames: 17 dB apart; 72: 39 dB, bf16 noise).
DECODE_CONTEXT = 72
# The decoder's upsampling convolutions only look back a few frames (8 matches a full decode)
CONV_CONTEXT = 8


def _sample(logits: torch.Tensor, do_sample: bool, top_k: int, temperature: float) -> torch.Tensor:
    """Same distribution as HF's temperature + top-k sampling, but with no CPU sync
    (Gumbel-max instead of multinomial), so it can live inside a CUDA graph."""
    if not do_sample:
        return logits.argmax(-1)
    logits = logits / temperature
    if top_k:
        logits, idx = logits.topk(top_k, dim=-1)
    gumbel = -torch.log(-torch.log(torch.rand_like(logits).clamp_(1e-10, 1 - 1e-7)))
    choice = (logits + gumbel).argmax(-1, keepdim=True)
    return (idx.gather(-1, choice) if top_k else choice).squeeze(-1)


def _capture(run):
    """Warm `run` up on a side stream, then record it as a CUDA graph. Returns (graph, outputs)."""
    side = torch.cuda.Stream()
    side.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(side):
        run()  # allocates cuBLAS workspaces etc. outside the capture
    torch.cuda.current_stream().wait_stream(side)
    graph = torch.cuda.CUDAGraph()
    # thread_local: stream() decodes audio on another thread while this one may be capturing
    with torch.cuda.graph(graph, capture_error_mode="thread_local"):
        out = run()
    return graph, out


class FastCodePredictor:
    """Drop-in replacement for talker.code_predictor.generate()."""

    def __init__(self, talker):
        self.cp = talker.code_predictor
        self.original = self.cp.generate
        self.graphs = {}

    def run(self, embeds, steps, do_sample, top_k, temperature):
        cp = self.cp
        seq, codes = embeds, []
        for step in range(steps):
            # The sequence is at most 17 long, so recomputing it beats managing a KV cache
            hidden = cp.model(inputs_embeds=cp.small_to_mtp_projection(seq), use_cache=False).last_hidden_state[:, -1]
            token = _sample(cp.lm_head[step](hidden).float(), do_sample, top_k, temperature)
            codes.append(token)
            if step + 1 < steps:
                seq = torch.cat([seq, cp.model.codec_embedding[step](token)[:, None]], dim=1)
        return torch.stack(codes, dim=1)

    def generate(self, inputs_embeds, max_new_tokens, do_sample=True, top_p=1.0, top_k=50, temperature=1.0, **kwargs):
        if (top_p is not None and top_p < 1.0) or not inputs_embeds.is_cuda:
            return self.original(inputs_embeds=inputs_embeds, max_new_tokens=max_new_tokens, do_sample=do_sample,
                                 top_p=top_p, top_k=top_k, temperature=temperature, **kwargs)
        key = (tuple(inputs_embeds.shape), inputs_embeds.dtype, max_new_tokens, bool(do_sample),
               int(top_k or 0), float(temperature))
        if key not in self.graphs:
            static_in = inputs_embeds.clone()
            graph, out = _capture(lambda: self.run(static_in, max_new_tokens, bool(do_sample), int(top_k or 0),
                                                   float(temperature)))
            self.graphs[key] = (static_in, graph, out)
        static_in, graph, out = self.graphs[key]
        static_in.copy_(inputs_embeds)
        graph.replay()
        return SimpleNamespace(sequences=out.clone())


class FastTalker:
    """Drop-in replacement for talker.generate() for one text at a time (what the live mode
    uses); batches and unusual settings go to the stock loop."""

    MAX_LEN = 2048  # prompt + generated frames; a 250-character chunk is ~300 frames

    def __init__(self, tts, predictor: FastCodePredictor):
        self.talker = tts.model.talker
        self.predictor = predictor
        self.original = self.talker.generate
        self.on_frame = None  # set by stream() to receive each frame's 16 codes as they're made
        self.state = None
        self.graph = None
        self.graph_key = None

    def _allocate(self, like: torch.Tensor):
        from transformers.cache_utils import StaticCache
        cfg = self.talker.config
        dev, dt = like.device, like.dtype
        self.state = SimpleNamespace(
            cache=StaticCache(config=cfg, max_cache_len=self.MAX_LEN),
            mask=torch.full((1, 1, 1, self.MAX_LEN), torch.finfo(dt).min, device=dev, dtype=dt),
            token=torch.zeros(1, 1, dtype=torch.long, device=dev),
            hidden=torch.zeros(1, 1, cfg.hidden_size, device=dev, dtype=dt),
            text=torch.zeros(1, 1, cfg.hidden_size, device=dev, dtype=dt),
            position=torch.zeros(1, dtype=torch.long, device=dev),
            seen=torch.zeros(1, cfg.vocab_size, dtype=torch.bool, device=dev),
            eos_bias=torch.zeros(1, device=dev),
            suppress=torch.zeros(cfg.vocab_size, device=dev),
        )

    def _pick(self, logits, s, settings):
        """Stock logits processing (repetition penalty, suppressed tokens, min length) + sampling."""
        do_sample, top_k, temperature, penalty, eos = settings[:5]
        logits = torch.where(s.seen, torch.where(logits > 0, logits / penalty, logits * penalty), logits)
        logits = logits + s.suppress
        logits[:, eos] += s.eos_bias
        token = _sample(logits, do_sample, top_k, temperature)
        s.seen.scatter_(1, token[:, None], True)
        return token

    def _step(self, settings):
        """One frame: fill in the frame's codes for the current token, then advance the talker."""
        s, talker = self.state, self.talker
        sub_sample, sub_top_k, sub_temperature = settings[5:]
        token_embed = talker.get_input_embeddings()(s.token)
        codes = self.predictor.run(torch.cat([s.hidden, token_embed], dim=1), 15, sub_sample, sub_top_k, sub_temperature)
        frame = torch.cat([s.token, codes], dim=1)
        embeds = talker.code_predictor.get_input_embeddings()
        x = token_embed + sum(embeds[i](codes[:, i:i + 1]) for i in range(15)) + s.text
        s.mask.index_fill_(-1, s.position, 0.0)
        hidden = talker.model(inputs_embeds=x, attention_mask=s.mask, past_key_values=s.cache,
                              cache_position=s.position, use_cache=True).last_hidden_state
        token = self._pick(talker.codec_head(hidden[:, -1]).float(), s, settings)
        s.token.copy_(token[:, None])
        s.hidden.copy_(hidden)
        s.position.add_(1)
        return frame

    def generate(self, inputs_embeds, attention_mask, trailing_text_hidden, tts_pad_embed, max_new_tokens=2048,
                 min_new_tokens=2, do_sample=True, top_k=50, top_p=1.0, temperature=0.9, subtalker_dosample=True,
                 subtalker_top_k=50, subtalker_top_p=1.0, subtalker_temperature=0.9, eos_token_id=None,
                 repetition_penalty=1.05, suppress_tokens=(), **kwargs):
        prompt_len = inputs_embeds.shape[1]
        if (inputs_embeds.shape[0] != 1 or top_p < 1.0 or subtalker_top_p < 1.0 or min_new_tokens > 2
                or prompt_len > self.MAX_LEN - 64):
            return self.original(inputs_embeds=inputs_embeds, attention_mask=attention_mask,
                                 trailing_text_hidden=trailing_text_hidden, tts_pad_embed=tts_pad_embed,
                                 max_new_tokens=max_new_tokens, min_new_tokens=min_new_tokens, do_sample=do_sample,
                                 top_k=top_k, top_p=top_p, temperature=temperature,
                                 subtalker_dosample=subtalker_dosample, subtalker_top_k=subtalker_top_k,
                                 subtalker_top_p=subtalker_top_p, subtalker_temperature=subtalker_temperature,
                                 eos_token_id=eos_token_id, repetition_penalty=repetition_penalty,
                                 suppress_tokens=suppress_tokens, **kwargs)
        talker = self.talker
        if self.state is None:
            self._allocate(inputs_embeds)
        s = self.state
        settings = (bool(do_sample), int(top_k or 0), float(temperature), float(repetition_penalty), int(eos_token_id),
                    bool(subtalker_dosample), int(subtalker_top_k or 0), float(subtalker_temperature))
        dt, dev = inputs_embeds.dtype, inputs_embeds.device
        low = torch.finfo(dt).min

        # Prefill: the whole prompt at once, eagerly
        s.suppress.zero_()
        s.suppress[list(suppress_tokens)] = float("-inf")
        s.seen.zero_()
        s.eos_bias.fill_(float("-inf"))  # min_new_tokens=2: no stop on the first two tokens
        s.mask.fill_(low)
        s.mask[..., :prompt_len] = 0.0
        prefill_mask = torch.full((prompt_len, self.MAX_LEN), low, device=dev, dtype=dt).triu_(1)[None, None]
        hidden = talker.model(inputs_embeds=inputs_embeds, attention_mask=prefill_mask, past_key_values=s.cache,
                              cache_position=torch.arange(prompt_len, device=dev), use_cache=True).last_hidden_state
        s.token.copy_(self._pick(talker.codec_head(hidden[:, -1]).float(), s, settings)[:, None])
        s.hidden.copy_(hidden[:, -1:])
        s.position.fill_(prompt_len)
        steps = [((hidden[:, -1:],), None)]

        if self.graph is None or self.graph_key != settings:
            saved = [t.clone() for t in (s.token, s.hidden, s.position, s.seen, s.mask)]
            s.text.copy_(tts_pad_embed)
            self.graph, self.frame = _capture(lambda: self._step(settings))
            self.graph_key = settings
            for t, v in zip((s.token, s.hidden, s.position, s.seen, s.mask), saved):
                t.copy_(v)

        eos = settings[4]
        for step in range(min(max_new_tokens, self.MAX_LEN - prompt_len) - 1):
            s.text.copy_(trailing_text_hidden[:, step:step + 1] if step < trailing_text_hidden.shape[1] else tts_pad_embed)
            if step == 1:
                s.eos_bias.zero_()
            self.graph.replay()
            frame = self.frame.clone()
            steps.append(((s.hidden.clone(),), frame))
            if self.on_frame is not None:
                self.on_frame(frame[0])
            if int(s.token) == eos:  # the next token ends the speech
                break
        return SimpleNamespace(hidden_states=steps)


def speed_up(tts, temperature: float = 0.9, top_k: int = 50):
    """Patch a loaded Qwen3TTSModel in place to use the fast loops, and record the code
    predictor's single-sentence graph now so the first request doesn't pay for it."""
    talker = tts.model.talker
    if getattr(talker, "fast", None) is None:
        predictor = FastCodePredictor(talker)
        talker.code_predictor.generate = predictor.generate
        talker.fast = FastTalker(tts, predictor)
        talker.generate = talker.fast.generate
        example = torch.zeros(1, 2, talker.config.hidden_size, device=talker.device, dtype=talker.dtype)
        with torch.no_grad():
            predictor.generate(inputs_embeds=example, max_new_tokens=talker.config.num_code_groups - 1,
                               do_sample=True, top_p=1.0, top_k=top_k, temperature=temperature)
    return tts


def decode_tail(tts, codes: torch.Tensor, new: int) -> np.ndarray:
    """Audio for the last `new` frames of `codes` (T x 16). The decoder's transformer sees the whole
    window; its expensive upsampling convolutions run only on the new frames plus CONV_CONTEXT."""
    dec = tts.model.speech_tokenizer.model.decoder
    with torch.no_grad():
        hidden = dec.quantizer.decode(codes.T[None])
        hidden = dec.pre_conv(hidden).transpose(1, 2)
        hidden = dec.pre_transformer(inputs_embeds=hidden).last_hidden_state.permute(0, 2, 1)
        hidden = hidden[..., -min(hidden.shape[-1], new + CONV_CONTEXT):]
        for blocks in dec.upsample:
            for block in blocks:
                hidden = block(hidden)
        wav = hidden
        for block in dec.decoder:
            wav = block(wav)
    return wav.clamp(-1, 1).float()[0, 0, -new * SAMPLES_PER_FRAME:].cpu().numpy()


class Cancelled(Exception):
    """Raised inside generation to stop it once stream()'s cancel event is set."""


def stream(tts, generate, prefix_codes: torch.Tensor | None = None, chunk_frames: tuple[int, ...] = (3, 4, 6, 8),
           cancel: threading.Event | None = None):
    """Run `generate()` (a call to one of tts's generate_* methods for a single text) in the
    background and yield float32 audio chunks at 24 kHz as frames come out.

    chunk_frames: sizes of successive chunks (the last repeats). They start small for a quick
    first sound and grow so each is ready before the audio already handed out runs dry.

    prefix_codes: reference codes of an instant-clone prompt. They are decoded as left context
    (and not output), the way qwen_tts decodes voice-clone results.

    cancel: set it from another thread to stop generating partway; the stream then just ends."""
    talker = tts.model.talker
    eos = tts.model.config.talker_config.codec_eos_token_id
    frames: queue.Queue = queue.Queue()
    original_forward = talker.forward
    failure = []

    def emit(frame):
        if cancel is not None and cancel.is_set():
            raise Cancelled
        frames.put(frame)

    @functools.wraps(original_forward)  # generate() validates its kwargs against forward's signature
    def capture_forward(*args, **kwargs):  # frames from the stock loop (used for batches)
        out = original_forward(*args, **kwargs)
        codes = out.hidden_states[1]
        if codes is not None:
            emit(codes[0].detach().clone())
        return out

    def worker():
        try:
            generate()
        except BaseException as e:  # surfaced in the consumer
            failure.append(e)
        finally:
            frames.put(None)

    fast = getattr(talker, "fast", None)
    talker.forward = capture_forward
    if fast is not None:
        fast.on_frame = emit
    thread = threading.Thread(target=worker, daemon=True)
    thread.start()
    try:
        codes = list(prefix_codes.to(torch.long)) if prefix_codes is not None else []
        done = len(codes)  # frames already turned into audio (or only used as context)
        emitted = 0
        finished = False
        while not finished:
            item = frames.get()
            if item is None or int(item[0]) == eos:
                finished = True
            else:
                codes.append(item.to(torch.long))
            ready = len(codes) - done
            target = chunk_frames[min(emitted, len(chunk_frames) - 1)]
            if ready and (finished or ready >= target):
                window = torch.stack(codes[max(0, done - DECODE_CONTEXT):])
                yield decode_tail(tts, window, ready)
                done = len(codes)
                emitted += 1
        thread.join()
        if failure and not isinstance(failure[0], Cancelled):
            raise failure[0]
    finally:
        if thread.is_alive():
            thread.join()
        talker.forward = original_forward
        if fast is not None:
            fast.on_frame = None
