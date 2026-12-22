#!/usr/bin/env python3
#
# CommonVoice multilingual decoding script (derived from decode_wds.py).
#
# Decodes a mixed-language ATDataloader manifest (e.g. the CommonVoice test
# set) and reports:
#   - WER per language (grouped by the raw `lang` field of the manifest)
#   - overall mixed-unit error rate
#   - a dedicated summary for every language with a BPE <lang_xx> token
#   - LID accuracy, per language, plus macro / utterance-weighted averages
#     restricted to the languages with a dedicated <lang_xx> BPE token,
#     and a confusion matrix over the top-N
#     languages (both LID sources are recorded when available):
#       seq  : the lang token emitted in the CTC/RNNT sequence
#              (requires use_lid=1 and lang_in_sequence=1)
#       head : an independent LID classification head
#              (requires use_lid=1 and use_lid_head=1)
#
# Usage:
#
#   ./zapformer/decode_cv.py \
#     --epoch 30 \
#     --avg 15 \
#     --use-averaged-model 1 \
#     --exp-dir exp/zapformer/exp-cv_lid \
#     --bpe-model data/commonvoice/bpes/merged/8722.vocab \
#     --decoding-method rnnt-greedy-search \
#     --use-lid 1 \
#     --use-lid-head 1 \
#     --lang-mode auto \
#     --test-sets cv_test,data/commonvoice/tars/test/data.lst
#
# Change ``--lang-mode auto`` to ``--lang-mode oracle`` to condition each
# utterance on its annotated language.
#
# Each item of --test-sets is an ATDataloader manifest (e.g. a .lst file),
# optionally prefixed with a test name as "name,manifest_path".
#
# Language conditioning is selected with --lang-mode:
#   auto   : inject <lang_auto> for every utterance (normal LID evaluation)
#   oracle : inject each utterance's annotated language (oracle ASR evaluation)
#
# The LID head is decoded whenever --use-lid-head=1. Its prediction and
# accuracy are reported in both modes; note that oracle conditioning leaks the
# reference language into the encoder, so oracle-mode LID accuracy is not a
# fair language-identification result.
#

import argparse
import logging
import math
import re
import unicodedata
from collections import defaultdict
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import torch
import torch.nn as nn
from atdataset import ATDataloader, Fbank
from beam_search import greedy_search_batch, modified_beam_search
from decode_wds import (
    ALLOWED_METHODS,
    LOG_EPS,
    _load_checkpoint,
    asr_text_post_processing,
    decode_filter_func,
    tokenize_by_cjk_char,
)
from icefall.decode import ctc_greedy_search, ctc_prefix_beam_search
from icefall.utils import (
    AttributeDict,
    setup_logger,
    store_transcripts,
    str2bool,
    write_error_stats,
)
from ssentencepiece import Ssentencepiece
from train_wds import add_model_arguments, get_model, get_params


def get_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        formatter_class=argparse.ArgumentDefaultsHelpFormatter
    )

    parser.add_argument("--epoch", type=int, default=30)
    parser.add_argument("--iter", type=int, default=0)
    parser.add_argument("--avg", type=int, default=15)
    parser.add_argument("--use-averaged-model", type=str2bool, default=True)

    parser.add_argument("--exp-dir", type=str, default="zapformer/exp")
    parser.add_argument("--bpe-model", type=str, default="data/lang_bpe_500/bpe.model")

    parser.add_argument(
        "--decoding-method",
        type=str,
        default="rnnt-greedy-search",
        choices=sorted(ALLOWED_METHODS),
        help="Choose between rnnt or ctc decoding variants",
    )

    parser.add_argument(
        "--beam-size",
        type=int,
        default=4,
        help="Beam size used by rnnt modified beam search and ctc prefix beam search",
    )

    parser.add_argument(
        "--max-sym-per-frame",
        type=int,
        default=1,
        help="Maximum symbols per frame for rnnt greedy search",
    )

    parser.add_argument(
        "--test-sets",
        type=str,
        nargs="+",
        default=[],
        help="A list of ATDataloader test manifest files (e.g. .lst files). "
        "Each item can optionally be prefixed with a test name as "
        "'test_name,manifest_path'. "
        "Example: --test-sets cv_test,data/commonvoice/tars/test/data.lst",
    )

    parser.add_argument(
        "--max-duration",
        type=float,
        default=300.0,
        help="Maximum duration (in seconds) of each batch during decoding.",
    )

    parser.add_argument(
        "--max-samples",
        type=int,
        default=10000,
        help="Maximum number of samples in each batch during decoding.",
    )

    parser.add_argument(
        "--seed",
        type=int,
        default=42,
        help="The seed for the dataloader, for reproducibility.",
    )

    parser.add_argument(
        "--sample-rate",
        type=int,
        default=16000,
        help="Sample rate of the audio.",
    )

    parser.add_argument(
        "--lang-mode",
        type=str,
        default="auto",
        choices=("auto", "oracle"),
        help="Language conditioning used during ASR decoding. 'auto' injects "
        "<lang_auto> for every utterance. 'oracle' injects each utterance's "
        "annotated language from batch['lang'].",
    )

    parser.add_argument(
        "--lang",
        type=str,
        default="",
        help="Deprecated fixed-language override for debugging, e.g. 'en'. "
        "When non-empty, it overrides --lang-mode and injects the same "
        "language into every utterance.",
    )

    parser.add_argument(
        "--lid-auto-inject",
        type=str2bool,
        default=False,
        help="Predict language from the configured shallow LID stacks. In auto "
        "mode, use that prediction for later language-injection stacks; in "
        "oracle mode, keep the annotated language and warn on mismatches.",
    )

    parser.add_argument(
        "--cer-langs",
        type=str,
        default="th,lo",
        help="Comma-separated non-CJK language codes conventionally scored "
        "with CER because whitespace does not provide reliable word boundaries. "
        "Whitespace is removed and each Unicode code point is one scoring unit. "
        "CJK/Japanese/Korean languages continue to use tokenize_by_cjk_char; "
        "all remaining languages use whitespace-based WER.",
    )

    parser.add_argument(
        "--lid-confusion-top-n",
        type=int,
        default=50,
        help="Number of top languages (by utterance count) to include in the "
        "LID confusion matrix. Predictions outside the top-N are merged "
        "into an 'OOR' column.",
    )

    parser.add_argument(
        "--context-size",
        type=int,
        default=2,
        help="The context size in the decoder. 1 means bigram; 2 means tri-gram",
    )

    add_model_arguments(parser)
    return parser


def _get_cer_langs(params: AttributeDict) -> set:
    """Return language codes conventionally scored at character level."""
    return {lang.strip() for lang in params.cer_langs.split(",") if lang.strip()}


def tokenize_for_scoring(text: str, lang: str, cer_langs: set) -> List[str]:
    """Tokenize normalized text with the conventional metric for ``lang``.

    CER languages are compared as Unicode code points after removing all
    whitespace. Other languages retain the whitespace/CJK tokenization used by
    the original decoder and are reported as WER.
    """
    if lang in cer_langs:
        return list(re.sub(r"\s+", "", text))
    return tokenize_by_cjk_char(text)


def get_head_langs_from_vocab(sp: Ssentencepiece) -> List[str]:
    """Return languages with dedicated ``<lang_xx>`` tokens, in vocab order.

    ``<lang_auto>`` and ``<lang_other>`` delimit the contiguous language-token
    block but are not real head languages, so both are excluded. If the BPE has
    no such block (e.g. a non-LID legacy vocabulary), return an empty list.
    """
    unk_id = sp.piece_to_id("<unk>")
    lang_auto_id = sp.piece_to_id("<lang_auto>")
    lang_other_id = sp.piece_to_id("<lang_other>")
    if (
        lang_auto_id == unk_id
        or lang_other_id == unk_id
        or lang_other_id <= lang_auto_id
    ):
        return []

    langs = []
    for token_id in range(lang_auto_id + 1, lang_other_id):
        piece = sp.id_to_piece(token_id)
        if not (piece.startswith("<lang_") and piece.endswith(">")):
            raise ValueError(
                "Language-token block is not contiguous: expected <lang_..> "
                f"at token id {token_id}, got {piece!r}"
            )
        langs.append(piece[len("<lang_") : -1])
    return langs


def setup_lang_maps(params: AttributeDict, sp: Ssentencepiece) -> None:
    """Read the lang token block from the BPE vocab.

    The vocab must carry a contiguous block: <lang_auto>, <lang_xx>...,
    <lang_other>. Injection ids are ``bpe_token_id - lang_auto_id``, so
    ``<lang_auto>`` -> 0, head langs -> 1..N, ``<lang_other>`` -> N+1.
    """
    params.unk_id = sp.piece_to_id("<unk>")
    params.sp_str = params.bpe_model  # for logging; sp itself is not JSONable
    lang_auto_id = sp.piece_to_id("<lang_auto>")
    lang_other_id = sp.piece_to_id("<lang_other>")
    assert lang_auto_id != params.unk_id, "<lang_auto> not found in BPE vocab"
    assert lang_other_id != params.unk_id, "<lang_other> not found in BPE vocab"
    assert lang_other_id > lang_auto_id, (
        f"expect <lang_auto> before <lang_other>, got ids "
        f"{lang_auto_id} and {lang_other_id}"
    )
    params.lang_auto_id = lang_auto_id
    params.lang_other_id = lang_other_id
    params.num_langs = lang_other_id - lang_auto_id
    params.num_inject_langs = params.num_langs + 1

    # inject id -> language name (e.g. 0 -> "auto", 1 -> "ca", ..., N+1 -> "other")
    names = []
    for i in range(params.num_inject_langs):
        piece = sp.id_to_piece(lang_auto_id + i)
        assert piece.startswith("<lang_") and piece.endswith(">"), (
            f"expect a <lang_..> token at id {lang_auto_id + i}, got {piece}"
        )
        names.append(piece[len("<lang_") : -1])
    params.inject_id_to_name = names

    logging.info(
        f"LID: <lang_auto>={lang_auto_id}, <lang_other>={lang_other_id}, "
        f"num_langs={params.num_langs}, num_inject_langs={params.num_inject_langs}"
    )


def gt_inject_id(params: AttributeDict, lang_raw: str, sp: Ssentencepiece) -> int:
    """Map a raw manifest language code to its injection id.

    Long-tail codes without a dedicated BPE token fall back to
    ``<lang_other>``, mirroring ``train_wds._lang_token_id``.
    """
    tok = sp.piece_to_id(f"<lang_{lang_raw}>")
    if tok == params.unk_id:
        tok = params.lang_other_id
    return tok - params.lang_auto_id


def _get_decode_lang_ids(
    params: AttributeDict, sp: Ssentencepiece, batch: dict, device
) -> torch.Tensor:
    """Build per-utterance language injection ids for decoding.

    ``--lang-mode auto`` injects ``<lang_auto>`` (id 0) for every utterance.
    ``--lang-mode oracle`` maps each value in ``batch['lang']`` to its language
    token, falling back to ``<lang_other>`` for long-tail languages. A non-empty
    legacy ``--lang`` value overrides both modes and injects one fixed language.
    """
    n = batch["feature"].size(0)
    if params.lang:
        inject_id = gt_inject_id(params, params.lang, sp)
        inject_ids = [inject_id] * n
    elif params.lang_mode == "oracle":
        if "lang" not in batch:
            raise ValueError(
                "--lang-mode oracle requires every decoded sample to contain "
                "the manifest field 'lang', but batch['lang'] is missing"
            )
        langs = batch["lang"]
        if len(langs) != n:
            raise ValueError(
                f"batch['lang'] has {len(langs)} items, expected batch size {n}"
            )
        inject_ids = [gt_inject_id(params, lang, sp) for lang in langs]
    else:
        assert params.lang_mode == "auto"
        inject_ids = [0] * n
    return torch.tensor(inject_ids, dtype=torch.long, device=device)


def _split_lang_token(params: AttributeDict, hyp_tokens: List[List[int]]):
    """Strip leading/trailing lang token from each hyp.

    A token is a lang token iff its id lies in ``[lang_auto_id, lang_other_id]``.
    Returns (text_tokens, lang_inject_ids) where lang_inject_ids is the
    injection id (``tok_id - lang_auto_id``) per utterance, or None.
    """
    lo, hi, base = params.lang_auto_id, params.lang_other_id, params.lang_auto_id
    texts = []
    langs = []
    for toks in hyp_tokens:
        toks = list(toks)
        lang_id = None
        if toks and lo <= toks[0] <= hi:
            lang_id = toks[0] - base
            toks = toks[1:]
        elif toks and lo <= toks[-1] <= hi:
            lang_id = toks[-1] - base
            toks = toks[:-1]
        texts.append(toks)
        langs.append(lang_id)
    return texts, langs


def _lid_head_predict(
    model: nn.Module,
    intermediate: List[torch.Tensor],
    intermediate_lens: List[torch.Tensor],
    stack_indices: Optional[Tuple[int, ...]] = None,
) -> torch.Tensor:
    """Predict language injection IDs from configured encoder embeddings."""
    return model.lid_logits(intermediate, intermediate_lens, stack_indices)


def _make_stack_callback(params: AttributeDict, model: nn.Module, lang_ids):
    if not params.lid_auto_inject or not params.use_lid or not params.use_lid_head:
        return None

    lid_stacks = tuple(model.lid_stacks)
    num_stacks = len(model.encoder.downsampling_factor)
    inject_stacks = tuple(
        int(s.strip()) for s in params.lang_inject_stacks.split(",") if s.strip()
    )
    if any(stack < 0 or stack >= num_stacks for stack in inject_stacks):
        raise ValueError(f"Invalid --lang-inject-stacks: {inject_stacks}")
    predict_after = max(lid_stacks)
    if (
        params.lang_mode == "auto"
        and not params.lang
        and inject_stacks
        and min(inject_stacks) <= predict_after
    ):
        raise ValueError(
            "Auto LID injection requires the first lang-inject-stack to be "
            f"deeper than the last LID stack (LID={lid_stacks}, "
            f"injection={inject_stacks})"
        )

    requested_ids = lang_ids.clone()

    def callback(stack_idx, intermediate, intermediate_lens):
        if stack_idx != predict_after:
            return None

        logits = _lid_head_predict(model, intermediate, intermediate_lens, lid_stacks)
        logits[:, 0] = -torch.inf
        pred_ids = logits.argmax(dim=-1)
        if params.lang_mode == "auto" and not params.lang:
            lang_ids.copy_(pred_ids)
            return model.lang_embedding(lang_ids)

        mismatch = pred_ids != requested_ids
        if mismatch.any():
            logging.warning(
                "LID prediction disagrees with requested language for %d/%d "
                "utterances (predicted IDs=%s, requested IDs=%s)",
                int(mismatch.sum().item()),
                int(mismatch.numel()),
                pred_ids[mismatch].tolist(),
                requested_ids[mismatch].tolist(),
            )
        return None

    return callback


def _collect_lid_preds(
    params: AttributeDict,
    model: nn.Module,
    intermediate: List[torch.Tensor],
    intermediate_lens: List[torch.Tensor],
    hyp_tokens: List[List[int]],
) -> Tuple[List[List[int]], Dict[str, List[Optional[int]]]]:
    """Return (text_tokens, {source: pred_inject_id per utt}).

    Sources: "seq" (lang token in the decoded sequence) and "head" (the LID
    classification head). A prediction is None when the source is disabled or
    no lang token was emitted.
    """
    n = len(hyp_tokens)
    lid_preds: Dict[str, List[Optional[int]]] = {}

    if params.use_lid and params.lang_in_sequence:
        text_tokens, seq_langs = _split_lang_token(params, hyp_tokens)
        lid_preds["seq"] = seq_langs
    else:
        text_tokens = [list(t) for t in hyp_tokens]

    if params.use_lid and params.use_lid_head:
        # _lid_head_predict returns one logit vector per utterance. Convert the
        # argmax IDs to Python ints before storing them; downstream code uses
        # these IDs to index the BPE language-name list and compare with gold.
        head_logits = _lid_head_predict(model, intermediate, intermediate_lens)
        lid_preds["head"] = head_logits.argmax(dim=-1).tolist()
    else:
        lid_preds["head"] = [None] * n

    if "seq" not in lid_preds:
        lid_preds["seq"] = [None] * n
    return text_tokens, lid_preds


def decode_batch_rnnt(
    params: AttributeDict,
    model: nn.Module,
    sp: Ssentencepiece,
    batch: dict,
):
    device = next(model.parameters()).device
    features = batch["feature"]
    # at entry, features is (N, T, C)
    assert features.ndim == 3
    features = features.to(device)
    feature_lens = batch["feature_lens"].to(device)

    if params.causal:
        pad_len = 30
        feature_lens = feature_lens + pad_len
        features = torch.nn.functional.pad(
            features, pad=(0, 0, 0, pad_len), value=LOG_EPS
        )

    lang_ids = _get_decode_lang_ids(params, sp, batch, device) if params.use_lid else None
    stack_callback = _make_stack_callback(params, model, lang_ids)
    encoder_result = model.forward_encoder(
        features,
        feature_lens,
        lang_ids=lang_ids,
        return_intermediate=params.use_lid and params.use_lid_head,
        stack_callback=stack_callback,
        stack_callback_idx=max(model.lid_stacks) if stack_callback is not None else None,
    )
    if params.use_lid and params.use_lid_head:
        encoder_out, encoder_out_lens, intermediate, intermediate_lens = encoder_result
    else:
        encoder_out, encoder_out_lens = encoder_result
        intermediate, intermediate_lens = [], []

    if params.decoding_method == "rnnt-greedy-search":
        hyp_tokens = greedy_search_batch(
            model=model, encoder_out=encoder_out, encoder_out_lens=encoder_out_lens
        )
    else:
        assert params.decoding_method == "rnnt-modified-beam-search"
        hyp_tokens = modified_beam_search(
            model=model,
            encoder_out=encoder_out,
            encoder_out_lens=encoder_out_lens,
            beam=params.beam_size,
        )

    text_tokens, lid_preds = _collect_lid_preds(
        params, model, intermediate, intermediate_lens, hyp_tokens
    )
    hyps = [sp.decode(toks).split() for toks in text_tokens]
    return hyps, lid_preds


def decode_batch_ctc(
    params: AttributeDict,
    model: nn.Module,
    sp: Ssentencepiece,
    batch: dict,
):
    device = next(model.parameters()).device
    features = batch["feature"]
    # at entry, features is (N, T, C)
    assert features.ndim == 3
    features = features.to(device)
    feature_lens = batch["feature_lens"].to(device)

    if params.causal:
        pad_len = 30
        feature_lens = feature_lens + pad_len
        features = torch.nn.functional.pad(
            features, pad=(0, 0, 0, pad_len), value=LOG_EPS
        )

    lang_ids = _get_decode_lang_ids(params, sp, batch, device) if params.use_lid else None
    stack_callback = _make_stack_callback(params, model, lang_ids)
    encoder_result = model.forward_encoder(
        features,
        feature_lens,
        lang_ids=lang_ids,
        return_intermediate=params.use_lid and params.use_lid_head,
        stack_callback=stack_callback,
        stack_callback_idx=max(model.lid_stacks) if stack_callback is not None else None,
    )
    if params.use_lid and params.use_lid_head:
        encoder_out, encoder_out_lens, intermediate, intermediate_lens = encoder_result
    else:
        encoder_out, encoder_out_lens = encoder_result
        intermediate, intermediate_lens = [], []
    ctc_output = model.ctc_output(encoder_out)

    if params.decoding_method == "ctc-greedy-search":
        token_ids = ctc_greedy_search(
            ctc_output=ctc_output,
            encoder_out_lens=encoder_out_lens,
            blank_id=params.blank_id,
        )
    else:
        assert params.decoding_method == "ctc-prefix-beam-search"
        token_ids = ctc_prefix_beam_search(
            ctc_output=ctc_output,
            encoder_out_lens=encoder_out_lens,
            beam=params.beam_size,
            blank_id=params.blank_id,
        )

    text_tokens, lid_preds = _collect_lid_preds(
        params, model, intermediate, intermediate_lens, token_ids
    )
    hyps = [sp.decode(toks).split() for toks in text_tokens]
    return hyps, lid_preds


def decode_dataset(
    dl: torch.utils.data.DataLoader,
    params: AttributeDict,
    model: nn.Module,
    sp: Ssentencepiece,
    decode_fn,
) -> Tuple[
    List[Tuple[str, List[str], List[str]]],
    Dict[str, List[Tuple[str, List[str], List[str]]]],
    List[Tuple[str, str, int, Optional[int], Optional[int]]],
]:
    """Decode one test set.

    Returns:
      results_all: (cut_id, ref_words, hyp_words) for all utterances
      results_by_lang: same tuples grouped by the raw manifest lang code
      lid_records: (cut_id, gt_raw, gt_inject_id, seq_pred, head_pred)
    """
    num_cuts = 0
    try:
        num_batches = len(dl)
    except TypeError:
        num_batches = "?"

    results_all = []
    results_by_lang = defaultdict(list)
    lid_records = []
    log_interval = 20
    cer_langs = _get_cer_langs(params)

    for batch_idx, batch in enumerate(dl):
        texts = batch["text"]
        cut_ids = batch.get("ids", list(range(len(texts))))
        # The `lang` field is dropped by ATDataloader if any sample in the
        # batch lacks it; fall back to "unknown".
        langs = batch.get("lang", ["unknown"] * len(texts))

        hyps, lid_preds = decode_fn(params=params, model=model, sp=sp, batch=batch)
        assert len(hyps) == len(texts)

        for i, (cut_id, hyp_words, ref_text) in enumerate(zip(cut_ids, hyps, texts)):
            gt_raw = langs[i] if i < len(langs) else "unknown"

            ref_words = unicodedata.normalize(
                "NFC", asr_text_post_processing(ref_text.strip())
            )
            hyp_words = unicodedata.normalize(
                "NFC", asr_text_post_processing(" ".join(hyp_words).strip())
            )

            ref_words = re.sub(r"[,\.?!\"，。？！“”：:、<>《》\[\]{}【】;；]", "", ref_words)
            hyp_words = re.sub(r"[,\.?!\"，。？！“”：:、<>《》\[\]{}【】;；]", "", hyp_words)
            ref_tok = tokenize_for_scoring(ref_words.lower(), gt_raw, cer_langs)
            hyp_tok = tokenize_for_scoring(hyp_words.lower(), gt_raw, cer_langs)

            results_all.append((cut_id, ref_tok, hyp_tok))
            results_by_lang[gt_raw].append((cut_id, ref_tok, hyp_tok))

            if params.use_lid:
                gt_id = gt_inject_id(params, gt_raw, sp)
                lid_records.append(
                    (
                        cut_id,
                        gt_raw,
                        gt_id,
                        lid_preds["seq"][i],
                        lid_preds["head"][i],
                    )
                )

        num_cuts += len(texts)
        if batch_idx % log_interval == 0:
            batch_str = f"{batch_idx}/{num_batches}"
            logging.info(f"batch {batch_str}, cuts processed until now is {num_cuts}")

    return results_all, dict(results_by_lang), lid_records


def save_asr_output(
    params: AttributeDict,
    test_set_name: str,
    results_all: List[Tuple[str, List[str], List[str]]],
):
    recogs_filename = params.res_dir / f"recogs-{test_set_name}-{params.suffix}.txt"
    results = sorted(results_all)
    store_transcripts(filename=recogs_filename, texts=results)
    logging.info(f"The transcripts are stored in {recogs_filename}")


def save_wer_results(
    params: AttributeDict,
    test_set_name: str,
    results_all: List[Tuple[str, List[str], List[str]]],
    results_by_lang: Dict[str, List[Tuple[str, List[str], List[str]]]],
):
    """Write per-language errs files plus a WER summary table."""
    suffix = params.suffix
    cer_langs = _get_cer_langs(params)

    def _num_ref_words(results) -> int:
        return sum(len(ref) for _, ref, _ in results)

    # Overall error stats (same as decode_wds.py).
    overall_wer = None
    errs_filename = params.res_dir / f"errs-{test_set_name}-{suffix}.txt"
    with open(errs_filename, "w", encoding="utf8") as fd:
        if _num_ref_words(results_all) > 0:
            overall_wer = write_error_stats(
                fd, f"{test_set_name}", sorted(results_all), enable_log=True
            )
        else:
            print("no reference words", file=fd)
    logging.info(f"Wrote detailed error stats to {errs_filename}")

    # Per-language error stats using each language's conventional ASR metric.
    rows = []
    for lang in sorted(results_by_lang):
        results = results_by_lang[lang]
        num_utts = len(results)
        num_ref_units = _num_ref_words(results)
        error_rate = None
        metric = "CER" if lang in cer_langs else "WER"
        errs_filename = params.res_dir / f"errs-{test_set_name}-{lang}-{suffix}.txt"
        with open(errs_filename, "w", encoding="utf8") as fd:
            print(f"Metric: {metric}", file=fd)
            if num_ref_units > 0:
                error_rate = write_error_stats(
                    fd, f"{test_set_name}-{lang}", sorted(results), enable_log=False
                )
            else:
                print("no reference units", file=fd)
        rows.append((lang, num_utts, num_ref_units, metric, error_rate))

    # Summary table, sorted by utterance count. The overall row mixes word and
    # character units; per-language rows are the meaningful comparison metric.
    rows.sort(key=lambda r: -r[1])
    wer_filename = params.res_dir / f"wer-summary-{test_set_name}-{suffix}.txt"
    with open(wer_filename, "w", encoding="utf8") as fd:
        print("lang\tutt\tref_units\tmetric\terror_rate", file=fd)
        for lang, num_utts, num_ref_units, metric, error_rate in rows:
            rate_str = f"{error_rate:.2f}" if error_rate is not None else "nan"
            print(
                f"{lang}\t{num_utts}\t{num_ref_units}\t{metric}\t{rate_str}",
                file=fd,
            )
        overall_str = f"{overall_wer:.2f}" if overall_wer is not None else "nan"
        print(
            f"overall\t{len(results_all)}\t{_num_ref_words(results_all)}\t"
            f"mixed\t{overall_str}",
            file=fd,
        )
    logging.info(f"Wrote per-language ASR metric summary to {wer_filename}")
    logging.info(
        f"[{test_set_name}] overall mixed-unit error rate "
        f"{overall_wer:.2f} over {len(results_all)} utterances, "
        f"{len(rows)} languages"
    )
    for lang, num_utts, _, metric, error_rate in rows:
        rate_str = f"{error_rate:.2f}" if error_rate is not None else "nan"
        logging.info(
            f"[{test_set_name}] {lang} {metric}: {rate_str} ({num_utts} utts)"
        )
    return rows


def save_head_lang_results(
    params: AttributeDict,
    test_set_name: str,
    rows: List[Tuple[str, int, int, str, Optional[float]]],
) -> None:
    """Write a dedicated summary for languages with ``<lang_xx>`` tokens.

    The language list comes directly from the BPE vocabulary, not from a
    hard-coded top-N list. Languages absent from this test set remain in the
    table with zero utterances so coverage gaps are visible.
    """
    head_langs = params.head_langs
    if not head_langs:
        logging.warning(
            "BPE vocabulary has no <lang_auto>...<lang_other> block; "
            "skipping dedicated head-language summary."
        )
        return

    row_by_lang = {row[0]: row for row in rows}
    filename = (
        params.res_dir
        / f"head-lang-summary-{test_set_name}-{params.suffix}.txt"
    )
    covered = 0
    all_rates = []  # (error_rate, num_utts)
    metric_rates = defaultdict(list)  # metric -> [(error_rate, num_utts)]
    with open(filename, "w", encoding="utf8") as fd:
        print("vocab_rank\tlang\tutt\tref_units\tmetric\terror_rate", file=fd)
        for rank, lang in enumerate(head_langs, start=1):
            row = row_by_lang.get(lang)
            if row is None:
                print(f"{rank}\t{lang}\t0\t0\t-\tnan", file=fd)
                continue
            _, num_utts, num_ref_units, metric, error_rate = row
            covered += 1
            rate_str = f"{error_rate:.2f}" if error_rate is not None else "nan"
            print(
                f"{rank}\t{lang}\t{num_utts}\t{num_ref_units}\t"
                f"{metric}\t{rate_str}",
                file=fd,
            )
            if error_rate is not None and num_ref_units > 0 and num_utts > 0:
                all_rates.append((error_rate, num_utts))
                metric_rates[metric].append((error_rate, num_utts))

        print("", file=fd)
        print(f"head_langs_in_vocab\t{len(head_langs)}", file=fd)
        print(f"head_langs_covered\t{covered}", file=fd)
        print(f"head_langs_missing\t{len(head_langs) - covered}", file=fd)

        def _averages(rate_weights):
            if not rate_weights:
                return float("nan"), float("nan"), 0
            macro = sum(rate for rate, _ in rate_weights) / len(rate_weights)
            total_utts = sum(weight for _, weight in rate_weights)
            utt_weighted = (
                sum(rate * weight for rate, weight in rate_weights) / total_utts
            )
            return macro, utt_weighted, total_utts

        overall_macro, overall_utt_weighted, overall_utts = _averages(all_rates)
        print(
            f"overall_utt_weighted_average\t{overall_utts}\t"
            f"{overall_utt_weighted:.2f}",
            file=fd,
        )
        print(
            f"overall_macro_average\t{len(all_rates)}\t{overall_macro:.2f}",
            file=fd,
        )
        for metric in sorted(metric_rates):
            rates = metric_rates[metric]
            macro, utt_weighted, total_utts = _averages(rates)
            print(
                f"utt_weighted_average_{metric}\t{total_utts}\t"
                f"{utt_weighted:.2f}",
                file=fd,
            )
            print(f"macro_average_{metric}\t{len(rates)}\t{macro:.2f}", file=fd)

    logging.info(
        f"Wrote dedicated head-language summary to {filename}: "
        f"{covered}/{len(head_langs)} languages covered, "
        f"overall utt-weighted average {overall_utt_weighted:.2f}, "
        f"macro average {overall_macro:.2f}"
    )


def save_lid_results(
    params: AttributeDict,
    test_set_name: str,
    lid_records: List[Tuple[str, str, int, Optional[int], Optional[int]]],
):
    """Write per-utterance LID predictions and the LID summary."""
    names = params.inject_id_to_name
    suffix = params.suffix
    # Languages with a dedicated <lang_xx> BPE token; used for the head-lang
    # accuracy averages. May be empty for vocabularies without a lang block.
    head_langs = list(getattr(params, "head_langs", []) or [])
    head_lang_set = set(head_langs)

    available = []
    if any(r[3] is not None for r in lid_records):
        available.append("seq")
    if any(r[4] is not None for r in lid_records):
        available.append("head")
    if not available:
        logging.warning(
            "No LID predictions available (need lang_in_sequence and/or "
            "use_lid_head); skipping LID evaluation."
        )
        return

    # Per-utterance predictions.
    utt_filename = params.res_dir / f"lid-utt-{test_set_name}-{suffix}.txt"
    with open(utt_filename, "w", encoding="utf8") as fd:
        print("cut_id\tgt_raw\tgt\tseq\thead", file=fd)
        for cut_id, gt_raw, gt_id, seq_pred, head_pred in sorted(lid_records):
            seq_str = names[seq_pred] if seq_pred is not None else "-"
            head_str = names[head_pred] if head_pred is not None else "-"
            print(
                f"{cut_id}\t{gt_raw}\t{names[gt_id]}\t{seq_str}\t{head_str}",
                file=fd,
            )
    logging.info(f"Per-utterance LID predictions are stored in {utt_filename}")

    # Summary per source.
    summary_filename = params.res_dir / f"lid-summary-{test_set_name}-{suffix}.txt"
    with open(summary_filename, "w", encoding="utf8") as fd:
        for source, pred_idx in (("seq", 3), ("head", 4)):
            if source not in available:
                continue
            records = [r for r in lid_records if r[pred_idx] is not None]
            num_total = len(records)
            num_correct = sum(1 for r in records if r[pred_idx] == r[2])
            acc = 100.0 * num_correct / max(num_total, 1)
            print(f"== LID source: {source} ==", file=fd)
            print(
                f"overall accuracy: {acc:.2f} ({num_correct}/{num_total})",
                file=fd,
            )
            logging.info(
                f"[{test_set_name}] LID-{source} overall accuracy "
                f"{acc:.2f} ({num_correct}/{num_total})"
            )

            # Per-language accuracy, grouped by the raw manifest lang code.
            print("", file=fd)
            print("lang\tgt_token\tutt\tcorrect\tacc", file=fd)
            per_lang = defaultdict(lambda: [0, 0])
            for r in records:
                gt_raw, gt_id, pred = r[1], r[2], r[pred_idx]
                per_lang[(gt_raw, gt_id)][0] += 1
                if pred == gt_id:
                    per_lang[(gt_raw, gt_id)][1] += 1
            head_stats = []  # (gt_raw, num_utts, num_correct) for <lang_xx> langs
            for (gt_raw, gt_id), (n, c) in sorted(
                per_lang.items(), key=lambda kv: -kv[1][0]
            ):
                collapsed = (
                    " (collapsed to other)" if names[gt_id] == "other" else ""
                )
                print(
                    f"{gt_raw}{collapsed}\t{names[gt_id]}\t{n}\t{c}\t"
                    f"{100.0 * c / max(n, 1):.2f}",
                    file=fd,
                )
                logging.info(
                    f"[{test_set_name}] LID-{source} {gt_raw}: "
                    f"{100.0 * c / max(n, 1):.2f} ({c}/{n})"
                )
                if gt_raw in head_lang_set:
                    head_stats.append((gt_raw, n, c))

            # Accuracy averages restricted to the languages that have a
            # dedicated <lang_xx> token in the BPE vocabulary.
            print("", file=fd)
            head_covered = len(head_stats)
            head_missing = len(head_langs) - head_covered
            if head_stats:
                head_rates = [100.0 * c / max(n, 1) for _, n, c in head_stats]
                head_utt = sum(n for _, n, _ in head_stats)
                head_correct = sum(c for _, _, c in head_stats)
                head_macro = sum(head_rates) / len(head_rates)
                head_utt_weighted = 100.0 * head_correct / max(head_utt, 1)
            else:
                head_utt = 0
                head_macro = float("nan")
                head_utt_weighted = float("nan")
            print(f"head_langs_in_vocab\t{len(head_langs)}", file=fd)
            print(f"head_langs_covered\t{head_covered}", file=fd)
            print(f"head_langs_missing\t{head_missing}", file=fd)
            print(
                f"head_utt_weighted_average\t{head_utt}\t{head_utt_weighted:.2f}",
                file=fd,
            )
            print(
                f"head_macro_average\t{head_covered}\t{head_macro:.2f}",
                file=fd,
            )
            if head_stats:
                logging.info(
                    f"[{test_set_name}] LID-{source} head langs "
                    f"({head_covered}/{len(head_langs)}): utt-weighted "
                    f"{head_utt_weighted:.2f}, macro {head_macro:.2f}"
                )

            # Confusion matrix over the top-N languages (rows: gold,
            # columns: predicted; predictions outside the top-N go to "OOR").
            top_n = max(1, params.lid_confusion_top_n)
            gt_counts = defaultdict(int)
            for r in records:
                gt_counts[r[2]] += 1  # r[2] is the gold inject id
            top_gts = sorted(gt_counts.items(), key=lambda kv: -kv[1])[:top_n]
            top_ids = [gid for gid, _ in top_gts]
            top_names = [names[gid] for gid in top_ids]
            gid_to_row = {gid: i for i, gid in enumerate(top_ids)}
            name_to_col = {name: j for j, name in enumerate(top_names)}
            ncol = len(top_names) + 1  # +1 for "OOR"
            matrix = [[0] * ncol for _ in top_ids]
            for r in records:
                if r[2] not in gid_to_row:
                    continue
                row = gid_to_row[r[2]]
                pred = r[pred_idx]
                col = name_to_col.get(names[pred], ncol - 1) if pred is not None else ncol - 1
                matrix[row][col] += 1

            print("", file=fd)
            print(
                f"confusion matrix (top-{len(top_ids)} languages by utt count; "
                "rows: gold, cols: predicted, OOR = outside top-N):",
                file=fd,
            )
            print("gold\\pred\t" + "\t".join(top_names + ["OOR"]), file=fd)
            for gid, row in zip(top_ids, matrix):
                print(
                    f"{names[gid]}\t" + "\t".join(str(v) for v in row),
                    file=fd,
                )

            print("", file=fd)

    logging.info(f"LID summary is stored in {summary_filename}")


@torch.no_grad()
def main():
    parser = get_parser()
    args = parser.parse_args()
    args.exp_dir = Path(args.exp_dir)

    params = get_params()
    params.update(vars(args))

    assert params.decoding_method in ALLOWED_METHODS

    if params.decoding_method.startswith("rnnt-"):
        assert params.use_transducer, (
            "rnnt decoding methods require --use-transducer 1 "
            "(it must match the setting used in training)"
        )
    else:
        assert params.use_ctc, (
            "ctc decoding methods require --use-ctc 1 "
            "(it must match the setting used in training)"
        )

    params.res_dir = params.exp_dir / params.decoding_method
    if params.iter > 0:
        params.suffix = f"iter-{params.iter}_avg-{params.avg}"
    else:
        params.suffix = f"epoch-{params.epoch}_avg-{params.avg}"

    if params.causal:
        assert (
            "," not in params.chunk_size
        ), "chunk_size should be one value in decoding."
        assert (
            "," not in params.left_context_frames
        ), "left_context_frames should be one value in decoding."
        params.suffix += (
            f"_chunk-{params.chunk_size}_left-context-{params.left_context_frames}"
        )

    if "beam" in params.decoding_method:
        params.suffix += f"_beam-size-{params.beam_size}"

    if params.use_averaged_model:
        params.suffix += "_use-averaged-model"

    # Keep auto/oracle outputs separate so one evaluation cannot overwrite the
    # other. A fixed --lang override is named explicitly as well.
    lang_condition = f"fixed-{params.lang}" if params.lang else params.lang_mode
    params.suffix += f"_lang-{lang_condition}"
    cer_langs = sorted(_get_cer_langs(params))
    if cer_langs:
        params.suffix += f"_cer-{'-'.join(cer_langs)}"

    setup_logger(f"{params.res_dir}/log-decode-cv-{params.suffix}")
    logging.info("Decoding started")

    device = (
        torch.device("cuda", 0) if torch.cuda.is_available() else torch.device("cpu")
    )
    params.device = device
    logging.info(f"Device: {device}")

    sp = Ssentencepiece(params.bpe_model)
    params.blank_id = sp.piece_to_id("<blk>")
    if sp.piece_to_id("<sos/eos>") != sp.piece_to_id("<unk>"):
        params.sos_id = params.eos_id = sp.piece_to_id("<sos/eos>")
    else:
        params.sos_id = sp.piece_to_id("<sos>")
        params.eos_id = sp.piece_to_id("<eos>")
    params.vocab_size = sp.get_piece_size()
    params.head_langs = get_head_langs_from_vocab(sp)
    if params.head_langs:
        logging.info(
            f"Found {len(params.head_langs)} dedicated <lang_xx> tokens in "
            f"the BPE vocabulary: {','.join(params.head_langs)}"
        )
    else:
        logging.warning("No dedicated <lang_xx> tokens found in the BPE vocabulary")

    if params.use_lid:
        setup_lang_maps(params, sp)
        if params.lang:
            logging.warning(
                f"Fixed language '{params.lang}' overrides --lang-mode; LID "
                "accuracy is conditioned on leaked language information."
            )
        elif params.lang_mode == "oracle":
            logging.warning(
                "--lang-mode oracle injects each reference language into the "
                "encoder. WER is an oracle-language result, and LID accuracy "
                "is reported only as a diagnostic because language information "
                "is leaked to the model."
            )
        else:
            logging.info(
                "--lang-mode auto: injecting <lang_auto>; LID accuracy is a "
                "normal language-identification evaluation."
            )
        if not params.lang_in_sequence and not params.use_lid_head:
            logging.warning(
                "Neither lang_in_sequence nor use_lid_head is enabled: no LID "
                "predictions can be produced, only per-language WER."
            )
        elif params.use_lid_head:
            logging.info(
                "LID-head decoding enabled: masked-mean pool selected "
                "intermediate embeddings and apply model.lid_head."
            )
        if params.lid_auto_inject and not params.use_lid_head:
            raise ValueError("--lid-auto-inject requires --use-lid-head true")
        if params.lid_auto_inject:
            logging.info(
                "Shallow LID injection enabled: auto mode uses the shallow "
                "prediction for later injection stacks; oracle mode only logs "
                "prediction mismatches."
            )
    else:
        if params.lang or params.lang_mode != "auto":
            logging.warning(
                "use_lid is off, so --lang/--lang-mode has no effect on the model."
            )
        logging.warning("use_lid is off: only per-language WER is reported.")

    logging.info(params)

    logging.info("About to create model")
    model = get_model(params)
    _load_checkpoint(params, model, device)
    model.to(device)
    model.eval()

    # Parse --test-sets arguments: each is "test_name,manifest_path"
    # or just "manifest_path" (test name taken from the file stem).
    test_sets = dict()
    for item in args.test_sets:
        if "," in item:
            key, path = item.split(",", 1)
        else:
            path = item
            key = Path(path).stem
        test_sets[key] = path

    if not test_sets:
        logging.warning("No test sets specified via --test-sets. Nothing to decode.")
        return

    decode_fn = (
        decode_batch_ctc
        if params.decoding_method.startswith("ctc-")
        else decode_batch_rnnt
    )

    feature_extractor = Fbank(
        sample_rate=params.sample_rate,
        n_mels=params.feature_dim,
    )

    for test_set_name, manifest_path in test_sets.items():
        logging.info(f"Decoding test set: {test_set_name} from {manifest_path}")
        test_dl = ATDataloader(
            datasets=[manifest_path],
            max_duration=params.max_duration,
            max_samples=params.max_samples,
            feature_extractor=feature_extractor,
            filter_func=decode_filter_func,
            sample_rate=params.sample_rate,
            use_noise_augment=False,
            noise_manifest=None,
            use_speed_perturb=False,
            use_volume_perturb=False,
            prefetch_factor=None,
            num_workers=1,
            is_test=True,
            seed=params.seed,
        )

        results_all, results_by_lang, lid_records = decode_dataset(
            dl=test_dl,
            params=params,
            model=model,
            sp=sp,
            decode_fn=decode_fn,
        )

        save_asr_output(
            params=params, test_set_name=test_set_name, results_all=results_all
        )
        metric_rows = save_wer_results(
            params=params,
            test_set_name=test_set_name,
            results_all=results_all,
            results_by_lang=results_by_lang,
        )
        save_head_lang_results(
            params=params,
            test_set_name=test_set_name,
            rows=metric_rows,
        )
        if params.use_lid:
            save_lid_results(
                params=params, test_set_name=test_set_name, lid_records=lid_records
            )

    logging.info("Done!")


if __name__ == "__main__":
    main()
