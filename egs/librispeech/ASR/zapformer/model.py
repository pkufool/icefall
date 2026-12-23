# Copyright    2021-2023  Xiaomi Corp.        (authors: Fangjun Kuang,
#                                                       Wei Kang,
#                                                       Zengwei Yao)
#
# See ../../../../LICENSE for clarification regarding multiple authors
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

from typing import Callable, List, Optional, Tuple, Union

import k2
import torch
import torch.nn as nn
from torch import Tensor
from encoder_interface import EncoderInterface

from zapformer_modules import ScaledLinear
from icefall.utils import add_sos, make_pad_mask


class AsrModel(nn.Module):
    def __init__(
        self,
        encoder_embed: nn.Module,
        encoder: EncoderInterface,
        decoder: Optional[nn.Module] = None,
        joiner: Optional[nn.Module] = None,
        attention_decoder: Optional[nn.Module] = None,
        encoder_dim: int = 384,
        decoder_dim: int = 512,
        vocab_size: int = 500,
        use_transducer: bool = True,
        use_ctc: bool = False,
        use_attention_decoder: bool = False,
        use_lid: bool = False,
        num_inject_langs: int = 0,
        lang_dim: int = 64,
        use_lid_head: bool = False,
        lid_loss_scale: float = 0.1,
        lid_label_smoothing: float = 0.0,
        lang_emb_zero_init: bool = False,
        lid_stacks: Tuple[int, ...] = (-1,),
        intermediate_dims: Tuple[int, ...] = (),
        lid_head_mlp: bool = False,
        lid_head_hidden_dim: int = 512,
    ):
        """A joint CTC & Transducer ASR model with optional language identification.

        - Connectionist temporal classification: labelling unsegmented sequence data with recurrent neural networks (http://imagine.enpc.fr/~obozinsg/teaching/mva_gm/papers/ctc.pdf)
        - Sequence Transduction with Recurrent Neural Networks (https://arxiv.org/pdf/1211.3711.pdf)
        - Pruned RNN-T for fast, memory-efficient ASR training (https://arxiv.org/pdf/2206.13236.pdf)

        Args:
          encoder_embed:
            It is a Convolutional 2D subsampling module. It converts
            an input of shape (N, T, idim) to an output of of shape
            (N, T', odim), where T' = (T-3)//2-2 = (T-7)//2.
          encoder:
            It is the transcription network in the paper. Its accepts
            two inputs: `x` of (N, T, encoder_dim) and `x_lens` of shape (N,).
            It returns two tensors: `logits` of shape (N, T, encoder_dim) and
            `logit_lens` of shape (N,).
          decoder:
            It is the prediction network in the paper. Its input shape
            is (N, U) and its output shape is (N, U, decoder_dim).
            It should contain one attribute: `blank_id`.
            It is used when use_transducer is True.
          joiner:
            It has two inputs with shapes: (N, T, encoder_dim) and (N, U, decoder_dim).
            Its output shape is (N, T, U, vocab_size). Note that its output contains
            unnormalized probs, i.e., not processed by log-softmax.
            It is used when use_transducer is True.
          use_transducer:
            Whether use transducer head. Default: True.
          use_ctc:
            Whether use CTC head. Default: False.
          use_attention_decoder:
            Whether use attention-decoder head. Default: False.
          use_lid:
            Whether to enable language identification features (lang embedding
            injection, lang token in sequence). Default: False.
          num_inject_langs:
            Number of language injection IDs (auto + head langs + other), read
            from the BPE vocab as ``<lang_other> - <lang_auto> + 1``. Sizes the
            shared ``lang_embedding`` and the LID head. Only used when use_lid.
          lang_dim:
            Dimension of the shared language embedding. Default: 64.
          use_lid_head:
            Whether to add an independent LID classification head (P0-alt).
            Default: False.
          lid_loss_scale:
            Weight for the LID head CE loss. Default: 0.1.
          lid_label_smoothing:
            Label smoothing applied to the LID head CE loss. Default: 0.0
            (disabled).
          lang_emb_zero_init:
            If True, initialize the shared language embedding with zeros.
        """
        super().__init__()

        assert (
            use_transducer or use_ctc
        ), f"At least one of them should be True, but got use_transducer={use_transducer}, use_ctc={use_ctc}"

        assert isinstance(encoder, EncoderInterface), type(encoder)

        self.encoder_embed = encoder_embed
        self.encoder = encoder

        self.use_transducer = use_transducer
        if use_transducer:
            # Modules for Transducer head
            assert decoder is not None
            assert hasattr(decoder, "blank_id")
            assert joiner is not None

            self.decoder = decoder
            self.joiner = joiner

            self.simple_am_proj = ScaledLinear(
                encoder_dim, vocab_size, initial_scale=0.1,
            )
            self.simple_lm_proj = ScaledLinear(
                decoder_dim, vocab_size, initial_scale=0.1,
            )

        else:
            assert decoder is None
            assert joiner is None

        self.use_ctc = use_ctc
        if use_ctc:
            # Modules for CTC head
            self.ctc_output = nn.Sequential(
                ScaledLinear(encoder_dim, vocab_size, initial_scale=0.1),
                nn.LogSoftmax(dim=-1),
            )

        self.use_attention_decoder = use_attention_decoder
        if use_attention_decoder:
            self.attention_decoder = attention_decoder
        else:
            assert attention_decoder is None

        self.use_lid = use_lid
        self.lang_dim = lang_dim
        if use_lid:
            assert num_inject_langs > 0
            self.lang_embedding = nn.Embedding(num_inject_langs, lang_dim)
            if lang_emb_zero_init:
                nn.init.zeros_(self.lang_embedding.weight)
        else:
            assert num_inject_langs == 0

        self.use_lid_head = use_lid_head
        self.lid_loss_scale = lid_loss_scale
        self.lid_label_smoothing = lid_label_smoothing
        self.lid_stacks = lid_stacks
        if use_lid_head:
            assert use_lid
            assert num_inject_langs > 0
            assert len(intermediate_dims) > 0
            assert all(0 <= i < len(intermediate_dims) for i in lid_stacks)
            lid_input_dim = sum(intermediate_dims[i] for i in lid_stacks)
            if lid_head_mlp:
                self.lid_head = nn.Sequential(
                    ScaledLinear(
                        lid_input_dim, lid_head_hidden_dim, initial_scale=0.1
                    ),
                    nn.SiLU(),
                    ScaledLinear(
                        lid_head_hidden_dim, num_inject_langs, initial_scale=0.1
                    ),
                )
            else:
                self.lid_head = ScaledLinear(
                    lid_input_dim, num_inject_langs, initial_scale=0.1
                )


    def forward_encoder(
            self, x: torch.Tensor, x_lens: torch.Tensor, aux_loss_scale: float = 0.0,
            lang_ids: Optional[torch.Tensor] = None,
            return_intermediate: bool = False,
            stack_callback: Optional[Callable] = None,
            stack_callback_idx: Optional[int] = None,
    ) -> Union[
        Tuple[torch.Tensor, torch.Tensor],
        Tuple[torch.Tensor, torch.Tensor, List[torch.Tensor], List[torch.Tensor]],
    ]:
        """Compute encoder outputs.
        Args:
          x:
            A 3-D tensor of shape (N, T, C).
          x_lens:
            A 1-D tensor of shape (N,). It contains the number of frames in `x`
            before padding.
          aux_loss_scale:
             auxiliary-loss scale, for scaling cosine losses in the encoders.
          sc_prob:
             stochastic-depth probability: not a layer skipping probabilty but the probabibilty
             of taking the output of a randomly chosen layer,  instead of the last layer.


        Returns:
          encoder_out:
            Encoder output, of shape (N, T, C).
          encoder_out_lens:
            Encoder output lengths, of shape (N,).
        """
        x, x_lens = self.encoder_embed(x, x_lens, aux_loss_scale=aux_loss_scale)
        # logging.info(f"Memory allocated after encoder_embed: {torch.cuda.memory_allocated() // 1000000}M")

        src_key_padding_mask = make_pad_mask(x_lens)   # (N, T)

        x = x.permute(1, 0, 2)  # (N, T, C) -> (T, N, C)

        lang_emb = None
        if self.use_lid and lang_ids is not None:
            lang_emb = self.lang_embedding(lang_ids)  # (N, lang_dim)

        if return_intermediate or stack_callback is not None:
            encoder_result = self.encoder(
                x,
                x_lens,
                src_key_padding_mask,
                aux_loss_scale=aux_loss_scale,
                lang_emb=lang_emb,
                return_intermediate=True,
                stack_callback=(
                    None
                    if stack_callback is None
                    else lambda i, outs, lens, _: stack_callback(
                        i, [out.permute(1, 0, 2) for out in outs], lens
                    )
                ),
                stack_callback_idx=stack_callback_idx,
            )
            encoder_out, encoder_out_lens, intermediate, intermediate_lens = encoder_result
            intermediate = [out.permute(1, 0, 2) for out in intermediate]
        else:
            encoder_out, encoder_out_lens = self.encoder(
                x,
                x_lens,
                src_key_padding_mask,
                aux_loss_scale=aux_loss_scale,
                lang_emb=lang_emb,
            )
            intermediate, intermediate_lens = None, None

        encoder_out = encoder_out.permute(1, 0, 2)  # (T, N, C) ->(N, T, C)
        assert torch.all(encoder_out_lens > 0), (x_lens, encoder_out_lens)

        if return_intermediate:
            return encoder_out, encoder_out_lens, intermediate, intermediate_lens
        return encoder_out, encoder_out_lens


    def forward_ctc(
        self,
        encoder_out: torch.Tensor,
        encoder_out_lens: torch.Tensor,
        targets: torch.Tensor,
        target_lengths: torch.Tensor,
    ) -> torch.Tensor:
        """Compute CTC loss.
        Args:
          encoder_out:
            Encoder output, of shape (N, T, C).
          encoder_out_lens:
            Encoder output lengths, of shape (N,).
          targets:
            Target Tensor of shape (sum(target_lengths)). The targets are assumed
            to be un-padded and concatenated within 1 dimension.
        """
        # Compute CTC log-prob
        ctc_output = self.ctc_output(encoder_out)  # (N, T, C)


        # the calls to .long() were added as a workaround for a problem with
        # torch.nn.functional.ctc_loss() on newer torch versions.  Previously
        # instead of .long() we had .cpu().  This activates the use of CUDNN
        # because it only uses CUDNN if integer inputs are in int32 and on CPU.
        # (https://github.com/pytorch/pytorch/blob/main/aten/src/ATen/native/LossCTC.cpp#L501)
        # But on more recent torch/cuda versions we were getting "RuntimeError: cuDNN error:
        # CUDNN_STATUS_EXECUTION_FAILED" if we use the CUDNN implementation.
        # We can't use (int32, CUDA) for the integer inputs because the torch implementation of ctc_loss
        # seems to have a bug with "int32" integer arguments (it returns infinity), so we call
        # .long() to use the torch implementation and avoid that bug.
        ctc_loss = torch.nn.functional.ctc_loss(
            log_probs=ctc_output.permute(1, 0, 2),  # (T, N, C)
            targets=targets.long(),
            input_lengths=encoder_out_lens.long(),
            target_lengths=target_lengths.long(),
            reduction="sum",
        )
        return ctc_loss


    def forward_transducer(
        self,
        encoder_out: torch.Tensor,
        encoder_out_lens: torch.Tensor,
        y: k2.RaggedTensor,
        y_lens: torch.Tensor,
        prune_range: int = 5,
        am_scale: float = 0.0,
        lm_scale: float = 0.0,
        lang_emb: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """Compute Transducer loss.
        Args:
          encoder_out:
            Encoder output, of shape (N, T, C).
          encoder_out_lens:
            Encoder output lengths, of shape (N,).
          y:
            A ragged tensor with 2 axes [utt][label]. It contains labels of each
            utterance.
          prune_range:
            The prune range for rnnt loss, it means how many symbols(context)
            we are considering for each frame to compute the loss.
          am_scale:
            The scale to smooth the loss with am (output of encoder network)
            part
          lm_scale:
            The scale to smooth the loss with lm (output of predictor network)
            part
        """
        # Now for the decoder, i.e., the prediction network
        blank_id = self.decoder.blank_id
        sos_y = add_sos(y, sos_id=blank_id)

        # sos_y_padded: [B, S + 1], start with SOS.
        sos_y_padded = sos_y.pad(mode="constant", padding_value=blank_id)

        # decoder_out: [B, S + 1, decoder_dim]
        decoder_out = self.decoder(sos_y_padded)

        # Note: y does not start with SOS
        # y_padded : [B, S]
        y_padded = y.pad(mode="constant", padding_value=0)

        y_padded = y_padded.to(torch.int64)
        boundary = torch.zeros(
            (encoder_out.size(0), 4),
            dtype=torch.int64,
            device=encoder_out.device,
        )
        boundary[:, 2] = y_lens
        boundary[:, 3] = encoder_out_lens

        lm = self.simple_lm_proj(decoder_out)
        am = self.simple_am_proj(encoder_out)

        # if self.training and random.random() < 0.25:
        #    lm = penalize_abs_values_gt(lm, 100.0, 1.0e-04)
        # if self.training and random.random() < 0.25:
        #    am = penalize_abs_values_gt(am, 30.0, 1.0e-04)

        with torch.amp.autocast('cuda', enabled=False):
            simple_loss, (px_grad, py_grad) = k2.rnnt_loss_smoothed(
                lm=lm.float(),
                am=am.float(),
                symbols=y_padded,
                termination_symbol=blank_id,
                lm_only_scale=lm_scale,
                am_only_scale=am_scale,
                boundary=boundary,
                reduction="sum",
                return_grad=True,
            )

        # ranges : [B, T, prune_range]
        ranges = k2.get_rnnt_prune_ranges(
            px_grad=px_grad,
            py_grad=py_grad,
            boundary=boundary,
            s_range=prune_range,
        )

        # am_pruned : [B, T, prune_range, encoder_dim]
        # lm_pruned : [B, T, prune_range, decoder_dim]
        am_pruned, lm_pruned = k2.do_rnnt_pruning(
            am=self.joiner.encoder_proj(encoder_out),
            lm=self.joiner.decoder_proj(decoder_out),
            ranges=ranges,
        )

        # logits : [B, T, prune_range, vocab_size]

        # project_input=False since we applied the decoder's input projections
        # prior to do_rnnt_pruning (this is an optimization for speed).
        logits = self.joiner(am_pruned, lm_pruned, project_input=False, lang_emb=lang_emb)

        with torch.amp.autocast('cuda', enabled=False):
            pruned_loss = k2.rnnt_loss_pruned(
                logits=logits.float(),
                symbols=y_padded,
                ranges=ranges,
                termination_symbol=blank_id,
                boundary=boundary,
                reduction="sum",
            )

        return simple_loss, pruned_loss

    def forward(
        self,
        x: torch.Tensor,
        x_lens: torch.Tensor,
        y: k2.RaggedTensor,
        prune_range: int = 5,
        am_scale: float = 0.0,
        lm_scale: float = 0.0,
        aux_loss_scale: float = 0.0,
        lang_ids: Optional[torch.Tensor] = None,
        real_lang_ids: Optional[torch.Tensor] = None,
        lid_mask: Optional[torch.Tensor] = None,
        stack_callback: Optional[Callable] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """
        Args:
          x:
            A 3-D tensor of shape (N, T, C).
          x_lens:
            A 1-D tensor of shape (N,). It contains the number of frames in `x`
            before padding.
          y:
            A ragged tensor with 2 axes [utt][label]. It contains labels of each
            utterance.
          prune_range:
            The prune range for rnnt loss, it means how many symbols(context)
            we are considering for each frame to compute the loss.
          am_scale:
            The scale to smooth the loss with am (output of encoder network)
            part
          lm_scale:
            The scale to smooth the loss with lm (output of predictor network)
            part
          aux_loss_scale:
             auxiliary-loss scale, for scaling cosine losses in the encoders.
          sc_prob:
             stochastic-depth probability: not a layer skipping probabilty but the probabibilty
             of taking the output of a randomly chosen layer,  instead of the last layer.

        Returns:
          Return the transducer losses, CTC loss, AED loss,
          and consistency-regularization loss in form of
          (simple_loss, pruned_loss, ctc_loss, attention_decoder_loss, cr_loss)

        Note:
           Regarding am_scale & lm_scale, it will make the loss-function one of
           the form:
              lm_scale * lm_probs + am_scale * am_probs +
              (1-lm_scale-am_scale) * combined_probs
        """
        assert x.ndim == 3, x.shape
        assert x_lens.ndim == 1, x_lens.shape
        assert y.num_axes == 2, y.num_axes

        assert x.size(0) == x_lens.size(0) == y.dim0, (x.shape, x_lens.shape, y.dim0)

        device = x.device

        # Compute encoder outputs
        encoder_result = self.forward_encoder(
            x,
            x_lens,
            aux_loss_scale=aux_loss_scale,
            lang_ids=lang_ids,
            return_intermediate=self.use_lid_head,
            stack_callback=stack_callback,
        )
        if self.use_lid_head:
            encoder_out, encoder_out_lens, intermediate, intermediate_lens = encoder_result
        else:
            encoder_out, encoder_out_lens = encoder_result

        # Prepare lang_emb for joiner injection (reuse embedding from forward_encoder path)
        lang_emb = None
        if self.use_lid and lang_ids is not None:
            lang_emb = self.lang_embedding(lang_ids)  # (N, lang_dim)

        row_splits = y.shape.row_splits(1)
        y_lens = row_splits[1:] - row_splits[:-1]

        if self.use_transducer:
            # Compute transducer loss
            simple_loss, pruned_loss = self.forward_transducer(
                encoder_out=encoder_out,
                encoder_out_lens=encoder_out_lens,
                y=y.to(device),
                y_lens=y_lens,
                prune_range=prune_range,
                am_scale=am_scale,
                lm_scale=lm_scale,
                lang_emb=lang_emb,
            )
        else:
            simple_loss = torch.empty(0)
            pruned_loss = torch.empty(0)

        if self.use_ctc:
            targets = y.values
            ctc_loss = self.forward_ctc(
                encoder_out=encoder_out,
                encoder_out_lens=encoder_out_lens,
                targets=targets,
                target_lengths=y_lens,
            )
        else:
            ctc_loss = torch.empty(0)

        if self.use_attention_decoder:
            attention_decoder_loss = self.attention_decoder.calc_att_loss(
                encoder_out=encoder_out,
                encoder_out_lens=encoder_out_lens,
                ys=y.to(device),
                ys_lens=y_lens.to(device),
            )
        else:
            attention_decoder_loss = torch.empty(0)

        if self.use_lid_head:
            assert real_lang_ids is not None, (
                "use_lid_head=True requires real_lang_ids (true language "
                "injection ids) to be passed to forward()."
            )
            lid_loss = self._compute_lid_loss(
                intermediate=intermediate,
                intermediate_lens=intermediate_lens,
                lid_targets=real_lang_ids,
                lid_mask=lid_mask,
            )
        else:
            lid_loss = torch.zeros((), device=device)

        return simple_loss, pruned_loss, ctc_loss, attention_decoder_loss, lid_loss

    def lid_logits(
        self,
        intermediate: List[torch.Tensor],
        intermediate_lens: List[torch.Tensor],
        stack_indices: Optional[Tuple[int, ...]] = None,
    ) -> torch.Tensor:
        pooled = []
        stack_indices = self.lid_stacks if stack_indices is None else stack_indices
        for stack_idx in stack_indices:
            enc = intermediate[stack_idx]
            lens = intermediate_lens[stack_idx]
            mask = make_pad_mask(lens, max_len=enc.size(1))
            valid = (~mask).unsqueeze(-1).to(enc.dtype)
            pooled.append(
                (enc * valid).sum(dim=1) / valid.sum(dim=1).clamp(min=1.0)
            )
        return self.lid_head(torch.cat(pooled, dim=-1))

    def _compute_lid_loss(
        self,
        intermediate: List[torch.Tensor],
        intermediate_lens: List[torch.Tensor],
        lid_targets: Optional[torch.Tensor],
        lid_mask: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """Masked mean-pool selected intermediate outputs and classify language."""
        assert lid_targets is not None
        lid_logits = self.lid_logits(
            [out.detach() for out in intermediate], intermediate_lens
        )
        targets = lid_targets.long()
        if lid_mask is not None:
            lid_logits = lid_logits[lid_mask]
            targets = targets[lid_mask]
            if targets.numel() == 0:
                return torch.zeros((), device=lid_logits.device)
        return torch.nn.functional.cross_entropy(
            lid_logits,
            targets,
            label_smoothing=self.lid_label_smoothing,
            reduction="sum",
        )
