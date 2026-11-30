import math

import torch
from torch import nn
from einops import rearrange


DROP_STATE_INDEX = 1


def normalize_dropout_mask(
    mask: torch.Tensor | None,
    *,
    batch_size: int,
    device: torch.device,
) -> torch.Tensor:
    if mask is None:
        return torch.zeros((batch_size, 2), dtype=torch.bool, device=device)
    if not torch.is_tensor(mask):
        raise TypeError("modality_dropout_mask must be a tensor with shape [B, 2].")
    normalized = mask.to(device=device, dtype=torch.bool)
    if tuple(normalized.shape) != (batch_size, 2):
        raise ValueError(
            "modality_dropout_mask must have shape [batch_size, 2], "
            f"got {tuple(normalized.shape)} for batch_size={batch_size}."
        )
    return normalized


def timestep_embedding(timesteps, dim, max_period=10000, bf16=False):
    half = dim // 2
    frequencies = torch.exp(
        -math.log(max_period)
        * torch.arange(0, half, dtype=torch.float32)
        / half
    ).to(device=timesteps.device)
    arguments = timesteps[:, None].float() * frequencies[None]
    embedding = torch.cat([torch.cos(arguments), torch.sin(arguments)], dim=-1)
    if dim % 2:
        embedding = torch.cat(
            [embedding, torch.zeros_like(embedding[:, :1])], dim=-1
        )
    return embedding if not bf16 else embedding.to(torch.bfloat16)


def _rotate_interleaved_pairs(value: torch.Tensor) -> torch.Tensor:
    return torch.stack((-value[..., 1::2], value[..., ::2]), dim=-1).flatten(-2)


class RotaryEmbedding(nn.Module):
    def __init__(self, head_dim: int, max_seq_len: int = 10000):
        super().__init__()
        inverse_frequency = 1.0 / (
            10000 ** (torch.arange(0, head_dim, 2).float() / head_dim)
        )
        positions = torch.arange(0, max_seq_len).float()
        angles = torch.einsum("i,j->ij", positions, inverse_frequency)
        self.register_buffer(
            "cos", torch.cos(angles).repeat_interleave(2, dim=-1), persistent=False
        )
        self.register_buffer(
            "sin", torch.sin(angles).repeat_interleave(2, dim=-1), persistent=False
        )
        self.max_seq_len = max_seq_len

    def forward(self, q, k, offset_q: int = 0, offset_k: int = 0):
        query_indices = (
            torch.arange(q.shape[-2], device=q.device) + offset_q
        ) % self.max_seq_len
        key_indices = (
            torch.arange(k.shape[-2], device=k.device) + offset_k
        ) % self.max_seq_len
        query_cos = self.cos[query_indices][None, None]
        query_sin = self.sin[query_indices][None, None]
        key_cos = self.cos[key_indices][None, None]
        key_sin = self.sin[key_indices][None, None]
        query = q * query_cos + _rotate_interleaved_pairs(q) * query_sin
        key = k * key_cos + _rotate_interleaved_pairs(k) * key_sin
        return query, key


class GemmaRMSNorm(nn.Module):
    def __init__(self, dim: int, eps: float = 1e-6):
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.zeros(dim))

    def forward(self, inputs):
        float_inputs = inputs.float()
        normalized = float_inputs * torch.rsqrt(
            float_inputs.pow(2).mean(-1, keepdim=True) + self.eps
        )
        return (normalized * (1.0 + self.weight.float())).type_as(inputs)


class DomainAwareLinear(nn.Module):
    def __init__(self, input_size: int, output_size: int, num_domains: int = 30):
        super().__init__()
        self.input_size = input_size
        self.output_size = output_size
        self.fc = nn.Embedding(num_domains, output_size * input_size)
        self.bias = nn.Embedding(num_domains, output_size)
        nn.init.xavier_uniform_(self.fc.weight)
        nn.init.zeros_(self.bias.weight)

    def forward(self, inputs, domain_id):
        batch_size = domain_id.shape[0]
        squeeze_time = inputs.dim() == 2
        if squeeze_time:
            inputs = inputs.unsqueeze(1)
        weights = self.fc(domain_id).view(
            batch_size, self.input_size, self.output_size
        )
        bias = self.bias(domain_id).view(batch_size, 1, self.output_size)
        output = torch.matmul(inputs, weights) + bias
        return output.squeeze(1) if squeeze_time else output


class DiTBlock(nn.Module):
    def __init__(
        self,
        llm_emb_dim,
        dim_head=64,
        heads=8,
        out_dim=512,
        gated=True,
        dropout=0.0,
        max_seq_len=10000,
    ):
        super().__init__()

        self.heads = heads
        self.scale = dim_head ** -0.5
        dim_inner = dim_head * heads

        # Projection layers for state keys, values. In case that the state from llm is different from the dim here,
        # this layer will project the state to the dim here.
        self.to_state_kv = nn.Linear(llm_emb_dim, dim_inner, bias=True)

        # Projection layers for action queries, keys, values
        self.to_action_qkv = nn.Linear(dim_inner, 3 * dim_inner, bias=True)

        # Gating projection for action tokens
        self.to_action_gate = nn.Linear(dim_inner, dim_inner, bias=True) if gated else None

        # Output projections
        self.to_out = nn.Linear(dim_inner, dim_inner, bias=True)

        # Rotary embedding
        self.rotary_emb = RotaryEmbedding(dim_head, max_seq_len=max_seq_len)

        # ffn
        self.ffn = nn.Sequential(
            nn.Linear(dim_inner, dim_inner),
            nn.GELU(),
            nn.Linear(dim_inner, out_dim),
        )

        # dropout
        self.dropout = nn.Dropout(dropout)

        # normalization
        self.norm1 = GemmaRMSNorm(dim_inner)
        self.norm2 = GemmaRMSNorm(dim_inner)

    def forward(
        self,
        vlm_keys,
        vlm_values,
        t_tokens,
        proprio_tokens,
        action_tokens,
        domain_token=None,
        modality_dropout_mask=None,
        vlm_kv_mask=None,
    ):
        '''
            We only use the action queries for attention!
            vlm_keys: [b, seq_len(n), llm_emb_dim]
            action_tokens: [b, seq_len(m-2), action_token_dim]
        '''
        assert t_tokens.shape[1] == 1, "The time should be single timestep!"
        # import pdb
        # pdb.set_trace()
        if proprio_tokens.ndim == 2:
            proprio_tokens = proprio_tokens.unsqueeze(1)  # (B, 1, D)

        proprio_token_len = proprio_tokens.shape[1]
        original_proprio_token_len = proprio_token_len

        if domain_token is None:
            original_all_tokens = torch.cat([t_tokens, proprio_tokens, action_tokens], dim=1)
            action_token_start = 1 + proprio_token_len
        else: # add domain to action head
            original_all_tokens = torch.cat([t_tokens, domain_token, proprio_tokens, action_tokens], dim=1)
            domain_token_len = domain_token.shape[1]
            action_token_start = 1 + domain_token_len + proprio_token_len

        all_tokens = self.norm1(original_all_tokens)

        b, n, d = vlm_keys.shape
        _, m, _ = all_tokens.shape

        # Project state queries, keys, and values
        state_kv = self.to_state_kv(torch.cat([vlm_keys, vlm_values], dim=1))
        state_keys, state_values = state_kv.chunk(2, dim=1)

        # Project action queries, keys, and values
        action_qkv = self.to_action_qkv(all_tokens)
        action_queries, action_keys, action_values = action_qkv.chunk(3, dim=-1)

        # Reshape to multi-head format
        state_keys = rearrange(state_keys, 'b n (h d) -> b h n d', h=self.heads)
        state_values = rearrange(state_values, 'b n (h d) -> b h n d', h=self.heads)

        action_queries = rearrange(action_queries, 'b n (h d) -> b h n d', h=self.heads)
        action_keys = rearrange(action_keys, 'b n (h d) -> b h n d', h=self.heads)
        action_values = rearrange(action_values, 'b n (h d) -> b h n d', h=self.heads)

        noisy_queries, noisy_keys = self.rotary_emb(
            action_queries[:, :, action_token_start:, :],
            action_keys[:, :, action_token_start:, :],
        )
        action_queries = torch.cat(
            [action_queries[:, :, :action_token_start, :], noisy_queries],
            dim=-2,
        )
        action_keys = torch.cat(
            [action_keys[:, :, :action_token_start, :], noisy_keys],
            dim=-2,
        )

        keys = torch.cat([state_keys, action_keys], dim=-2)
        values = torch.cat([state_values, action_values], dim=-2)

        # Only action queries are evaluated, so construct those rows directly.
        # This avoids a square mask over the full multimodal VLM prefix.
        action_bidirectional_mask = torch.ones(
            (m, m),
            dtype=torch.bool,
            device=action_queries.device,
        )
        if domain_token is not None:
            action_bidirectional_mask[proprio_token_len+1+domain_token_len:, :] = False  # Allow action -> action
            action_bidirectional_mask[1:1+domain_token_len, 1:1+domain_token_len] = False
            action_bidirectional_mask[1+domain_token_len:1+domain_token_len+proprio_token_len, 1:1+domain_token_len+proprio_token_len] = False
            action_bidirectional_mask[0, 0] = False  # Allow time -> time
        else:
            action_bidirectional_mask[proprio_token_len+1:, :] = False  # Allow action -> action
            action_bidirectional_mask[1:1+proprio_token_len, 1:1+proprio_token_len] = False
            action_bidirectional_mask[0, 0] = False  # Allow time -> time

        prefix_attention_mask = torch.ones(
            (m, n),
            dtype=torch.bool,
            device=action_queries.device,
        )
        action_attention_mask = torch.cat(
            [prefix_attention_mask, ~action_bidirectional_mask],
            dim=-1,
        )
        action_attention_mask = rearrange(
            action_attention_mask,
            'i j -> 1 1 i j',
        )
        if vlm_kv_mask is not None:
            vlm_kv_mask = vlm_kv_mask.to(device=action_queries.device, dtype=torch.bool)
            if tuple(vlm_kv_mask.shape) != (b, n):
                raise ValueError(
                    "vlm_kv_mask must have shape [B, VLM_KV], got "
                    f"{tuple(vlm_kv_mask.shape)} for {(b, n)}"
                )
            action_attention_mask = action_attention_mask.expand(b, -1, -1, -1).clone()
            action_attention_mask[:, :, :, :n] &= vlm_kv_mask[:, None, None, :]

        # The direct state path is the proprio token in the DiT stream. Wrist
        # dropping is already reflected in the masked VLM prefix interface.
        drop_mask = normalize_dropout_mask(
            modality_dropout_mask,
            batch_size=b,
            device=action_queries.device,
        )
        drop_state = drop_mask[:, DROP_STATE_INDEX]
        if bool(drop_state.any().item()):
            proprio_key_start = n + action_token_start - proprio_token_len
            proprio_key_end = proprio_key_start + proprio_token_len
            action_attention_mask = action_attention_mask.expand(b, -1, -1, -1).clone()
            action_attention_mask[
                drop_state, :, action_token_start:, proprio_key_start:proprio_key_end
            ] = False

        # Compute scaled dot-product attention (only for action_queries)
        sim = (
            torch.einsum(
                'b h i d, b h j d -> b h i j',
                action_queries,
                keys,
            )
            * self.scale
        )
        sim = sim.masked_fill(~action_attention_mask, float('-inf'))
        attn = sim.softmax(dim=-1)
        out = torch.einsum('b h i j, b h j d -> b h i d', attn, values)

        # Merge heads back
        all_out = rearrange(out, 'b h n d -> b n (h d)')

        # Apply gating to action output if gated
        if self.to_action_gate:
            gate = self.to_action_gate(all_out).sigmoid()
            all_out = all_out * gate

        # Final projection
        all_out = self.to_out(all_out)

        # dropout + residual
        all_out = original_all_tokens + self.dropout(all_out)

        # ffn
        ffn_output = self.ffn(self.norm2(all_out))
        all_out = all_out + self.dropout(ffn_output)

        timestep_token_output = all_out[:, 0:1, :]
        if domain_token is not None:
            domain_token_output = all_out[:, 1:1+domain_token_len, :]
            proprio_token_output = all_out[:, 1+domain_token_len:original_proprio_token_len+1+domain_token_len, :]
            action_tokens_output = all_out[:, proprio_token_len+1+domain_token_len:, :]
        else:
            domain_token_output = None
            proprio_token_output = all_out[:, 1:original_proprio_token_len+1, :]
            action_tokens_output = all_out[:, proprio_token_len+1:, :]

        return timestep_token_output, proprio_token_output, action_tokens_output, domain_token_output


class DiT(nn.Module):
    def __init__(self, cfg, num_layers, llm_emb_dim, domain_aware=False):
        super(DiT, self).__init__()
        self.cfg = cfg
        self.num_layers = num_layers
        self.hidden_size = cfg.hidden_size

        self.domain_aware = domain_aware
        if domain_aware:
            self.soft_prompt_hub = nn.Embedding(30, 32 * cfg.hidden_size) # (num_domains, len_soft_prompts * hidden_size)
            nn.init.normal_(self.soft_prompt_hub.weight, std=0.02)

            self.action_embed = DomainAwareLinear(cfg.action_dim, cfg.hidden_size)
            self.action_out_proj = DomainAwareLinear(cfg.hidden_size, cfg.action_dim)
            self.proprio_embed = DomainAwareLinear(cfg.proprio_dim, cfg.hidden_size)
        else:
            self.action_embed = nn.Linear(cfg.action_dim, cfg.hidden_size)
            self.action_out_proj = nn.Linear(cfg.hidden_size, cfg.action_dim)
            self.proprio_embed = nn.Linear(cfg.proprio_dim, cfg.hidden_size)

        self.time_mlp = nn.Sequential(
            nn.Linear(cfg.hidden_size, cfg.hidden_size),
            nn.SiLU(),
            nn.Linear(cfg.hidden_size, cfg.hidden_size),
        )
        self.timestep_position_embedding = nn.Parameter(
            torch.empty(1, 1, cfg.hidden_size)
        )
        self.state_position_embedding = nn.Parameter(
            torch.empty(1, 1, cfg.hidden_size)
        )
        nn.init.normal_(self.timestep_position_embedding, std=0.02)
        nn.init.normal_(self.state_position_embedding, std=0.02)

        self.blocks = nn.ModuleList(
            [
                DiTBlock(
                    llm_emb_dim,
                    cfg.hidden_size // cfg.num_heads,
                    cfg.num_heads,
                    cfg.hidden_size,
                    gated=cfg.gated,
                    dropout=cfg.dropout,
                )
                for _ in range(num_layers)
            ]
        )

    def forward(
        self,
        proprio,
        noisy_actions,
        t,
        llm_key,
        llm_value,
        bf16=False,
        domain_id=None,
        modality_dropout_mask=None,
        vlm_kv_mask=None,
    ):
        '''
            proprio: [b, proprio_len, proprio_dim]
            t: [b,]
            noisy_actions: [b, action_len, action_dim]
            llm_key: [num_layers, b, llm_len, dim]
        '''
        assert llm_key.shape[0] == llm_value.shape[0] == self.num_layers, "Invalid number of layers!"
        domain_token = None
        if self.domain_aware:
            domain_token = self.soft_prompt_hub(domain_id).view(-1, 32, self.hidden_size) # add domain to action head
            action_feat = self.action_embed(noisy_actions, domain_id)
            proprio_feat = self.proprio_embed(proprio, domain_id)
        else:
            action_feat = self.action_embed(noisy_actions)
            proprio_feat = self.proprio_embed(proprio)
        time_emb = self.time_mlp(
            timestep_embedding(t, self.hidden_size, bf16=bf16)
        ).unsqueeze(1)
        time_emb = time_emb + self.timestep_position_embedding
        proprio_feat = proprio_feat + self.state_position_embedding
        for layer_idx in range(self.num_layers):
            time_emb, proprio_feat, action_feat, domain_token = self.blocks[layer_idx](
                llm_key[layer_idx],
                llm_value[layer_idx],
                time_emb,
                proprio_feat,
                action_feat,
                domain_token,
                modality_dropout_mask=modality_dropout_mask,
                vlm_kv_mask=vlm_kv_mask,
            )

        if self.domain_aware:
            action_feat = self.action_out_proj(action_feat, domain_id)
        else:
            action_feat = self.action_out_proj(action_feat)

        return action_feat
