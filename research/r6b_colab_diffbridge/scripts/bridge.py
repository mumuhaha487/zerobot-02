"""Five somatic bridge arms for a frozen Hugging Face Qwen3ForCausalLM."""

import copy
import math

import torch
from torch import nn
from torch.utils.checkpoint import checkpoint


ARMS = ("m1", "m2", "fixed", "none", "text")
READOUT_INIT_SEED = 16061


class _Prefix(nn.Module):
    def __init__(self, width, body_dim, dropout, std, dynamic):
        super().__init__()
        self.base = nn.Parameter(torch.empty(4, width))
        nn.init.normal_(self.base, std=std)
        self.project = None
        if dynamic:
            self.project = nn.Sequential(
                nn.Linear(body_dim, 16, bias=False), nn.Tanh(), nn.Dropout(dropout),
                nn.Linear(16, 4 * width, bias=False),
            )
            nn.init.normal_(self.project[-1].weight, std=std / math.sqrt(16))

    def forward(self, batch, centered):
        prefix = self.base[None].expand(batch, -1, -1)
        if self.project is not None:
            prefix = prefix + self.project(centered).reshape_as(prefix)
        return prefix


class _LowRank(nn.Module):
    def __init__(self, width, modes=4, rank=4, alpha=0.1):
        super().__init__()
        self.modes, self.rank, self.alpha = modes, rank, alpha
        self.down = nn.Linear(width, modes * rank, bias=False)
        self.up = nn.Linear(modes * rank, width, bias=False)

    def forward(self, hidden, gates, eps):
        with torch.autocast(device_type=hidden.device.type, enabled=False):
            h = hidden.float()
            normalized = h * torch.rsqrt(h.square().mean(dim=-1, keepdim=True) + eps)
            factors = self.down(normalized).unflatten(-1, (self.modes, self.rank))
            update = self.up((factors * gates[:, None, :, None]).flatten(-2))
            return (h + self.alpha * update).to(hidden.dtype)


class _Mid(nn.Module):
    def __init__(self, width, body_dim, indices, dropout):
        super().__init__()
        # Bias-free odd maps and dropout all send exact zeros to exact zeros.
        self.gate = nn.Sequential(
            nn.Linear(body_dim, 16, bias=False), nn.Tanh(), nn.Dropout(dropout),
            nn.Linear(16, 4, bias=False), nn.Tanh(),
        )
        self.layers = nn.ModuleDict({str(i): _LowRank(width) for i in indices})


class _DecoderBlock(nn.Module):
    """A private layer view; a checkpoint captures this arm's gate as an input."""

    def __init__(self, original, adapter, eps):
        super().__init__()
        self.original = original
        self.adapter = adapter
        self.eps = eps
        self.attention_type = getattr(original, "attention_type", "full_attention")

    def forward(self, hidden, *, r6_gates=None, r6_ckpt=False, **kwargs):
        def run(x, gates):
            output = self.original(x, **kwargs)
            if self.adapter is None:
                return output
            if isinstance(output, tuple):
                return (self.adapter(output[0], gates, self.eps), *output[1:])
            return self.adapter(output, gates, self.eps)

        gate = r6_gates if self.adapter is not None else None
        if r6_ckpt and (hidden.requires_grad or gate is not None):
            return checkpoint(run, hidden, gate, use_reentrant=False)
        return run(hidden, gate)


class BridgeModel(nn.Module):
    """A binary readout from the last valid token; only the bridge sees the body.

    The text arm takes ordinary token IDs including the caller's numeric body
    serialization. Other arms take only natural scenario IDs. Body coordinates
    for m1/m2 are in [0, 1], with 0.5 as the neutral point on every axis.
    """

    def __init__(self, backbone, arm, body_dim, *, dropout=0.10, checkpointing=True, seed=0):
        super().__init__()
        if arm not in ARMS or body_dim not in (1, 4):
            raise ValueError(f"Expected one of {ARMS} and body_dim 1 or 4")
        if getattr(backbone.config, "model_type", None) != "qwen3":
            raise ValueError("BridgeModel expects a Qwen3ForCausalLM backbone")
        self.backbone = backbone.requires_grad_(False).eval()
        self.arm, self.body_dim, self.checkpointing = arm, body_dim, checkpointing
        self.prefix_slots = 4 if arm in ("m1", "fixed") else 0
        width, depth = backbone.config.hidden_size, len(backbone.model.layers)
        self.mid_layers = tuple((depth * i) // 4 for i in (1, 2, 3)) if arm == "m2" else ()
        if arm == "m2" and len(set(self.mid_layers)) != 3:
            raise ValueError("M2 needs three distinct layers")
        device = backbone.get_input_embeddings().weight.device
        with torch.random.fork_rng(devices=[]), torch.device("cpu"):
            torch.default_generator.manual_seed(READOUT_INIT_SEED)
            self.readout = nn.Sequential(
                nn.LayerNorm(width, elementwise_affine=False), nn.Linear(width, 32),
                nn.SiLU(), nn.Dropout(dropout), nn.Linear(32, 2),
            )
            torch.default_generator.manual_seed(seed)
            if self.prefix_slots:
                self.bridge = _Prefix(width, body_dim, dropout, backbone.config.initializer_range, arm == "m1")
            elif arm == "m2":
                self.bridge = _Mid(width, body_dim, self.mid_layers, dropout)
            else:
                self.bridge = nn.Identity()
        self.bridge.to(device=device, dtype=torch.float32)
        self.readout.to(device=device, dtype=torch.float32)

        # Keep the native Qwen mask, RoPE, final norm, and iteration logic.
        # Only the layer list is private; no hook or active batch is stored on
        # the shared backbone. The view borrows all weights already registered.
        decoder = copy.copy(backbone.model)
        decoder._modules = decoder._modules.copy()
        decoder.layers = nn.ModuleList([
            _DecoderBlock(layer, self.bridge.layers[str(i)] if i in self.mid_layers else None,
                          backbone.config.rms_norm_eps)
            for i, layer in enumerate(backbone.model.layers)
        ])
        object.__setattr__(self, "_decoder", decoder)

    def train(self, mode=True):
        super().train(mode)
        self.backbone.eval()
        return self

    def _hidden(self, input_ids, attention_mask, body):
        if input_ids.ndim != 2 or input_ids.shape[1] == 0:
            raise ValueError("Expected nonempty [batch, sequence] token IDs")
        if attention_mask is not None and attention_mask.shape != input_ids.shape:
            raise ValueError("attention_mask and input_ids must have the same shape")
        embeddings = self.backbone.get_input_embeddings()(input_ids)
        centered, gates = None, None
        with torch.autocast(device_type=embeddings.device.type, enabled=False):
            if self.arm in ("m1", "m2"):
                if body is None or body.shape != (input_ids.shape[0], self.body_dim):
                    raise ValueError(f"{self.arm} requires body shape [batch, {self.body_dim}]")
                centered = (body.to(device=embeddings.device, dtype=torch.float32) - 0.5) * 2
            if self.prefix_slots:
                prefix = self.bridge(input_ids.shape[0], centered).to(embeddings.dtype)
                embeddings = torch.cat((prefix, embeddings), dim=1)
                if attention_mask is not None:
                    valid = attention_mask.new_ones((input_ids.shape[0], self.prefix_slots))
                    attention_mask = torch.cat((valid, attention_mask), dim=1)
            elif self.arm == "m2":
                gates = self.bridge.gate(centered)
        outputs = self._decoder(
            inputs_embeds=embeddings, attention_mask=attention_mask, use_cache=False, return_dict=True,
            r6_gates=gates, r6_ckpt=self.checkpointing and self.training and torch.is_grad_enabled(),
        )
        return outputs.last_hidden_state[:, self.prefix_slots:, :]

    @staticmethod
    def _last(hidden, attention_mask):
        if attention_mask is None:
            return hidden[:, -1]
        pos = torch.arange(hidden.shape[1], device=hidden.device)
        last = torch.where(attention_mask.bool(), pos, -1).amax(dim=1)
        return hidden[torch.arange(hidden.shape[0], device=hidden.device), last]

    def encode(self, input_ids, attention_mask=None, body=None):
        return self._last(self._hidden(input_ids, attention_mask, body), attention_mask).float()

    def classify(self, hidden):
        with torch.autocast(device_type=hidden.device.type, enabled=False):
            return self.readout(hidden.float())

    def forward(self, input_ids, attention_mask=None, body=None):
        return self.classify(self.encode(input_ids, attention_mask, body))

    def native_logits(self, input_ids, attention_mask=None, body=None):
        hidden = self._hidden(input_ids, attention_mask, body)
        return self.backbone.lm_head(hidden).float()

    def native_last_logits(self, input_ids, attention_mask=None, body=None):
        hidden = self._last(self._hidden(input_ids, attention_mask, body), attention_mask)
        return self.backbone.lm_head(hidden[:, None, :])[:, 0, :].float()

    def small_state_dict(self):
        return {
            f"{name}.{key}": value.detach().to("cpu", copy=True)
            for name, module in (("bridge", self.bridge), ("readout", self.readout))
            for key, value in module.state_dict().items()
        }

    def load_small_state_dict(self, state):
        modules = {"bridge": self.bridge, "readout": self.readout}
        expected = {f"{name}.{key}" for name, mod in modules.items() for key in mod.state_dict()}
        if set(state) != expected:
            raise ValueError(f"Incompatible small checkpoint; key differences: {sorted(set(state) ^ expected)}")
        for name, module in modules.items():
            prefix = name + "."
            module.load_state_dict({k[len(prefix):]: v for k, v in state.items() if k.startswith(prefix)})
