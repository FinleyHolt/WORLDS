"""Cross-cutting plumbing any layer may call.

Home for utilities not tied to one domain package: the detection mask
codec (``mask_codec``), the wire format for masks between the SAM server and
its client, and the mask region (``mask_region``), a mask crop with the box
it sits in. Consumers import the submodule directly
(``from worlds.util.mask_codec import ...``).
"""
