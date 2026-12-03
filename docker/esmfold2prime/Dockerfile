# syntax=docker/dockerfile:1.7
ARG BASE=nvcr.io/nvidia/pytorch:25.12-py3@sha256:11e9976339d08669ede155cdbc601b1df5f57772fcee772b23527efc54e05602
FROM ${BASE} AS build

ADD https://github.com/Biohub/esm.git#917af90b624535eed1e072d343c717e3ec11fef4 /src/esm
# Public mirror of the Biohub Transformers commit used for evaluation.
ADD https://github.com/TigerWindWood/transformers.git#3a8956fb4d4ea16b0ec8e71deef2c2909b6a5cbf /src/transformers
ADD https://github.com/pylelab/USalign.git#177cc8a2bbd3e2a6e9c5faaaa4ff5dfa1e6048f7 /src/usalign
RUN make -C /src/usalign USalign

# Apply the ESMC rotary-embedding change from manuscript revision 7de47f5.
RUN patch --fuzz=0 -d /src/transformers -p1 <<'PATCH'
diff --git a/src/transformers/models/esmc/modeling_esmc.py b/src/transformers/models/esmc/modeling_esmc.py
index f48a6ac..468d353 100644
--- a/src/transformers/models/esmc/modeling_esmc.py
+++ b/src/transformers/models/esmc/modeling_esmc.py
@@ -57 +57 @@ try:
-    from flash_attn.ops.triton.rotary import apply_rotary as apply_triton_rotary
+    from flash_attn.layers.rotary import apply_rotary_emb
@@ -61 +61 @@ except ImportError:
-    apply_triton_rotary = None  # type: ignore[assignment]
+    apply_rotary_emb = None  # type: ignore[assignment]
@@ -267,2 +267,8 @@ def _apply_rotary_emb_torch(
-    cos = cos[:seqlen].unsqueeze(1).repeat(1, 1, 2)
-    sin = sin[:seqlen].unsqueeze(1).repeat(1, 1, 2)
+    cos = cos[:seqlen].unsqueeze(1)
+    sin = sin[:seqlen].unsqueeze(1)
+    if interleaved:
+        cos = cos.repeat_interleave(2, dim=-1)
+        sin = sin.repeat_interleave(2, dim=-1)
+    else:
+        cos = cos.repeat(1, 1, 2)
+        sin = sin.repeat(1, 1, 2)
@@ -425,2 +431,10 @@ class RotaryEmbedding(nn.Module):
-            q_rot = apply_triton_rotary(q, cos, sin, interleaved=self.interleaved)  # type: ignore[misc]
-            k_rot = apply_triton_rotary(k, cos, sin, interleaved=self.interleaved)  # type: ignore[misc]
+            # Use FlashAttention's autograd-aware wrapper out-of-place. Calling
+            # the raw Triton kernel directly drops the RoPE Jacobian from the
+            # backward graph, and in-place rotation of Q/K views has the same
+            # straight-through-gradient failure mode.
+            q_rot = apply_rotary_emb(  # type: ignore[misc]
+                q, cos, sin, interleaved=self.interleaved, inplace=False
+            )
+            k_rot = apply_rotary_emb(  # type: ignore[misc]
+                k, cos, sin, interleaved=self.interleaved, inplace=False
+            )
@@ -444 +458 @@ class _TritonRotaryEmbedding(RotaryEmbedding):
-        """Apply RoPE in-place to a packed ``(N, 3, n_heads, head_dim)`` tensor."""
+        """Apply RoPE to a packed ``(N, 3, n_heads, head_dim)`` tensor."""
@@ -447 +461 @@ class _TritonRotaryEmbedding(RotaryEmbedding):
-        assert apply_triton_rotary is not None
+        assert apply_rotary_emb is not None
@@ -449 +463 @@ class _TritonRotaryEmbedding(RotaryEmbedding):
-        apply_triton_rotary(
+        q_rot = apply_rotary_emb(
@@ -455 +469,2 @@ class _TritonRotaryEmbedding(RotaryEmbedding):
-            inplace=True,
+            interleaved=self.interleaved,
+            inplace=False,
@@ -457 +472 @@ class _TritonRotaryEmbedding(RotaryEmbedding):
-        apply_triton_rotary(
+        k_rot = apply_rotary_emb(
@@ -463 +478,2 @@ class _TritonRotaryEmbedding(RotaryEmbedding):
-            inplace=True,
+            interleaved=self.interleaved,
+            inplace=False,
@@ -465 +481 @@ class _TritonRotaryEmbedding(RotaryEmbedding):
-        return qkv
+        return torch.stack((q_rot, k_rot, qkv[:, 2]), dim=1)
PATCH

RUN echo '33bf4b83b4832681f8f69017d4e0e1cf5136422ff4a937cccfe48f1467c7fddc  /src/transformers/src/transformers/models/esmc/modeling_esmc.py' | sha256sum -c -
# Use the CUDA, Torch, Transformer Engine and FlashAttention builds in the base image.
RUN PIP_CONSTRAINT= python3 -m pip install --no-deps --no-build-isolation --no-compile --no-cache-dir \
    --only-binary=:all: --target=/opt/esmfold2prime/python /src/esm /src/transformers \
    accelerate==1.14.0 biopython==1.88 biotite==1.7.1 biotraj==1.2.2 brotli==1.1.0 \
    boto3==1.43.70 botocore==1.43.70 cloudpathlib==0.24.0 huggingface-hub==0.36.2 \
    jmespath==1.1.0 msgpack-numpy==0.4.8 rdkit==2026.3.5 s3transfer==0.19.2 \
    tenacity==9.1.4 zstd==1.5.7.2

FROM ${BASE}
COPY --from=build /opt/esmfold2prime/python /opt/esmfold2prime/python
COPY --from=build /src/usalign/USalign /usr/local/bin/USalign
COPY --from=build /src/usalign/LICENSE /usr/local/share/licenses/USalign/LICENSE
COPY esmfold2prime.py esmc_lora.py /opt/esmfold2prime/
ADD --chmod=0444 --checksum=sha256:9ff44b1927c6b9198e38ffe0928706827a09a350c15530beeeabebfa88038fc5 \
    https://huggingface.co/biohub/ESMFold2/resolve/8fc3ff471022fdce52c77030685eb775de0c00a3/ccd.pkl \
    /opt/esmfold2prime/ccd.pkl

ENV PYTHONPATH=/opt/esmfold2prime/python \
    PYTHONNOUSERSITE=1 \
    HF_HOME=/cache/huggingface \
    ESMCFOLD_CCD_PATH=/opt/esmfold2prime/ccd.pkl \
    TRITON_PTXAS_PATH=/usr/local/cuda/bin/ptxas \
    USER=esmfold2prime \
    HOME=/tmp
WORKDIR /work
ENTRYPOINT ["/opt/nvidia/nvidia_entrypoint.sh", "python3", "/opt/esmfold2prime/esmfold2prime.py"]
