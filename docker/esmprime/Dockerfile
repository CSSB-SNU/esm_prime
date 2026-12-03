FROM docker.io/pytorch/pytorch:1.12.1-cuda11.3-cudnn8-devel@sha256:dda4e7ce91e3f5b309233111b251e54cf47b44a742fe37c7f68d9429321fa0f9 AS builder
WORKDIR /build
ARG MAX_JOBS=2
ENV MAX_JOBS=${MAX_JOBS} PIP_DISABLE_PIP_VERSION_CHECK=1
# These revisions match the ESMFold v1 inference environment and TM-score tool.
ARG FAIR_ESM_REV=2b369911bb5b4b0dda914521b9475cad1656b2ac
ARG OPENFOLD_REV=4b41059694619831a7db195b7e0988fc4ff3a307
ARG USALIGN_REV=92b0ad0942e525aad7491a9b5c9688b02853355c

RUN python -c 'import sys, urllib.request as u; u.urlretrieve("https://codeload.github.com/facebookresearch/esm/tar.gz/" + sys.argv[1], "esm.tar.gz")' "$FAIR_ESM_REV" \
 && mkdir esm && tar -xzf esm.tar.gz -C esm --strip-components=1 \
 && python -m pip wheel --no-deps --no-build-isolation --wheel-dir=/wheels ./esm
RUN python -c 'import sys, urllib.request as u; u.urlretrieve("https://codeload.github.com/aqlaboratory/openfold/tar.gz/" + sys.argv[1], "openfold.tar.gz")' "$OPENFOLD_REV" \
 && mkdir openfold && tar -xzf openfold.tar.gz -C openfold --strip-components=1 \
 && python -m pip wheel --no-deps --no-build-isolation --wheel-dir=/wheels ./openfold
RUN python -c 'import sys, urllib.request as u; u.urlretrieve("https://codeload.github.com/pylelab/USalign/tar.gz/" + sys.argv[1], "usalign.tar.gz")' "$USALIGN_REV" \
 && mkdir usalign && tar -xzf usalign.tar.gz -C usalign --strip-components=1 \
 && g++ -O3 -o /build/USalign usalign/USalign.cpp -lm
RUN python -m pip wheel --wheel-dir=/wheels numpy==1.21.5 scipy==1.7.1 biopython==1.79 \
       dm-tree==0.1.6 einops==0.6.1 ml-collections==0.1.0 omegaconf==2.3.0

# OpenFold imports its logging callbacks when its package is imported.
ARG DLLOGGER_REV=0540a43971f4a8a16693a9de9de73c1072020769
RUN python -c 'import sys, urllib.request as u; u.urlretrieve("https://codeload.github.com/NVIDIA/dllogger/tar.gz/" + sys.argv[1], "dllogger.tar.gz")' "$DLLOGGER_REV" \
 && mkdir dllogger && tar -xzf dllogger.tar.gz -C dllogger --strip-components=1 \
 && python -m pip wheel --no-deps --no-build-isolation --wheel-dir=/wheels ./dllogger

FROM docker.io/pytorch/pytorch:1.12.1-cuda11.3-cudnn8-runtime@sha256:0bc0971dc8ae319af610d493aced87df46255c9508a8b9e9bc365f11a56e7b75
ENV TORCH_HOME=/cache/torch PYTHONDONTWRITEBYTECODE=1 PIP_DISABLE_PIP_VERSION_CHECK=1
COPY --from=builder /wheels /tmp/wheels
RUN python -m pip install --no-cache-dir --no-index --find-links=/tmp/wheels \
       fair-esm openfold dllogger numpy==1.21.5 scipy==1.7.1 biopython==1.79 dm-tree==0.1.6 \
       einops==0.6.1 ml-collections==0.1.0 omegaconf==2.3.0 \
 && python -m pip install --no-cache-dir torch==1.12.1 pytorch-lightning==1.5.10 \
       torchmetrics==0.11.4 fsspec==2023.1.0 tensorboard==2.11.2 protobuf==3.20.3 \
 && rm -rf /tmp/wheels \
 && python -c 'from esm.esmfold.v1.esmfold import ESMFold; import attn_core_inplace_cuda'
# The reference environment used PyTorch cu113 with NVIDIA's 11.10.3.66 cuBLAS.
# Match this separately because it affects Default ESMFold's FP16 predictions.
RUN python -c 'import urllib.request as u; u.urlretrieve("https://conda.anaconda.org/nvidia/linux-64/libcublas-11.10.3.66-0.tar.bz2", "/tmp/cublas.tar.bz2")' \
 && echo '14c30da20a9c1519ec5358f493222913ede2fa1048b9c65cfdf29e4c1df4b057  /tmp/cublas.tar.bz2' | sha256sum -c - \
 && tar --no-same-owner -xjf /tmp/cublas.tar.bz2 -C /opt/conda lib/ \
 && rm /tmp/cublas.tar.bz2
COPY --from=builder /build/USalign /usr/local/bin/USalign
COPY --from=builder /build/usalign/LICENSE /usr/local/share/licenses/USalign/LICENSE
COPY esmprime.py /opt/esmprime/esmprime.py
WORKDIR /work
ENTRYPOINT ["python", "/opt/esmprime/esmprime.py"]
CMD ["--help"]
