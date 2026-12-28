FROM birensupa-smartinfer-vllm:26.06.01-py310-pt2.9.0-c063s001t001b24387-br1xx
COPY w310 /opt/hy41-build/w310
COPY hy_v4_flash /opt/hy41-build/hy_v4_flash
COPY transformers /opt/hy41-build/transformers
COPY latent_attention.py /opt/hy41-build/latent_attention.py
COPY sitecustomize.py /opt/hy41-build/sitecustomize.py
COPY install.py /opt/hy41-build/install.py
RUN /usr/bin/python3 /opt/hy41-build/install.py
ENV PYTHONPATH=/opt/hy41-stack
