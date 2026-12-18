# Mistral's vLLM fork on GB10 (sm_121), the real-weights reference for NemoChonk.
# The fork supports SM90 / SM100 only; patch_sm121.py routes sm_121 down its SM90 path.
FROM vllm/vllm-openai:nightly-5443de9e975463966b139b7d0432f074b3f0cfc2
ADD https://github.com/mistral/Mistral5-NemoChonk-Preview.git#16916ca8d880553d3fa46e40715654c1b6d2f2c3 /tmp/fork
RUN pip install --no-cache-dir -r /tmp/fork/requirements/common.txt -r /tmp/fork/requirements/cuda.txt
RUN cp -a /tmp/fork/vllm/. "$(python3 -c 'import vllm,os;print(os.path.dirname(vllm.__file__))')"/ && rm -rf /tmp/fork
COPY patch_sm121.py /opt/patch_sm121.py
RUN python3 /opt/patch_sm121.py && python3 -c "import vllm.models.mistral.mistral_large5.nvidia.model"
ENTRYPOINT []
