from copy import copy

from ais_bench.benchmark.models.api_models.vllm_custom_api_chat import VLLMCustomAPIChat
from ais_bench.benchmark.registry import MODELS


@MODELS.register_module()
class VLLMRankAffinityChat(VLLMCustomAPIChat):
    def __init__(self, *args, dp_size, dp_endpoints=(), rank_header=True, **kwargs):
        if type(dp_size) is not int or dp_size < 1:
            raise ValueError("dp_size must be a positive integer")
        if dp_endpoints and len(dp_endpoints) != dp_size:
            raise ValueError("dp_endpoints must contain one endpoint per rank")
        super().__init__(*args, **kwargs)
        self.dp_size = dp_size
        self.dp_endpoints = tuple(dp_endpoints)
        self.rank_header = rank_header

    def _request_model(self, output):
        data_id = getattr(output, "data_id", None)
        if type(data_id) is not int or data_id < 0:
            raise ValueError(f"Rank affinity requires a nonnegative integer data_id, got {data_id!r}")
        rank = data_id % self.dp_size
        # Reuse AISBench response parsing and the session with request-local routing fields.
        model = copy(self)
        model.headers = self.headers.copy()
        if self.dp_endpoints:
            model.url = self.dp_endpoints[rank]
        elif self.rank_header:
            model.headers["X-data-parallel-rank"] = str(rank)
        return model

    async def stream_infer(self, request_body, output):
        await VLLMCustomAPIChat.stream_infer(self._request_model(output), request_body, output)

    async def text_infer(self, request_body, output):
        await VLLMCustomAPIChat.text_infer(self._request_model(output), request_body, output)
