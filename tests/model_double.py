"""Adapt existing scientific fixtures to the prepared-request test boundary."""
from inspect import Parameter, signature


def model_double(propose):
    def call(request):
        params = signature(propose).parameters
        options = {"images": list(request.images), "max_output_tokens": request.output_limit,
                   "thinking_budget": request.thinking_budget,
                   "prepared": request}
        if not any(p.kind == Parameter.VAR_KEYWORD for p in params.values()):
            options = {k: v for k, v in options.items() if k in params}
        return propose(request.response_model, request.system, request.payload, request.model, **options)
    return call
