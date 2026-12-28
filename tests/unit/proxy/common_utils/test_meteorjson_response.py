import numpy as np
from fastapi import FastAPI
from fastapi.testclient import TestClient

from litellm.proxy.common_utils.meteorjson_response import MeteorJSONResponse


def test_proxy_json_round_trips_numeric_keys_and_numpy_embeddings() -> None:
    app = FastAPI()

    def embeddings() -> MeteorJSONResponse:
        return MeteorJSONResponse({7: {"model": "café", "embedding": np.array([0.5, -1.25], dtype=np.float32)}})

    app.add_api_route("/embeddings", embeddings, response_class=MeteorJSONResponse)
    response = TestClient(app).get("/embeddings")

    assert response.status_code == 200
    assert response.headers["content-type"] == "application/json"
    assert response.json() == {"7": {"model": "café", "embedding": [0.5, -1.25]}}
