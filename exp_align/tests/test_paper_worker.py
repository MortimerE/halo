"""Verify the bounded policy worker without loading weights."""

import json
import unittest
from unittest.mock import patch

from exp_align.eval import paper_policy, paper_worker
from exp_align.tests.test_paper_policy import request


class WorkerTests(unittest.TestCase):
    def test_gpu_worker_uses_the_pinned_typed_request(self):
        with patch.object(paper_worker.qwen_compare, "Predictor") as predictor:
            worker = paper_worker.Worker("q3")
            info = paper_policy.info("q3")
            predictor.assert_called_once_with(
                "q3",
                info["run_seed"],
                info["sampling"]["temperature"],
                sampling={k: v for k, v in info["sampling"].items() if k not in {"temperature", "max_tokens"}},
            )
            backend = predictor.return_value
            backend.chat_completion.return_value = {"model": info["model"]}
            body = {
                "model": info["model"],
                "messages": [{"role": "system", "content": "Minecraft"}, {"role": "user", "content": "Who?"}],
                **info["sampling"],
                "chat_template_kwargs": {"enable_thinking": False},
            }
            self.assertEqual(worker.complete(body)["run_seed"], info["run_seed"])
            backend.chat_completion.assert_called_once_with(body, arm="typed")
            for wrong in ({"temperature": 1.0}, {"model": "other"}, {"max_tokens": 300}, {"tools": []}):
                with self.assertRaises(ValueError):
                    worker.complete({**body, **wrong})
            self.assertEqual(backend.chat_completion.call_count, 1)

    def test_request_round_trip_and_missing_metadata(self):
        with patch.dict("os.environ", {}, clear=True), patch("http.client.HTTPConnection") as http:
            model = paper_policy.Model("q3", "http://127.0.0.1:8912/v1/chat/completions")
            response = http.return_value.getresponse.return_value
            response.status = 200
            response.read.return_value = json.dumps({"choices": []}).encode()
            with self.assertRaises(RuntimeError):
                model.choose(request(), [])
