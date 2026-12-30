import json
import unittest
from unittest.mock import patch

from pe_runtime import LocalServer, parse_answer, validate_references


def draft(count):
    return {"rewritten_prompt": "Blend " + " and ".join(f"<image{i}>" for i in range(1, count + 1)),
            "wh_ratio": "16:9", "ratio_follow": ""}


def response(answer, prefix=""):
    return {"choices": [{"finish_reason": "stop", "message": {"content": prefix + json.dumps(answer)}}]}


class RewriteRecoveryTests(unittest.TestCase):
    def test_nine_image_wrappers_are_recovered_without_retry(self):
        server = LocalServer()
        answer = draft(9)
        answer["rewritten_prompt"] += ' with the title "[Final] {text} </think>".'
        for prefix in ("[Final result]\n", "</think>\n", "<think>[draft] {bad}</think>\n",
                       "Here is the rewritten prompt:\n[最终结果]\n"):
            reply = response(answer, prefix + "```json\n")
            reply["choices"][0]["message"]["content"] += "\n```"
            with self.subTest(prefix=prefix), patch.object(server, "_post_completion", return_value=reply) as post:
                actual, info = server.complete("edit", "Combine.", ["same"] * 9, 42, 1)
                self.assertEqual(actual, answer)
                self.assertEqual(info["format_retries"], 0)
                self.assertEqual(post.call_count, 1)

    def test_wrappers_do_not_hide_broken_or_ambiguous_json(self):
        obj = json.dumps(draft(9))
        for raw in ("[" + obj + "]", "[" + obj, "[invalid " + obj + "]", "[true]" + obj,
                    '{"nested":' + obj, '{"wrong":1}' + obj, obj + obj, obj + "}",
                    obj[:-1], obj + "</think>", "<think>" + obj, "</think></think>" + obj,
                    "<think><think></think>" + obj, '{"wh_ratio":"4:3",' + obj[1:]):
            with self.subTest(raw=raw), self.assertRaises(ValueError):
                parse_answer(raw, "edit", 9)

    def test_strict_retry_is_a_targeted_edit_with_original_images_and_draft(self):
        for count in (1, 8):
            server = LocalServer()
            images = ["repeat"] * 8 + ["last"]
            replies = [response(draft(count)), response(draft(9))]
            with self.subTest(count=count), patch.object(server, "_post_completion", side_effect=replies) as post:
                answer, info = server.complete("edit", "Make a collage.", images, 42, 1)
                self.assertEqual(answer, draft(9))
                self.assertEqual(post.call_count, 2)
                retry = post.call_args.args[0]
                messages = retry["messages"]
                self.assertEqual([item["image_url"]["url"] for item in messages[1]["content"][:-1]], images)
                self.assertEqual(json.loads(messages[-2]["content"]), draft(count))
                self.assertIn("<image9>", messages[-1]["content"])
                self.assertNotIn("<image1>", messages[-1]["content"])
                self.assertFalse(retry["chat_template_kwargs"]["enable_thinking"])
                schema = retry["response_format"]["schema"]
                self.assertEqual(set(schema["required"]), set(answer))
                self.assertNotIn("<image10>", schema["properties"]["ratio_follow"]["enum"])
                self.assertEqual(info["missing_image_references"], [])
                self.assertEqual(info["repaired_image_references"], [f"<image{i}>" for i in range(count + 1, 10)])

    def test_strict_still_rejects_partial_repair(self):
        server = LocalServer()
        with patch.object(server, "_post_completion", side_effect=[response(draft(1)), response(draft(8))]):
            with self.assertRaisesRegex(ValueError, "after one retry.*missing .*<image9>.*response_chars="):
                server.complete("edit", "Combine.", ["same"] * 9, 42, 1)

    def test_subset_reports_omissions_without_adding_tags(self):
        server = LocalServer()
        with patch.object(server, "_post_completion", return_value=response(draft(8))) as post:
            answer, info = server.complete("edit", "Combine.", ["same"] * 9, 42, 1,
                                           reference_policy="allow_subset")
        self.assertEqual(post.call_count, 1)
        self.assertEqual(info["missing_image_references"], ["<image9>"])
        self.assertEqual(answer, draft(8))

    def test_subset_never_allows_unknown_malformed_or_empty_references(self):
        for prose in ("Keep the original.", 'Print the title "<image1>".', "<image1> <image10>",
                      "<image1> <IMAGE2>", "<image1> <image>", "<image1> <image02>"):
            with self.subTest(prose=prose), self.assertRaises(ValueError):
                validate_references({"rewritten_prompt": prose}, "edit", 9, set(), "allow_subset")
        with self.assertRaises(ValueError):
            validate_references(draft(1), "t2i", 0, set(), "allow_subset")
        with self.assertRaises(ValueError):
            validate_references(draft(9), "edit", 9, set(), "typo")

    def test_subset_is_preserved_through_translation(self):
        server = LocalServer()
        translation = response({"translated_prose": "调亮⟦QWEN_PE_LITERAL_IMAGE1_0__。"}, "</think>\n")
        with patch.object(server, "_post_completion", side_effect=[response(draft(1)), translation]):
            answer, info = server.complete("edit", "调亮。", ["a", "b"], 42, 1, "中文",
                                           reference_policy="allow_subset")
        self.assertEqual(answer["rewritten_prompt"], "调亮<image1>。")
        self.assertEqual(info["missing_image_references"], ["<image2>"])
