"""Replay Chinese follow-ups against one running OpenAI-compatible server."""
import argparse
import http.client
import json
import re
import time
import urllib.request

HISTORY = [
    {"role": "user", "content": "一加一等于几？"},
    {"role": "assistant", "content": "等于二。"},
]
PROMPTS = [
    "你好，请用中文介绍一下自己。",
    "请解释一下为什么天空是蓝色的。",
    "请继续，给出两个例子。",
    "请记住本次对话的验证码是 714209。只回复收到。",
    "我刚才告诉你的验证码是什么？只输出六位数字。",
]


def long_prompt():
    areas = ["东城", "西湖", "南山", "北郊", "滨江", "新港", "高新", "花园"]
    topics = ["降雨后交通流量下降", "地铁早高峰异常拥挤", "新开两条公交线路", "主干道维修临时封闭",
              "游客较上周明显增加", "社区医院延长服务时间", "夜市试行错峰经营", "沿河步道改造完成"]
    rows = [f"第{n+1}天，{areas[n*3%8]}片区{topics[(n*5+n//8)%8]}，"
            f"服务人数{300+n*37}，平均等候{3+n*7%21}分钟。" for n in range(32)]
    return ("下面是一个城市连续多日的运行记录，请完整阅读。" + "".join(rows)
            + "请结合上面所有数据，逐项比较各片区的变化、找出问题，提出有依据的建议并写成详细的中文分析报告，全文不少于八百字。")


def check(turn, answer, case="recall"):
    if not isinstance(answer, str) or not answer.strip():
        return "empty or missing answer"
    if re.search(r"[\x00-\x08\x0b\x0c\x0e-\x1f\ufffd\ud800-\udfff]", answer):
        return "invalid text"
    if re.search(r"([^\s]{1,32})\1{7,}", answer):
        return "repetition"
    if case != "recall":
        if case == "long-followup" and turn == 1:
            return None
        if len(re.findall(r"[一-鿿]", answer)) < 20:
            return "expected a Chinese report"
        return None
    if turn <= 3 and len(re.findall(r"[\u4e00-\u9fff]", answer)) < 5:
        return "expected Chinese prose"
    if turn == 2 and "散射" not in answer:
        return "missing scattering explanation"
    # In the original failing follow-up the model strung together many unrelated
    # short fragments with Markdown emphasis, without repeating a whole phrase.
    if turn == 3 and re.search(r"(?:[一-鿿]{1,5}[，。]){6,}", answer.replace("*", "")):
        return "fragmented follow-up"
    if turn == 4 and answer.strip().rstrip("。.!！") != "收到":
        return "unexpected acknowledgement"
    if turn == 5 and answer.strip() != "714209":
        return "incorrect recall or format"
    return None


def replay(args, output):
    case = args.case
    messages = HISTORY.copy() if case == "recall" else []
    prompts = PROMPTS if case == "recall" else [long_prompt()]
    if case == "long-followup":
        prompts.insert(0, "你好")
    for turn, prompt in enumerate(prompts, 1):
        limit = 128 if case == "recall" else (24 if turn < len(prompts) else 384)
        messages.append({"role": "user", "content": prompt})
        payload = dict(model=args.model, messages=messages, seed=42, temperature=0 if case == "recall" else 0.6,
                       max_tokens=limit, stream=False, chat_template_kwargs={"enable_thinking": False})
        req = urllib.request.Request(args.base_url.rstrip("/") + "/v1/chat/completions",
                                     data=json.dumps(payload).encode(),
                                     headers={"Content-Type": "application/json"})
        row = dict(case=case, turn=turn, prompt=prompt, model=args.model)
        start = time.monotonic()
        try:
            with urllib.request.urlopen(req, timeout=args.timeout) as response:
                data = json.loads(response.read().decode("utf-8"))
            choice = data["choices"][0]
            answer = choice["message"]["content"]
            timings = data.get("timings") or {}
            drafted = timings.get("draft_n")
            accepted = timings.get("draft_n_accepted")
            row.update(answer=answer, finish_reason=choice.get("finish_reason"),
                       timings=timings, usage=data.get("usage"),
                       acceptance=accepted / drafted if drafted and accepted is not None else None,
                       error=check(turn, answer, case))
        except (OSError, http.client.HTTPException, ValueError, KeyError, IndexError,
                TypeError, AttributeError) as exc:
            row["error"] = f"{type(exc).__name__}: {exc}"
        row["elapsed_ms"] = round((time.monotonic() - start) * 1000)
        print(json.dumps(row), file=output, flush=True)
        print(f"turn {turn}: {row['elapsed_ms']} ms, {row['error'] or 'ok'}", flush=True)
        if row["error"]:
            return 1
        messages.append({"role": "assistant", "content": answer})
    return 0


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base-url", default="http://127.0.0.1:8080")
    parser.add_argument("--case", choices=("recall", "long-first", "long-followup"), default="recall")
    parser.add_argument("--model", required=True)
    parser.add_argument("--timeout", type=float, default=120)
    parser.add_argument("--output", required=True)
    args = parser.parse_args()
    with open(args.output, "x", encoding="utf-8") as output:
        raise SystemExit(replay(args, output))
