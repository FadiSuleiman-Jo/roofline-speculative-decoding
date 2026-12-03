#!/usr/bin/env python3
"""Run the whole pipeline on a tiny random Qwen3 model with synthetic data: no downloads, ~1-2 minutes.

    python selftest.py            # uses the GPU if there is one

Checks: the decoder + output layer reproduce the model's logits, layer hooks capture the right hidden
states, all variants start identical (zero-init heads), the base model's weights never change,
a stopped-and-resumed run ends bit-identical to an uninterrupted one (on CPU; on GPU nearly so),
exported heads load and propose valid tokens, and the full-vocabulary mode works.
"""
import argparse
import csv
import importlib.util
import os
import random
import shutil
import sys
import tempfile

# Python randomises string hashing per run, which changes the synthetic data (set order) and so the
# tiny model's numbers. Restart once with a fixed seed so every self-test run is the same.
if __name__ == "__main__" and os.environ.get("PYTHONHASHSEED") != "0":
    os.execve(sys.executable, [sys.executable, os.path.abspath(__file__)] + sys.argv[1:],
              dict(os.environ, PYTHONHASHSEED="0"))

import torch

import bench_baseline
import bench_controller
import build_head_vocab
import common
import compare_ctx
import compare_serving
import controller
import eval_heads
import heads as H
import make_eval_sets
import prepare_data
import profile_attention
import serve_bench
import serve_engine
import sim_controller
import hpc_bench
import plot_hpc
import spec_decode
import summarize
import test_decoder
import train_heads

WORDS = ("the of and a to in is was for on that with as by it at from are an be this which or have had "
         "student teacher energy water planet cell number system history river city light time school "
         "learn grow study measure explain observe change move build write read compute").split()


def sentence(rng):
    kind = rng.random()
    if kind < 0.35:  # counting: very predictable for heads
        s = rng.randint(1, 60)
        return ", ".join(str(i) for i in range(s, s + rng.randint(4, 9))) + "."
    if kind < 0.55:  # a fixed template
        a, b = rng.randint(2, 40), rng.randint(2, 40)
        return f"If you add {a} and {b}, you get {a + b}."
    return " ".join(rng.choice(WORDS) for _ in range(rng.randint(5, 14))).capitalize() + "."


def doc(rng, n):
    return " ".join(sentence(rng) for _ in range(n))


def fake_dataset(path, name, split, streaming, revision="main"):
    rng = random.Random(hash((path, split)) % 2**31)
    if "fineweb" in path:
        return ({"text": doc(rng, rng.randint(3, 12))} for _ in range(100000))
    if "wikitext" in path:
        def lines():
            for a in range(4000):
                yield {"text": f" = Article {a} = \n"}
                yield {"text": ""}
                for _ in range(rng.randint(2, 4)):
                    yield {"text": " " + doc(rng, rng.randint(4, 8)) + " \n"}
        return lines()
    if "gpqa" in path.lower():  # SuperGPQA (single train split)
        def gpqa_rows():
            for i in range(60):
                a = rng.randint(2, 40)
                yield {"question": f"What is {a} times 2?", "options": [str(2 * a + d) for d in range(-3, 7)],
                       "answer": str(2 * a), "answer_letter": "D", "discipline": ["Science", "Law"][i % 2]}
        return list(gpqa_rows()) if not streaming else gpqa_rows()
    if "mmlu" in path.lower():  # MMLU-Pro (validation with chain of thought, test)
        def mmlu_rows():
            for i in range(20 if split == "validation" else 80):
                a = rng.randint(2, 40)
                yield {"question": f"What is {a} plus {a}?", "options": [str(a + a + d) for d in range(-2, 8)],
                       "answer": "C", "answer_index": 2, "category": ["math", "physics", "law"][i % 3],
                       "cot_content": f"A: Let's think step by step. {a} + {a} = {2 * a}. The answer is (C)."}
        return list(mmlu_rows()) if not streaming else mmlu_rows()
    if "gsm8k" in path:
        def problems():
            for _ in range(300):
                a, b = rng.randint(2, 50), rng.randint(2, 50)
                yield {"question": f"Tom has {a} apples and buys {b} more. How many apples does he have?",
                       "answer": f"He has {a} + {b} = <<{a}+{b}={a + b}>>{a + b} apples.\n#### {a + b}"}
        return problems() if streaming else list(problems())
    raise ValueError(path)


def build_tiny_model(model_dir, device):
    from tokenizers import Tokenizer, decoders, models, pre_tokenizers, trainers
    from transformers import PreTrainedTokenizerFast, Qwen3Config, Qwen3ForCausalLM

    rng = random.Random(0)
    corpus = [doc(rng, 6) for _ in range(3000)]
    tk = Tokenizer(models.BPE())
    tk.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False)
    tk.decoder = decoders.ByteLevel()
    tk.train_from_iterator(corpus, trainers.BpeTrainer(vocab_size=800, special_tokens=["<|endoftext|>"],
                                                       initial_alphabet=pre_tokenizers.ByteLevel.alphabet()))
    tok = PreTrainedTokenizerFast(tokenizer_object=tk, eos_token="<|endoftext|>", pad_token="<|endoftext|>")
    tok.save_pretrained(model_dir)
    eos = tok.eos_token_id
    cfg = Qwen3Config(vocab_size=len(tok) + 40,  # output layer larger than the tokenizer, like real Qwen3
                      hidden_size=64, intermediate_size=128, num_hidden_layers=4, num_attention_heads=4,
                      num_key_value_heads=2, head_dim=16, max_position_embeddings=2048, tie_word_embeddings=True,
                      bos_token_id=eos, eos_token_id=eos, pad_token_id=eos)
    torch.manual_seed(0)
    model = Qwen3ForCausalLM(cfg).to(device)
    # a few hundred steps of pre-training so the "base model" has real predictions to imitate
    ids = torch.tensor(tok("<|endoftext|>".join(corpus), add_special_tokens=False).input_ids)
    L = 128
    blocks = ids[: (len(ids) // L) * L].view(-1, L)
    opt = torch.optim.AdamW(model.parameters(), lr=3e-3)
    model.train()
    for step in range(250):
        batch = blocks[torch.randint(0, blocks.shape[0], (16,))].to(device)
        loss = model(input_ids=batch, labels=batch).loss
        loss.backward()
        opt.step()
        opt.zero_grad()
    print(f"tiny base model pre-trained, final loss {loss.item():.2f}")
    model.eval()
    model.save_pretrained(model_dir)
    common.save_json(os.path.join(model_dir, "BASE_MODEL.json"), {"repo": "selftest/tiny-qwen3", "revision": "local"})


def check_clean_rules(tok, check):
    """The answer-cutting rules, on hand-made answers."""
    enc = lambda t: tok(t, add_special_tokens=False).input_ids
    dec = tok.decode
    clean = make_eval_sets.clean_answer
    p = enc("Question: Tom has 2 apples. How many?\nAnswer:")
    g = enc(" He has 2 + 3 = 5 apples.\n#### 5\n\nQuestion: Next one here")
    c, why = clean("gsm8k", p, g, tok)
    check("cut rule: gsm8k ends after '#### N'", why == "answer_end" and dec(g[:c]).rstrip().endswith("#### 5"),
          repr(dec(g[:c])))
    g = enc(" Because 2 + 2 = 4. The answer is (C).\n\nQuestion: What else")
    c, why = clean("mmlu_pro", p, g, tok)
    check("cut rule: multiple choice ends after 'The answer is (X).'",
          why == "answer_end" and dec(g[:c]).endswith("The answer is (C)."), repr(dec(g[:c])))
    g = enc(" So the answer is Avogadro's number.\n\nQuestion: What else")
    c, why = clean("mmlu_pro", p, g, tok)
    check("cut rule: 'the answer is A<word>' is not an answer marker", why == "next_item", repr(dec(g[:c])))
    g = enc(" It is four apples in total\n\nQuestion: What else is here")
    c, why = clean("gsm8k", p, g, tok)
    check("cut rule: stop before the next 'Question:'", why == "next_item" and "Question" not in dec(g[:c]),
          repr(dec(g[:c])))
    a, b = list(range(100, 112)), list(range(200, 207))
    c, why = clean("gsm8k", [1, 2, 3], a + b + a + b, tok)
    check("cut rule: loop guard cuts at the first repeated 12-token stretch", (c, why) == (19, "loop"), f"{c} {why}")
    x = list(range(300, 312))
    c, why = clean("wikitext", [5, 6] + x + [7], [400, 401, 402] + x + [403], tok)
    c2, why2 = clean("gsm8k", [5, 6] + x + [7], [400, 401, 402] + x + [403], tok)
    check("cut rule: copying the prompt stops WikiText answers only",
          (c, why) == (3, "copy") and why2 == "max_tokens", f"{why} / {why2}")
    c, why = clean("gsm8k", p, [400, 401, tok.eos_token_id], tok)
    check("cut rule: a natural end of text is kept as 'eos'", (c, why) == (3, "eos"))

    class PieceTok:
        """Qwen's tokenizer writes ').\\n\\n' as ONE token; the tiny test tokenizer doesn't, so fake it."""
        eos_token_id = 0
        pieces = ["<eos>", " Because", " 2", " +", " 2", " =", " 4", ".", " The", " answer", " is", " (",
                  "C", ").\n\n", "Question", ":", " What", " else"]

        def decode(self, ids):
            return "".join(self.pieces[i] for i in ids)

    pt = PieceTok()
    g = list(range(1, len(pt.pieces)))
    c, why = clean("mmlu_pro", [1], g, pt)
    check("cut rule: answer marker kept whole when ').\\n\\n' is one token",
          why == "answer_end" and pt.decode(g[:c]).rstrip().endswith("The answer is (C)."), repr(pt.decode(g[:c])))
    g = [8, 9, 10, 13, 14, 15, 16, 17]  # " The answer is).\n\nQuestion: What else": no letter, so no marker
    c, why = clean("mmlu_pro", [1], g, pt)
    check("cut rule: without a marker the next 'Question:' still cuts", why == "next_item" and c == 3,
          f"{c} {why} {pt.decode(g[:c])!r}")


def heads_equal(path_a, path_b):
    a = torch.load(path_a, weights_only=False)["state_dict"]
    b = torch.load(path_b, weights_only=False)["state_dict"]
    return max(float((a[k].float() - b[k].float()).abs().max()) for k in a)


def synthetic_traces(src_sets, out_dir, traces_path, K=4, n=10, answer=18, variant="teacher_kl_ml", seed=0):
    """The tiny model's clean answers are a few tokens long, too short for acceptance traces. For the controller
    simulator, write eval sets with longer answers and random acceptance traces (each group its own acceptance
    rate, so the per-group and per-batch lookups differ)."""
    gen = torch.Generator().manual_seed(seed)
    d = torch.load(src_sets, weights_only=False)
    sets, tr = {}, {}
    for gi, (g, st) in enumerate(d["sets"].items()):
        seqs, starts = [], []
        for i in range(n):
            j = i % len(st["seqs"])
            a = int(st["starts"][j])
            seqs.append(torch.cat([st["seqs"][j][:a + 1], torch.randint(5, 50, (answer + i,), generator=gen)]))
            starts.append(a)
        sets[g] = dict(st, seqs=seqs, starts=torch.tensor(starts), cut=torch.tensor([answer + i for i in range(n)]))
        segs = [answer + i - K for i in sorted(range(n), key=lambda i: seqs[i].numel())]
        tr[f"gen_{g}"] = {"segments": segs,
                          "match": {variant: torch.rand(K, sum(segs), generator=gen) < 0.85 - 0.2 * gi}}
    os.makedirs(out_dir, exist_ok=True)
    torch.save(dict(d, sets=sets), os.path.join(out_dir, "eval_sets.pt"))
    torch.save({"K": K, "variants": [variant], "sets": tr}, traces_path)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--dir", default=None, help="work directory (default: a temporary one, deleted afterwards)")
    ap.add_argument("--keep", action="store_true")
    args = ap.parse_args(argv)
    work = args.dir or tempfile.mkdtemp(prefix="qwen_heads_selftest_")
    os.makedirs(work, exist_ok=True)
    device = common.pick_device()
    print(f"self-test in {work} on {device}")
    model_dir, data = os.path.join(work, "model"), os.path.join(work, "data")
    common.load_hf_dataset = fake_dataset
    common.dataset_revision = lambda repo, revision="main": "selftest"
    ok = []

    def check(name, cond, detail=""):
        ok.append(bool(cond))
        print(f"[{'PASS' if cond else 'FAIL'}] {name} {detail}")

    try:
        build_tiny_model(model_dir, device)

        # hooks capture the residual stream after the chosen layers
        model, tok = common.load_base(model_dir, dtype=torch.float32, device=device)
        ids = tok("1, 2, 3, 4, 5, 6. If you add 3 and 4, you get 7.", return_tensors="pt").input_ids.to(device)
        ref = model(input_ids=ids, output_hidden_states=True, use_cache=False)
        layers = H.extra_layer_ids(common.num_layers(model))
        f = common.base_features(model, ids, layers, want_teacher=True, chunk=5)
        err_h = max(float((f["extras"][j] - ref.hidden_states[i + 1]).abs().max()) for j, i in enumerate(layers))
        err_l = float((model.get_output_embeddings()(f["h"]) - ref.logits).abs().max())
        err_lse = float((f["lse"] - torch.logsumexp(ref.logits.float(), -1)).abs().max())
        check("layer hooks match output_hidden_states", err_h < 1e-4, f"(max err {err_h:.2e})")
        check("decoder + lm_head reproduce the logits", err_l < 1e-4, f"(max err {err_l:.2e})")
        check("chunked greedy/logsumexp match", bool((f["greedy"] == ref.logits.argmax(-1)).all()) and err_lse < 1e-3)
        del model

        prepare_data.main(["--model_dir", model_dir, "--out", data, "--fineweb_tokens", "60k", "--val_tokens", "8k",
                           "--wikitext_tokens", "12k", "--gsm8k_epochs", "1", "--batch_docs", "64"])
        meta = common.load_json(os.path.join(data, "meta.json"))
        check("train.bin / val.bin written", meta["train_tokens"] > 60000 and meta["val_tokens"] >= 8000,
              f"({meta['train_tokens']} train, {meta['val_tokens']} val tokens)")

        make_eval_sets.main(["--model_dir", model_dir, "--out", os.path.join(data, "eval_sets.pt"), "--n_prompts", "6",
                             "--prompt_tokens", "16", "--new_tokens", "24", "--bs", "4",
                             "--head_vocab", os.path.join(work, "vocab", "head_vocab.pt")])
        check_clean_rules(tok, check)
        ev_path = os.path.join(data, "eval_sets.pt")
        ev = torch.load(ev_path, weights_only=False)["sets"]
        reasons_ok = all(sum(s["stats"]["cut_reasons"].values()) == s["stats"]["prompts"] for s in ev.values())
        lens_ok = all(len(seq) == st + 1 + c for s in ev.values() for seq, st, c in zip(s["seqs"], s["starts"], s["cut"]))
        check("eval sets: every answer has a cut reason and is stored cut", reasons_ok and lens_ok,
              "(" + "; ".join(f"{n}: {s['stats']['cut_reasons']}" for n, s in ev.items()) + ")")
        make_eval_sets.main(["--model_dir", model_dir, "--out", ev_path, "--recut", "--head_vocab", "none"])
        ev2 = torch.load(ev_path, weights_only=False)["sets"]
        check("make_eval_sets --recut reproduces the same clean answers",
              all(torch.equal(a, b) for n in ev for a, b in zip(ev[n]["seqs"], ev2[n]["seqs"])))
        build_head_vocab.main(["--model_dir", model_dir, "--data_dir", data, "--out", os.path.join(work, "vocab"),
                               "--pred_tokens", "8k", "--val_tokens", "4k", "--seq_len", "128", "--chunk", "100",
                               "--candidates", "64", "128", "256", "512", "--target", "0.9"])
        vocab_ids = torch.load(os.path.join(work, "vocab", "head_vocab.pt"))["ids"]
        check("head vocabulary is a multiple of 128 or the full vocabulary", vocab_ids.numel() % 128 == 0 or
              vocab_ids.numel() == len(tok) + 40, f"({vocab_ids.numel()} tokens)")

        bench_baseline.main(["--model_dir", model_dir, "--data_dir", data, "--head_vocab",
                             os.path.join(work, "vocab", "head_vocab.pt"), "--out", os.path.join(work, "results"),
                             "--batch_sizes", "1", "4", "--new_tokens", "16", "--repeats", "2", "--context", "64",
                             "--verify_reps", "3", "--check_tokens", "12"])
        bmeta = common.load_json(os.path.join(work, "results", "baseline_meta.json"))
        check("baseline: our decoding loop == HF generate, multi-token pass == single steps, cache crop",
              bmeta["check"]["passed"], f"({bmeta['check']})")
        vc_rounds = list(csv.DictReader(open(os.path.join(work, "results", "verify_cost_rounds.csv"))))
        check("baseline: AR and verification-cost tables written (3 rounds, median reported)",
              os.path.exists(os.path.join(work, "results", "baseline_ar.csv")) and len(bmeta["verify_cost"]) == 10
              and len(vc_rounds) == 30 and all(r["break_even_min"] <= r["break_even_tokens_per_pass"]
                                                <= r["break_even_max"] for r in bmeta["verify_cost"]))
        # a batch that does not fit must be recorded as OOM and the larger ones skipped, not crash the run
        real_gen, real_vc = bench_baseline.generate_ar, bench_baseline.verify_cost

        def gen_oom(model, ids, *a, **kw):
            if ids.shape[0] >= 4:
                raise torch.cuda.OutOfMemoryError("simulated")
            return real_gen(model, ids, *a, **kw)

        def vc_oom(model, sub_ids, blocks, B, *a, **kw):
            if B >= 4:
                raise torch.cuda.OutOfMemoryError("simulated")
            return real_vc(model, sub_ids, blocks, B, *a, **kw)

        bench_baseline.generate_ar, bench_baseline.verify_cost = gen_oom, vc_oom
        try:
            bench_baseline.main(["--model_dir", model_dir, "--data_dir", data, "--head_vocab", "none",
                                 "--out", os.path.join(work, "results_oom"), "--batch_sizes", "1", "4", "8",
                                 "--new_tokens", "8", "--repeats", "1", "--context", "32", "--verify_reps", "2",
                                 "--verify_rounds", "2", "--skip_check"])
        finally:
            bench_baseline.generate_ar, bench_baseline.verify_cost = real_gen, real_vc
        st = {}
        for r in csv.DictReader(open(os.path.join(work, "results_oom", "baseline_ar.csv"))):
            st.setdefault((r["group"], r["batch"]), set()).add(r["status"])
        om = common.load_json(os.path.join(work, "results_oom", "baseline_meta.json"))
        # sdpa_fold: the tiny model shares each KV head between 2 query heads, like Qwen3-1.7B
        m32, _ = bench_baseline.load_base(model_dir, torch.float32, device)
        c = profile_attention.check_fold(m32, tok, [ids[0].tolist(), ids[0, :9].tolist(), ids[0, :3].tolist(),
                                                    ids[0, :15].tolist()],
                                         bench_baseline.read_blocks(os.path.join(data, "val.bin"), 140, 4), device, 16)
        check("sdpa_fold == sdpa on padded batches (greedy tokens and 1/2/5-token passes, float32)",
              c["greedy_same"] == c["greedy_total"] and c["argmax_same"] == c["argmax_total"]
              and c["max_logit_diff"] < 1e-4, f"(max logit diff {c['max_logit_diff']:.1e})")
        del m32
        bench_baseline.main(["--model_dir", model_dir, "--data_dir", data, "--head_vocab", "none", "--attn", "sdpa_fold",
                             "--out", os.path.join(work, "results_fold"), "--batch_sizes", "1", "4",
                             "--new_tokens", "8", "--repeats", "1", "--context", "32", "--verify_reps", "2",
                             "--verify_rounds", "1", "--check_tokens", "12"])
        fm = common.load_json(os.path.join(work, "results_fold", "baseline_meta.json"))
        check("baseline with --attn sdpa_fold: loop == HF generate, multi-token pass == single steps",
              fm["check"]["passed"], f"({fm['check']})")
        prof_dir = os.path.join(work, "results", "profile")
        profile_attention.main(["--model_dir", model_dir, "--data_dir", data, "--out", prof_dir,
                                "--verify_cost", os.path.join(work, "results", "verify_cost.csv"),
                                "--batch_sizes", "1", "4", "--context", "64", "--reps", "2", "--rounds", "1",
                                "--profile_steps", "2", "--profile", "4:padded:1", "4:none:0", "--traces", "all"])
        pm = common.load_json(os.path.join(prof_dir, "profile_meta.json"))
        timing_ok = len(pm["timing"]) == 3 * 4 * 3  # (b1, b4 unpadded, b4 padded) x 4 k x 3 implementations
        check("profile_attention.py: check passed, timing table, breakdown, traces",
              pm["check"]["passed"] and timing_ok and len(pm["breakdown"]) == 4
              and len(os.listdir(os.path.join(prof_dir, "traces"))) == 4, f"({len(pm['timing'])} timing rows)")
        check("baseline: a batch that does not fit is recorded as OOM, larger ones skipped",
              all(st[(g, "1")] == {"ok"} and st[(g, "4")] == {"OOM"} and st[(g, "8")] == {"skipped"}
                  for g in {k[0] for k in st}) and {r["B"] for r in om["verify_cost"]} == {1}, f"({st})")

        common_args = ["--model_dir", model_dir, "--data_dir", data, "--head_vocab", os.path.join(work, "vocab", "head_vocab.pt"),
                       "--variants", *H.VARIANTS, "--seq_len", "128", "--micro_bs", "2", "--grad_accum", "2",
                       "--max_steps", "8", "--eval_every", "4", "--save_every", "4", "--eval_heldout_blocks", "4",
                       "--eval_gen_prompts", "6", "--eval_bs", "4", "--chunk", "50", "--logit_chunk", "64",
                       "--warmup_steps", "2", "--log_every", "2", "--lr", "3e-3"]
        run_a, run_b = os.path.join(work, "runs", "a"), os.path.join(work, "runs", "b")
        train_heads.main(common_args + ["--out", run_a])
        train_heads.main(common_args + ["--out", run_b, "--stop_at_step", "4"])
        train_heads.main(common_args + ["--out", run_b, "--resume"])

        with open(os.path.join(run_a, "eval.csv")) as fh:
            rows = list(csv.DictReader(fh))
        step0 = {}
        for r in rows:
            if r["step"] == "0":
                step0.setdefault(r["set"], set()).add((r["tps_4"], r["agree_1"], r["alpha_1"]))
        check("all variants identical at step 0", all(len(s) == 1 for s in step0.values()), f"({sorted(step0)})")
        # evaluate-only re-scoring must reproduce the run's own final evaluation on the same eval sets
        eval_heads.main(["--run", run_a, "--model_dir", model_dir, "--data_dir", data, "--seq_len", "128",
                         "--eval_heldout_blocks", "4", "--eval_gen_prompts", "6", "--eval_bs", "4", "--logit_chunk", "64"])
        with open(os.path.join(run_a, "eval_clean", "eval.csv")) as fh:
            re_rows = {(r["variant"], r["set"]): r for r in csv.DictReader(fh)}
        fin = {(r["variant"], r["set"]): r for r in rows if r["step"] == "8"}
        worst = max(abs(float(re_rows[key][c]) - float(r[c])) for key, r in fin.items()
                    for c in ("agree_1", "agree_4", "alpha_1", "tps_4"))
        mixed_ok = all(float(r["tps_mix"]) >= float(r["tps_single"]) - 1e-6
                       for r in csv.DictReader(open(os.path.join(run_a, "eval_clean", "mixed.csv"))))
        traces = torch.load(os.path.join(run_a, "eval_clean", "acceptance_traces.pt"), weights_only=False)
        traces_ok = all(t["match"][v].shape == (4, sum(t["segments"])) for t in traces["sets"].values() for v in t["match"])
        check("eval_heads.py reproduces the training run's final evaluation", worst < 1e-6 and mixed_ok and traces_ok,
              f"(max diff {worst:.1e})")
        # speculative decoder (step 2): greedy exactness for the multi-layer and a single-layer variant,
        # the sampling rule, sampling vs plain sampling, and the whole test script end to end
        m32, _ = bench_baseline.load_base(model_dir, torch.float32, device)
        ev_prompts = [s["seqs"][i][:s["starts"][i] + 1].tolist() for s in ev.values() for i in range(2)]
        for v in ("teacher_kl_ml", "teacher_kl"):
            res = test_decoder.greedy_exactness(m32, tok, os.path.join(run_a, v, "final.pt"), ev_prompts, 20, device,
                                                lambda *_: None)
            check(f"speculative greedy == plain greedy, float32, every k / per-row k / oracle drafts ({v})",
                  all(s == t for s, t in res.values()), f"({sum(s for s, _ in res.values())}/"
                                                       f"{sum(t for _, t in res.values())} tokens)")
        del m32
        good = test_decoder.toy_chain_test(n=60_000, residual=True)
        bad = test_decoder.toy_chain_test(n=60_000, residual=False)
        check("speculative sampling rule matches exact probabilities; the resample-from-p mistake is detected",
              good[2] > 0.001 and bad[2] < 1e-6, f"(p = {good[2]:.3f} vs {bad[2]:.1e})")
        test_decoder.main(["--model_dir", model_dir, "--data_dir", data, "--heads",
                           os.path.join(run_a, "teacher_kl_ml", "final.pt"), "--out", os.path.join(work, "results", "decoder"),
                           "--offline_eval", os.path.join(run_a, "eval_clean", "eval.csv"), "--new_tokens", "16",
                           "--toy_n", "40000", "--sample_rows", "256", "--sample_runs", "1", "--bench_single", "1",
                           "--bench_batch", "1", "8", "--bench_ks", "0", "2", "--bench_max_new", "12"])
        dm = common.load_json(os.path.join(work, "results", "decoder", "decoder_meta.json"))
        check("test_decoder.py end to end: all checks pass, quick benchmark written",
              all(dm["checks"].values()) and len(dm["quick_bench"]) == 4 * 2 * 2, f"({dm['checks']})")
        # step 3: fused heads, the HPC benchmark end to end, and the paper figures
        m32, _ = bench_baseline.load_base(model_dir, torch.float32, device)
        fa = spec_decode.load_decoder(m32, os.path.join(run_a, "teacher_kl_ml", "final.pt"), fused=True)
        fb = spec_decode.load_decoder(m32, os.path.join(run_a, "teacher_kl_ml", "final.pt"), fused=False)
        hh = torch.randn(3, m32.config.hidden_size, device=device)
        ex = [torch.randn_like(hh) for _ in fa.extra_layers]
        diff = max(float((fa.head_logits(hh, ex, k) - fb.head_logits(hh, ex, k)).abs().max()) for k in (1, 4))
        check("fused heads (one matmul for all heads) == per-head path", fa.fused and diff < 1e-4, f"(max diff {diff:.1e})")
        del m32, fa, fb
        hpc_dir = os.path.join(work, "results", "hpc")
        hpc_bench.main(["--model_dir", model_dir, "--data_dir", data, "--heads",
                        os.path.join(run_a, "teacher_kl_ml", "final.pt"), "--traces",
                        os.path.join(run_a, "eval_clean", "acceptance_traces.pt"), "--offline_eval",
                        os.path.join(run_a, "eval_clean", "eval.csv"), "--out", hpc_dir, "--batch_sizes", "1", "4",
                        "--ablation_batch", "1", "4", "--context", "40", "--reps", "2", "--n_single", "2",
                        "--n_batches", "4:1", "--max_new", "10", "--breakdown", "gsm8k:1:2", "gsm8k:4:2"])
        need = ["gpu_peaks.json", "cost_table.csv", "ablation.csv", "sweep.csv", "breakdown.csv", "hpc_meta.json"]
        hm = common.load_json(os.path.join(hpc_dir, "hpc_meta.json"))
        check("hpc_bench.py end to end: peaks, cost table, ablation, sweep, breakdown, traces",
              all(os.path.exists(os.path.join(hpc_dir, n)) for n in need) and len(hm["cost_table"]) == 10
              and len(os.listdir(os.path.join(hpc_dir, "traces"))) == 2
              and any(r.get("k") == "hf" for r in hm["sweep"]), f"({len(hm['cost_table'])} cost rows)")
        if importlib.util.find_spec("matplotlib") is not None:
            plot_hpc.main(["--results", hpc_dir, "--figures", os.path.join(work, "figures"),
                           "--tables", os.path.join(work, "tables"), "--batch", "1", "4"])
            figs = ["fig_roofline", "fig_gains", "fig_speedup", "fig_breakdown"]
            check("plot_hpc.py: four figures and two LaTeX tables",
                  all(os.path.exists(os.path.join(work, "figures", f + ".pdf")) for f in figs)
                  and all(os.path.exists(os.path.join(work, "tables", t)) for t in ("tab_ablation.tex", "tab_sweep.tex")))
        else:
            print("[----] plot_hpc.py not tested: matplotlib is not installed (pip install matplotlib)")
        # step 4: every controller (and k switching mid-generation) is still exact; simulator and live benchmark
        heads_ml = os.path.join(run_a, "teacher_kl_ml", "final.pt")
        m32, _ = bench_baseline.load_base(model_dir, torch.float32, device)
        dec = spec_decode.load_decoder(m32, heads_ml)
        cm = controller.CostModel.from_csv(os.path.join(hpc_dir, "cost_table.csv"))
        cfg = {"lookup_batch": {"1": 2, "4": 3}, "lookup_group": {}, "adaptive": {"probe_every": 3, "z": 0.5}}
        same = total = 0
        for P, L in ((ev_prompts[:1], [17]), (ev_prompts[:4], [14, 9, 20, 5])):
            ref = dec.generate(P, L, k=0).tokens
            ctrls = [controller.make(m, cm, cfg, "none") for m in ("fixed_2", "accept_only", "lookup_batch", "adaptive",
                                                                     "adaptive_untuned")]
            ctrls.append(sim_controller._Script([0, 2, 0, 4, 1, 0, 3, 3, 0, 1], 1))
            for c in ctrls:
                tk = dec.generate(P, L, controller=c).tokens
                for b, n in enumerate(L):
                    same += int((tk[b, :n] == ref[b, :n]).sum())
                    total += n
        check("controllers (fixed, acceptance-only, lookup, adaptive, scripted k switching) == plain greedy, float32",
              same == total, f"({same}/{total} tokens)")
        del m32, dec
        syn, ctl_dir = os.path.join(work, "syn"), os.path.join(work, "results", "controller")
        synthetic_traces(os.path.join(data, "eval_sets.pt"), syn, os.path.join(syn, "traces.pt"))
        shutil.copy(os.path.join(data, "val.bin"), os.path.join(syn, "val.bin"))
        sim_controller.main(["--data_dir", syn, "--traces", os.path.join(syn, "traces.pt"), "--cost",
                             os.path.join(hpc_dir, "cost_table.csv"), "--model_dir", model_dir, "--heads", heads_ml,
                             "--context", "40", "--out", ctl_dir, "--batch_sizes", "1", "4", "--tune_from", "4",
                             "--max_new", "40", "--n_single", "2", "--n_batches", "4:1", "--grid",
                             '{"z":[0,1],"margin":[0],"probe_every":[0,8],"decay":[1.0],"prior_strength":[4]}'])
        cc = common.load_json(os.path.join(ctl_dir, "controller_config.json"))
        sim_rows = list(csv.DictReader(open(os.path.join(ctl_dir, "sim.csv"))))
        # a fixed k never beats the best fixed k, and the per-group lookup IS the best fixed k (a controller that
        # mixes k may beat it)
        orc_ok = (all(float(r["pct_oracle"]) <= 1 + 1e-9 for r in sim_rows if r["method"].startswith("fixed_"))
                  and all(abs(float(r["pct_oracle"]) - 1) < 1e-9 for r in sim_rows if r["method"] == "lookup_group"))
        check("sim_controller.py end to end: divergence cost measured, settings chosen, lookups and predictions",
              set(cc) >= {"adaptive", "lookup_batch", "lookup_group"} and "4" in cc["plain_after_divergence_ms"]
              and orc_ok and os.path.exists(os.path.join(ctl_dir, "sim_predictions.csv")), f"({cc['adaptive']})")
        bench_controller.main(["--model_dir", model_dir, "--data_dir", data, "--heads", heads_ml, "--config",
                               os.path.join(ctl_dir, "controller_config.json"), "--cost",
                               os.path.join(hpc_dir, "cost_table.csv"), "--out", ctl_dir, "--batch_sizes", "1", "4",
                               "--n_single", "4", "--n_batches", "4:1", "--max_new", "10"])
        cb = [r for r in csv.DictReader(open(os.path.join(ctl_dir, "controller_bench.csv"))) if r["status"] == "ok"]
        cmeta = common.load_json(os.path.join(ctl_dir, "controller_meta.json"))
        cj = list(csv.DictReader(open(os.path.join(ctl_dir, "controller_jobs.csv"))))
        mean_pos = {}
        for r in cj:  # counterbalanced order: every method has the same mean position within a cell
            mean_pos.setdefault((r["group"], r["batch"], r["method"]), []).append(int(r["order"]))
        balanced = len({round(sum(v) / len(v), 6) for v in mean_pos.values()}) == 1
        check("bench_controller.py end to end: 9 methods x 4 groups x 2 batch sizes, confidence intervals, "
              "counterbalanced method order", len(cb) == 9 * 4 * 2 and all(r["ci_lo"] != "" for r in cb)
              and len(cmeta["summary"]) == 9 and balanced and all(r["runs"] == "4" for r in cb), f"({len(cb)} rows)")
        # work accounting: output + rejected drafts + finished rows never exceed the positions computed, and plain
        # decoding of one row wastes nothing (1 token per pass, 100% work efficiency)
        split = [float(r["work_eff"]) + float(r["draft_waste"]) + float(r["idle_waste"]) for r in cb]
        p1 = [r for r in cb if r["method"] == "fixed_0" and r["batch"] == "1"]
        check("bench_controller.py: tokens per pass, hit rate and work-efficiency accounting add up",
              all(0.9 <= x <= 1.001 for x in split) and all(abs(float(r["work_eff"]) - 1) < 1e-6
                                                                and abs(float(r["tok_per_pass"]) - 1) < 1e-6 for r in p1)
              and os.path.exists(os.path.join(ctl_dir, "controller_efficiency.csv")),
              f"(positions accounted for: {min(split):.3f}-{max(split):.3f})")
        if importlib.util.find_spec("matplotlib") is not None:
            plot_hpc.main(["--results", hpc_dir, "--controller", ctl_dir, "--figures", os.path.join(work, "figures"),
                           "--tables", os.path.join(work, "tables"), "--batch", "1", "4"])
            check("plot_hpc.py: controller figures and tables",
                  all(os.path.exists(os.path.join(work, "figures", f + ".pdf")) for f in ("fig_controller",
                                                                                          "fig_controller_eff"))
                  and all(os.path.exists(os.path.join(work, "tables", t)) for t in ("tab_controller.tex",
                                                                                     "tab_efficiency.tex")))
        # step 5: continuous batching is still exact (requests arriving at different times, rows retired and
        # compacted, prefill passes of several padded prompts), also when many drafts are accepted
        m32, _ = bench_baseline.load_base(model_dir, torch.float32, device)
        dec = spec_decode.load_decoder(m32, heads_ml)
        rng = random.Random(0)
        reqs = [(i, ev_prompts[i % len(ev_prompts)][:rng.randint(5, 40)] if i % 3 else ev_prompts[i % len(ev_prompts)],
                 rng.randint(1, 20)) for i in range(12)]
        ref = {i: dec.generate([p], n, k=0).tokens[0, :n].tolist() for i, p, n in reqs}
        max_len = max(len(p) for _, p, _ in reqs) + 20 + 10
        same = total = moved = 0
        orig = dec._propose
        for oracle in (False, True):
            for pol, mode, elide in (("fixed_0", "single", True), ("fixed_0", "bucket", False), ("fixed_2", "bucket", True),
                                     ("adaptive", "fifo", True), ("adaptive", "bucket", False),
                                     ("lookup_batch", "bucket", True), ("fixed_4", "bucket", True)):
                eng = serve_engine.Engine(dec, 4, max_len, controller.make(pol, cm, cfg), prefill=mode, prefill_tokens=600,
                                          elide_sync=elide)
                if oracle:  # drafts = the right next tokens, 20% corrupted: many accepted drafts
                    def fake(k, temperature, gen, eng=eng):
                        n = len(eng.active)
                        ol = eng.out_len[:n].tolist()
                        rows = [[t if rng.random() < 0.8 else (t + 1) % 500
                                 for t in (ref[eng.active[r].rid] + [0] * 16)[ol[r]:ol[r] + k]] for r in range(n)]
                        t = torch.tensor(rows, device=eng.device)
                        return t, None, t
                    dec._propose = fake
                pending, out = list(reqs), {}
                while pending or eng.has_work():
                    for _ in range(rng.randint(0, 2)):
                        if pending:
                            i, p, n = pending.pop(0)
                            eng.add(serve_engine.Request(rid=i, prompt=p, n_new=n))
                    for r in eng.step():
                        out[r.rid] = r.tokens
                dec._propose = orig
                moved += eng.stats["moved_rows"]
                eng.close()
                for i in ref:
                    same += sum(a == b for a, b in zip(out.get(i, []), ref[i])) if len(out.get(i, [])) == len(ref[i]) else 0
                    total += len(ref[i])
        check("continuous batching == plain greedy per request, float32 (arrivals, compaction, bucketed prefill, "
              "accepted drafts, with and without sync on plain steps)", same == total and moved > 0,
              f"({same}/{total} tokens, {moved} rows moved)")
        # step 5b: a controller whose heads are off keeps measuring them with probe_off (and never does without it)
        ks = {}
        for po in (0, 4):
            a = controller.Adaptive(cm, z=1.0, probe_every=0, prior_alpha=(0.05,), prior_strength=8.0, probe_off=po)
            a.reset(64, [])
            a.diverged = True
            ks[po] = [a.choose(i, 64) for i in range(16)]
        check("adaptive: with the heads off it probes one head every probe_off steps (and never with probe_off=0)",
              ks[0] == [0] * 16 and ks[4] == [0, 0, 0, 1] * 4, f"({ks[4]})")
        # step 7: the cost of a pass at the context it reads, from tables at two contexts (synthetic, exact lines)
        ctx_dir = os.path.join(work, "ctx_tables")
        os.makedirs(ctx_dir, exist_ok=True)
        true_ms = lambda B, k, L: 30.0 + 0.4 * B * k + 0.0004 * B * L * (1 + 0.1 * k)
        ctx_paths = []
        for L in (256, 1024):
            pth = os.path.join(ctx_dir, f"cost_table_{L}.csv")
            with open(pth, "w", newline="") as fh:
                w = csv.writer(fh)
                w.writerow(["batch", "k", "context", "draft_ms", "full_pass_ms"])
                for B in (1, 64):
                    for k in range(5):
                        w.writerow([B, k, L, 0.8 if k else 0.0, round(true_ms(B, k, L), 6)])
            ctx_paths.append(pth)
        cx = controller.CostModel.from_csvs(ctx_paths, ref_ctx=256)
        # the per-row plain cost may be given for some batch sizes only (controller_config.json): no batch-1 entry
        cxd = controller.CostModel.from_csvs(ctx_paths, diverged={"64": 40.0}, ref_ctx=256)
        div_ok = all(abs(cxd.ms(B, 0, True, L) - (40.0 + 0.0004 * 64 * (L - 256))) < 1e-6
                     for B in (4, 64) for L in (256, 1024))
        lines_ok = all(abs(cx.ms(64, k, ctx=L) - true_ms(64, k, L)) < 1e-6 for k in range(5) for L in (256, 512, 1024))
        blind_ok = all(abs(cx.ms(64, k) - true_ms(64, k, 256)) < 1e-6 for k in range(5))
        rel = lambda L: cx.ms(64, 1, ctx=L) / cx.ms(64, 0, ctx=L)
        acfg = {"adaptive": {"z": 1.0, "probe_every": 0}}
        a_old, a_new = controller.make("adaptive", cx, acfg), controller.make("adaptive_ctx", cx, acfg)
        for a in (a_old, a_new):
            a.reset(64, [])
            a.diverged = True
        blind_same = [a_old.choose(i, 64) for i in range(6)] == [a_new.choose(i, 64) for i in range(6)]
        old_ignores = a_old.scores(64, 4096) == a_old.scores(64)
        new_uses = a_new.scores(64, 4096) != a_new.scores(64, 256)
        check("cost model in context: lines through two tables reproduce them, a draft costs relatively less at a "
              "longer context; adaptive_ctx uses the context, adaptive ignores it",
              lines_ok and blind_ok and div_ok and rel(1024) < rel(256) and blind_same and old_ignores and new_uses
              and a_new.name == "adaptive_ctx", f"(1 head / plain: {rel(256):.3f} at 256, {rel(1024):.3f} at 1024)")
        del m32, dec
        srv_dir = os.path.join(work, "results", "serving")
        serve_bench.main(["--model_dir", model_dir, "--data_dir", data, "--heads", heads_ml, "--config",
                          os.path.join(ctl_dir, "controller_config.json"), "--cost",
                          os.path.join(hpc_dir, "cost_table.csv"), "--out", srv_dir, "--concurrency", "1", "3",
                          "--repeats", "1", "--clients", "2", "--per_user", "2", "--min_requests", "4", "--max_new", "10",
                          "--max_slots", "2", "--ramp_seconds", "4", "--ramp_users", "1", "1", "2"])
        runs = list(csv.DictReader(open(os.path.join(srv_dir, "runs.csv"))))
        rq = list(csv.DictReader(open(os.path.join(srv_dir, "requests.csv"))))
        want = {("1",): 4, ("3",): 6}
        counts_ok = all(r["status"] == "ok" and int(r["requests"]) == want[(r["users"],)] for r in runs)
        order_ok = all(float(r["t_send"]) <= float(r["t_arrive"]) <= float(r["t_admit"]) <= float(r["t_first"])
                       <= float(r["t_done"]) <= float(r["t_recv"]) for r in rq)
        check("serve_bench.py end to end: 2 client processes, 2 regimes x 2 user counts x 6 configurations, every "
              "request answered, timestamps in order, load ramp",
              len(runs) == 2 * 2 * 6 and counts_ok and order_ok and len(rq) == 2 * 6 * (4 + 6)
              and os.path.exists(os.path.join(srv_dir, "ramp_steps.csv")), f"({len(runs)} runs, {len(rq)} requests)")
        srv_old = os.path.join(work, "results", "serving_step5")
        serve_bench.main(["--model_dir", model_dir, "--data_dir", data, "--heads", heads_ml, "--config",
                          os.path.join(ctl_dir, "controller_config.json"), "--cost",
                          os.path.join(hpc_dir, "cost_table.csv"), "--out", srv_old, "--concurrency", "3",
                          "--repeats", "1", "--clients", "2", "--per_user", "2", "--min_requests", "4", "--max_new", "10",
                          "--max_slots", "2", "--no_ramp", "--elide_sync", "off", "--probe_off", "0"])
        # step 7: adaptive_ctx in the server, priced from cost tables at two contexts
        rows40 = list(csv.DictReader(open(os.path.join(hpc_dir, "cost_table.csv"))))
        ctx2 = os.path.join(work, "results", "hpc_ctx80")
        os.makedirs(ctx2, exist_ok=True)
        with open(os.path.join(ctx2, "cost_table.csv"), "w", newline="") as fh:
            w = csv.DictWriter(fh, fieldnames=list(rows40[0].keys()))
            w.writeheader()
            for r in rows40:
                w.writerow({**r, "context": int(r["context"]) * 2, "full_pass_ms": float(r["full_pass_ms"]) * 1.2})
        srv_ctx = os.path.join(work, "results", "serving_ctx")
        serve_bench.main(["--model_dir", model_dir, "--data_dir", data, "--heads", heads_ml, "--config",
                          os.path.join(ctl_dir, "controller_config.json"), "--cost",
                          os.path.join(hpc_dir, "cost_table.csv"), os.path.join(ctx2, "cost_table.csv"),
                          "--out", srv_ctx, "--concurrency", "3", "--repeats", "1", "--clients", "2", "--per_user", "2",
                          "--min_requests", "4", "--max_new", "10", "--max_slots", "2", "--no_ramp", "--policies",
                          "fixed_0", "adaptive", "adaptive_ctx", "--static_policies"])
        runs_ctx = list(csv.DictReader(open(os.path.join(srv_ctx, "runs.csv"))))
        compare_ctx.main(["--tables", os.path.join(hpc_dir, "cost_table.csv"), os.path.join(ctx2, "cost_table.csv"),
                          "--serving", srv_ctx, "--out", srv_ctx])
        check("serve_bench.py with adaptive_ctx (two cost tables) and compare_ctx.py: every run ok, comparison written",
              len(runs_ctx) == 2 * 3 and all(r["status"] == "ok" for r in runs_ctx)
              and os.path.exists(os.path.join(srv_ctx, "compare_ctx.csv")), f"({len(runs_ctx)} runs)")
        cmp_dir = os.path.join(work, "results", "serving_compare")
        compare_serving.main(["--before", srv_old, "--after", srv_dir, "--out", cmp_dir, "--tables",
                              os.path.join(work, "tables"), "--figures", os.path.join(work, "figures")])
        cmp_rows = list(csv.DictReader(open(os.path.join(cmp_dir, "compare.csv"))))
        meta_old = common.load_json(os.path.join(srv_old, "serving_meta.json"))
        check("compare_serving.py: step 5 vs step 5b runs, before/after per configuration, fix table",
              len(cmp_rows) == 2 * 6 and meta_old["engine"]["version"] == "step 5"
              and os.path.exists(os.path.join(work, "tables", "tab_serving_fix.tex")), f"({len(cmp_rows)} configurations)")
        if importlib.util.find_spec("matplotlib") is not None:
            plot_hpc.main(["--results", hpc_dir, "--controller", ctl_dir, "--serving", srv_dir, "--figures",
                           os.path.join(work, "figures"), "--tables", os.path.join(work, "tables"), "--batch", "1", "4"])
            check("plot_hpc.py: serving figures and tables",
                  all(os.path.exists(os.path.join(work, "figures", f + ".pdf")) for f in ("fig_serving", "fig_ramp"))
                  and all(os.path.exists(os.path.join(work, "tables", t)) for t in ("tab_serving.tex",
                                                                                     "tab_serving_eff.tex")))
        cost = common.load_json(os.path.join(run_a, "training_cost.json"))
        check("base model weights unchanged by training", cost["base_unchanged"])
        diffs = {v: heads_equal(os.path.join(run_a, v, "final.pt"), os.path.join(run_b, v, "final.pt")) for v in H.VARIANTS}
        tol = 0.0 if device.type == "cpu" else 1e-3
        check("stop + resume == uninterrupted run", max(diffs.values()) <= tol, f"(max diff {max(diffs.values()):.2e})")
        # learning: a longer run must beat the zero-init ("repeat the next token") starting point
        run_l = os.path.join(work, "runs", "learn")
        train_heads.main(["--model_dir", model_dir, "--data_dir", data, "--head_vocab",
                          os.path.join(work, "vocab", "head_vocab.pt"), "--variants", "raw_ce", "teacher_kl",
                          "--seq_len", "128", "--micro_bs", "4", "--grad_accum", "1", "--max_steps", "150",
                          "--eval_every", "1000", "--save_every", "1000", "--eval_heldout_blocks", "8",
                          "--eval_gen_prompts", "6", "--log_every", "50", "--warmup_steps", "10", "--out", run_l])
        with open(os.path.join(run_l, "eval.csv")) as fh:
            lrows = [r for r in csv.DictReader(fh) if r["set"] == "heldout"]
        start = {r["variant"]: r for r in lrows if r["step"] == "0"}
        final = {r["variant"]: r for r in lrows if r["step"] == "150"}
        for v in ("raw_ce", "teacher_kl"):
            a0, a1 = float(start[v]["agree_1"]), float(final[v]["agree_1"])
            p0, p1 = float(start[v]["alpha_1"]), float(final[v]["alpha_1"])
            # raw_ce learns the TEXT, not the base model's choices, so only its alpha must rise.
            # teacher_kl is trained on the distribution: alpha must rise clearly; greedy agreement on a
            # tiny random model moves by only ~0.01 either way, so it just must not fall.
            cond = p1 > p0 if v == "raw_ce" else (p1 > p0 + 0.03 and a1 >= a0 - 0.01)
            check(f"{v} learned (heldout agree_1 {a0:.3f} -> {a1:.3f}, alpha_1 {p0:.3f} -> {p1:.3f})", cond)

        model, tok = common.load_base(model_dir, dtype=torch.bfloat16, device=device)
        for v in H.VARIANTS:
            hm, vocab, payload = H.load_heads(os.path.join(run_a, v, "final.pt"), model)
            f = common.base_features(model, ids, payload["extra_layers"])
            extras = [e[:, -1] for e in f["extras"]] if payload["extra_layers"] else None
            draft, q = H.propose(hm, vocab, f["h"][:, -1], extras, k=3, return_probs=True)
            in_vocab = bool(torch.isin(draft, vocab_ids.to(draft.device)).all())
            check(f"load_heads + propose ({v})", draft.shape == (1, 3) and in_vocab and
                  torch.allclose(q.sum(-1), torch.ones_like(q.sum(-1)), atol=1e-3), f"draft {draft.tolist()}")
        del model

        run_c = os.path.join(work, "runs", "full_vocab")
        train_heads.main(["--model_dir", model_dir, "--data_dir", data, "--head_vocab", "full", "--variants", "raw_ce",
                          "teacher_kl", "--seq_len", "128", "--micro_bs", "2", "--grad_accum", "1", "--max_steps", "2",
                          "--eval_heldout_blocks", "2", "--eval_gen_prompts", "4", "--out", run_c, "--skip_eval0"])
        check("full-vocabulary mode runs", os.path.exists(os.path.join(run_c, "teacher_kl", "final.pt")))
        train_heads.main(["--model_dir", model_dir, "--data_dir", data, "--head_vocab",
                          os.path.join(work, "vocab", "head_vocab.pt"), "--seq_len", "128", "--micro_bs", "2",
                          "--grad_accum", "1", "--smoke", "--max_steps", "5", "--out", os.path.join(work, "runs", "smoke")])
        check("smoke mode runs", os.path.exists(os.path.join(work, "runs", "smoke", "training_cost.json")))
        summarize.main([run_a])
    finally:
        if not (args.keep or args.dir):
            shutil.rmtree(work, ignore_errors=True)
    print(f"\nself-test: {sum(ok)}/{len(ok)} checks passed")
    if not all(ok):
        raise SystemExit(1)


if __name__ == "__main__":
    main()
